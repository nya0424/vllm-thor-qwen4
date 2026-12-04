# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in online 8-bit quantization for the Qwen4Exp target and MTP drafter.

Three env-var gates, all off by default (stock BF16 when unset):
  ``QWEN4EXP_MTP_DENSE_FP8``  the drafter's BF16 dense MTP projections.
  ``QWEN4EXP_SIDE_FP8``       the target's BF16 dense side layers; a no-op when
                              the checkpoint already quantizes them (FP4-Local).
  ``QWEN4EXP_HC_FP8``         the target's hyperconnection GEMMs.
``QWEN4EXP_FP8_FORMAT`` and ``QWEN4EXP_HC_FP8_FORMAT`` pick the 8-bit format(s).
Each composes a stock ``OnlineQuantizationConfig`` onto the layer's quant config,
so the online loader quantizes each BF16 layer as its rows arrive at load; no
BF16 copy stays resident. The drafter's own hyperconnection mixers stay BF16.
"""

import functools
import math
import os
import re

import torch

from vllm.config.quantization import QuantizationConfigArgs
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.online.base import (
    OnlineQuantizationConfig,
)
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerBlockOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.online.mxfp8 import (
    Mxfp8OnlineLinearMethod,
)

logger = init_logger(__name__)


def _enabled(name: str) -> bool:
    return os.environ.get(name, "0") not in ("", "0")


# QWEN4EXP_FP8_FORMAT: "fp8_per_block" (128x128 weight blocks, per-token 1x128
# dynamic activations) or "mxfp8" (e4m3 + e8m0 per 32 inputs).
_FP8_METHODS = {
    "fp8_per_block": Fp8PerBlockOnlineLinearMethod,
    "mxfp8": Mxfp8OnlineLinearMethod,
}


def _fp8_format() -> str:
    fmt = os.environ.get("QWEN4EXP_FP8_FORMAT", "fp8_per_block")
    if fmt not in _FP8_METHODS:
        raise ValueError(
            f"QWEN4EXP_FP8_FORMAT must be one of {sorted(_FP8_METHODS)}, got {fmt!r}"
        )
    return fmt


def _layer_kind(name: str) -> str:
    """The module name after its layer index, e.g. linear_attn.out_proj."""
    parts = name.split(".")
    for i in range(len(parts) - 1, -1, -1):
        if parts[i].isdigit():
            return ".".join(parts[i + 1 :])
    return name


def _fp8_bytes(fmt: str, n: int, k: int) -> int:
    """Weight bytes read per GEMM: e4m3 values plus the format's scales."""
    if fmt == "fp8_per_block":
        return n * k + math.ceil(n / 128) * math.ceil(k / 128) * 4  # fp32 128x128
    return n * k + n * math.ceil(k / 32)  # mxfp8: one e8m0 per 32 inputs


# ---------------------------------------------------------------------------
# [mtp-dense-fp8] QWEN4EXP_MTP_DENSE_FP8: the drafter's BF16 dense MTP
# projections (the HC mixers, router and shared_expert_gate do not qualify).
# ---------------------------------------------------------------------------
MTP_DENSE_TARGET = (
    r"re:(.*\.)?mtp\.(fc_embedding|fc_hidden"
    r"|layers\.\d+\.(self_attn\.(qkv_proj|o_proj)"
    r"|mlp\.shared_expert\.(gate_up_proj|down_proj)))$"
)


def maybe_quantize_mtp_dense(quant_config: QuantizationConfig) -> None:
    """Compose stock online 8-bit (QWEN4EXP_FP8_FORMAT) onto the drafter's
    checkpoint quant config for the BF16 dense MTP projections."""
    if not _enabled("QWEN4EXP_MTP_DENSE_FP8"):
        return
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={MTP_DENSE_TARGET: _fp8_format()})
    )
    logger.info(
        "[mtp-dense-fp8] MTP dense projections: online %s (%s)",
        _fp8_format(),
        MTP_DENSE_TARGET,
    )


def log_mtp_dense(quant_config: QuantizationConfig | None) -> None:
    """Log the drafter layers that maybe_quantize_mtp_dense matched."""
    online = getattr(quant_config, "online_quantization_config", None)
    if online is not None:
        logger.info(
            "[mtp-dense-fp8] MTP online %s layers: %s",
            _fp8_format(),
            "; ".join(online.quantized_layer_summaries),
        )


# ---------------------------------------------------------------------------
# [side-fp8] QWEN4EXP_SIDE_FP8: the target's dense side layers that a ModelOpt
# MIXED_PRECISION checkpoint leaves in BF16, named as the runtime (fused)
# modules. Not matched: GDN in_proj_ba, router, shared_expert_gate, HC mixers,
# PLE kv_proj, experts, embed_tokens, lm_head, and the drafter (MTP_DENSE_TARGET).
# ---------------------------------------------------------------------------
SIDE_FP8_KINDS = (
    "linear_attn.in_proj_qkvz",
    "linear_attn.out_proj",
    "self_attn.qkv_proj",
    "self_attn.o_proj",
    "mlp.shared_expert.gate_up_proj",
    "mlp.shared_expert.down_proj",
)

# The same class as checkpoint (or fused) names, outside the drafter. If the
# checkpoint already quantizes any of them, QWEN4EXP_SIDE_FP8 is a no-op: an
# online target on a quantized layer would requantize it.
_SIDE_CHECKPOINT_NAME = re.compile(
    r"(?:^|(?<!mtp)\.)layers\.\d+\."
    r"(linear_attn\.(in_proj_qkvz?|in_proj_z|out_proj)"
    r"|self_attn\.(qkv_proj|q_proj|k_proj|v_proj|o_proj|indexer\.index_qk_proj)"
    r"|mlp\.shared_expert\.(gate_up_proj|gate_proj|up_proj|down_proj))$"
)


def side_fp8_target() -> str:
    """The online-FP8 target regex: SIDE_FP8_KINDS minus QWEN4EXP_SIDE_FP8_SKIP
    (a comma-separated list of kinds to keep in BF16, e.g.
    "self_attn.qkv_proj")."""
    skip = {
        k.strip()
        for k in os.environ.get("QWEN4EXP_SIDE_FP8_SKIP", "").split(",")
        if k.strip()
    }
    if skip - set(SIDE_FP8_KINDS):
        raise ValueError(
            f"QWEN4EXP_SIDE_FP8_SKIP has unknown kinds "
            f"{sorted(skip - set(SIDE_FP8_KINDS))}; "
            f"valid: {', '.join(SIDE_FP8_KINDS)}"
        )
    return (
        r"re:(.*\.)?model\.layers\.\d+\.("
        + "|".join(re.escape(k) for k in SIDE_FP8_KINDS if k not in skip)
        + r")$"
    )


def maybe_quantize_side_layers(quant_config: QuantizationConfig | None) -> bool:
    """Compose stock online FP8 onto the target's checkpoint quant config for
    the BF16 dense side layers. Returns whether it did; call before the decoder
    layers are built."""
    if not _enabled("QWEN4EXP_SIDE_FP8"):
        return False
    name = None if quant_config is None else quant_config.get_name()
    if name != "modelopt_mixed":
        logger.info(
            "[side-fp8] QWEN4EXP_SIDE_FP8 is a no-op: it needs a ModelOpt "
            "MIXED_PRECISION checkpoint, this one is %s.",
            name,
        )
        return False
    quantized_layers = getattr(quant_config, "quantized_layers", None) or {}
    already = sorted(k for k in quantized_layers if _SIDE_CHECKPOINT_NAME.search(k))
    if already:
        algos = sorted({str(quantized_layers[k].get("quant_algo")) for k in already})
        logger.info(
            "[side-fp8] QWEN4EXP_SIDE_FP8 is a no-op: the checkpoint already "
            "quantizes %d side-layer matrices (%s, e.g. %s).",
            len(already),
            "/".join(algos),
            already[0],
        )
        return False
    if quant_config.online_quantization_config is not None:
        raise ValueError(
            "QWEN4EXP_SIDE_FP8 cannot be combined with --quantization-config: "
            "the target already has an online quantization config."
        )
    target = side_fp8_target()
    quant_config.online_quantization_config = OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={target: _fp8_format()})
    )
    logger.info(
        "[side-fp8] Target side layers: online %s (%s)",
        _fp8_format(),
        target,
    )
    return True


def log_side_layers(model: torch.nn.Module) -> None:
    """One line: the converted matrices per kind, the weight bytes one forward
    step reads before and after, and the GEMM kernel."""
    fmt = _fp8_format()
    method_cls = _FP8_METHODS[fmt]
    counts: dict[str, int] = {}
    kernels: set[str] = set()
    bf16 = fp8 = 0
    for name, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if type(quant_method) is not method_cls:
            continue
        if "hyper_connection" in name:  # counted by log_hc_fp8
            continue
        n = module.output_size_per_partition
        k = module.input_size_per_partition
        kind = _layer_kind(name)
        counts[kind] = counts.get(kind, 0) + 1
        bf16 += 2 * n * k
        fp8 += _fp8_bytes(fmt, n, k)
        kernel = getattr(quant_method, "kernel", None) or getattr(
            quant_method, "fp8_linear", None
        )
        kernels.add(type(kernel).__name__)
    logger.info(
        "[side-fp8] Target side layers: %d matrices to online %s (%s): "
        "%.3f GB BF16 -> %.3f GB per step via %s",
        sum(counts.values()),
        fmt,
        ", ".join(f"{kind} {num}" for kind, num in sorted(counts.items())),
        bf16 / 1e9,
        fp8 / 1e9,
        "/".join(sorted(kernels)) or "-",
    )


# ---------------------------------------------------------------------------
# [hc-fp8] QWEN4EXP_HC_FP8: online 8-bit for the target's hyperconnection GEMMs
# (per-layer attn_/mlp_hyper_connection merged down+inject and up, and the final
# hyper_connection_mixer's down and up). The drafter's mixers ("mtp.…") stay BF16.
# ---------------------------------------------------------------------------
_HC_FP8_RE = re.compile(
    r"(.*\.)?model\.(layers\.\d+\.(attn|mlp)_hyper_connection"
    r"|hyper_connection_mixer)\."
    r"(input_mix_weight_down_block_inject|input_mix_weight_down|input_mix_weight_up)$"
)
# Down (+inject) and up projections, quantized per kind: fp8_per_block needs
# K % 128 == 0 (up has K=320), mxfp8 needs N % 32 == 0 (down has N=336).
HC_DOWN_TARGET = (
    r"re:(.*\.)?model\.(layers\.\d+\.(attn|mlp)_hyper_connection"
    r"|hyper_connection_mixer)\."
    r"(input_mix_weight_down_block_inject|input_mix_weight_down)$"
)
HC_UP_TARGET = (
    r"re:(.*\.)?model\.(layers\.\d+\.(attn|mlp)_hyper_connection"
    r"|hyper_connection_mixer)\.input_mix_weight_up$"
)


def hc_fp8_enabled() -> bool:
    return _enabled("QWEN4EXP_HC_FP8")


@functools.cache
def _hc_quant_config(down: str, up: str) -> OnlineQuantizationConfig:
    # One stock config shared by all HC layers: it records the matched prefixes
    # and the online quantization time.
    return OnlineQuantizationConfig(
        QuantizationConfigArgs(targets={HC_DOWN_TARGET: down, HC_UP_TARGET: up})
    )


def _hc_formats() -> tuple[str, str]:
    """(down, up) formats from QWEN4EXP_HC_FP8_FORMAT="<down>[,<up>]" (one value
    = both). Default fp8_per_block,mxfp8: the only pair whose kernels accept both
    shapes (down 336 x 10240, up 10240 x 320)."""
    raw = os.environ.get("QWEN4EXP_HC_FP8_FORMAT") or "fp8_per_block,mxfp8"
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) == 1:
        parts *= 2
    for fmt in parts:
        if len(parts) != 2 or fmt not in _FP8_METHODS:
            raise ValueError(
                "QWEN4EXP_HC_FP8_FORMAT must be <down>[,<up>] from "
                f"{sorted(_FP8_METHODS)}, got {raw!r}"
            )
    return parts[0], parts[1]


def hc_fp8_quant_config(prefix: str) -> OnlineQuantizationConfig | None:
    """The quant_config for the HC Linear at ``prefix``: None (stock BF16)
    unless QWEN4EXP_HC_FP8 is set and the prefix is a target HC projection."""
    if not hc_fp8_enabled() or not _HC_FP8_RE.match(prefix):
        return None
    return _hc_quant_config(*_hc_formats())


def _hc_kind(name: str) -> str:
    """e.g. mlp_hyper_connection.input_mix_weight_up, hyper_connection_mixer.…"""
    parts = name.split(".")
    return ".".join(parts[-2:])


def log_hc_fp8(model: torch.nn.Module) -> None:
    """One line: the HC matrices converted per kind, the weight bytes one forward
    step reads before (BF16) and after, and the GEMM kernel."""
    if not hc_fp8_enabled():
        return
    down_fmt, up_fmt = _hc_formats()
    methods = {_FP8_METHODS[down_fmt]: down_fmt, _FP8_METHODS[up_fmt]: up_fmt}
    counts: dict[str, int] = {}
    kernels: set[str] = set()
    bf16 = fp8 = 0
    for name, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if type(quant_method) not in methods or "hyper_connection" not in name:
            continue
        fmt = down_fmt if "input_mix_weight_down" in name else up_fmt
        n = module.output_size_per_partition
        k = module.input_size_per_partition
        kind = _hc_kind(name)
        counts[kind] = counts.get(kind, 0) + 1
        bf16 += 2 * n * k
        fp8 += _fp8_bytes(fmt, n, k)
        kernel = getattr(quant_method, "kernel", None) or getattr(
            quant_method, "fp8_linear", None
        )
        kernels.add(type(kernel).__name__)
    logger.info(
        "[hc-fp8] Hyperconnection GEMMs: %d matrices to online %s (%s): "
        "%.3f GB BF16 -> %.3f GB per step via %s",
        sum(counts.values()),
        f"{down_fmt} (down) / {up_fmt} (up)",
        ", ".join(f"{kind} {num}" for kind, num in sorted(counts.items())),
        bf16 / 1e9,
        fp8 / 1e9,
        "/".join(sorted(kernels)) or "-",
    )


