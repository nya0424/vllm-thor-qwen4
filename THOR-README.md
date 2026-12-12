# vllm-thor — unofficial vLLM fork for Jetson AGX Thor (sm110)

> **Unofficial fork.** Not affiliated with or endorsed by NVIDIA, the vLLM
> project, or FlashInfer. Based on upstream vLLM (Apache License 2.0);
> see `LICENSE` in this repository. All local modifications are opt-in
> via environment gates and default to off unless noted.

## What this is

A personal fork of [vLLM](https://github.com/vllm-project/vllm) tuned for
serving Qwen4-35B-A3B and Qwen3.8-Flash-Next NVFP4 checkpoints on a single
NVIDIA Jetson AGX Thor (compute capability 11.0, tcgen05 available),
including NVFP4 KV cache with FlashInfer PrimTS FP4 MMA attention —
a kernel path upstream gates to sm100-class parts, enabled here for sm110.

## Environment (measured on)

- Jetson AGX Thor, L4T R39.2.2 (JetPack 7.2 line), Ubuntu 24.04.5 aarch64
- 128 GB unified LPDDR5X (273 GB/s), CUDA 13.2, driver 595.113
- Python 3.12, torch 2.14.0+cu130, flashinfer-python 0.7.6.post1
- Base: upstream vLLM main `01aeb8a5` (2026-12-11)

## Branches

| Branch | Purpose |
|---|---|
| `thor-main-test` | Common base: sm110 MoE gate, Qwen4Exp recipe ports, DFlash2 enablement |
| `thor-fn` | Flash-Next additions (NVFP4 KV for non-QAT QSA models) |
| `thor-fp4mma` | PrimTS NVFP4 QSA attention on SM11x (current standing) |
| `thor-sm110` | Older profile on an earlier upstream base (reference) |

## Local changes (newest first)

- `83a6408f61` Opt-in PrimTS NVFP4 QSA attention on SM11x
  (`QWEN4EXP_QSA_NVFP4_PRIMTS=1`)
- `36c24cf46d` Opt-in NVFP4 KV for non-QAT QSA models
  (`QWEN4EXP_ALLOW_NVFP4_KV=1`; dynamic block scales, no QAT scales needed)
- `8d8e73b586` DFlash speculative decoding with aux hidden-state taps
  (draft KV must stay BF16: `"kv_cache_dtype":"bfloat16"` in
  `--speculative-config`, otherwise acceptance collapses)
- `a8bc621e3b` Screened lm_head (FP8 screen, exact top-k)
- `53b0f9f6ac` / `5a724b7551` Unfused QSA indexer, kept out of side FP8
- `d6c3af601e` FULL CUDA graphs for draft decode (opt-in)
- `397b38087a` MTP draft-vocab screening
- `28d93d5291` Online FP8 for side / MTP-dense / HC layers
- `0541d4cab3` Allow FLASHINFER_CUTEDSL NvFp4 MoE on sm_110

Recipe env gates: `QWEN4EXP_SIDE_FP8`, `QWEN4EXP_MTP_DENSE_FP8`,
`QWEN4EXP_HC_FP8`, `QWEN4EXP_DRAFT_HEAD_FP8`,
`QWEN4EXP_QSA_UNFUSE_INDEXER`, `QWEN4EXP_LM_HEAD_SCREENED`,
`QWEN4EXP_DRAFT_VOCAB=<path>`.

## Measured results (single Thor)

### Official NVFP4 checkpoint (2026-12-22)

NVIDIA official `Qwen4-35B-A3B-NVFP4-nvidia` + DFlash2 (k=7), NVFP4 KV,
1M context, max-num-seqs 3, KV pool 3,247,455 tokens (3.10x of context),
temp 0, unique-nonce cold prefill per request:

| Prompt size | default TTFT (s) | 3patch TTFT (s) | speedup |
|---|---|---|---|
| 144K needle | 34.09-34.20 | 21.67-21.71 | **1.57x (-36.5%)** |
| 512K needle | 134.39-135.74 | 89.53-89.81 | **1.50x (-33.5%)** |
| 1M needle | 295.14-302.45 | 206.04-206.21 | **1.44x (-30.6%)** |

512-token decode bench (steady state, single stream): 201.6/102.3/50.8 ->
228.5/103.8/55.4 tok/s (count +13.3%, code +1.5% — within noise floor,
prose +9.1%).

Accuracy caveat: needle recall is 5/6 on the 3patch 144K run (the one miss
is the known temp-0 ramble mode with TTFT identical to passing cells, not a
retrieval failure; the 512K+1M run is 11/12 with the single FAIL a
truncated generation).

Full tables and raw-artifact inventory:
`docs-thor/thor-bench-table-official-nvfp4-20261222.md`.

### Uncensored checkpoint (2026-12-11/12)

Qwen4-35B-A3B uncensored NVFP4 + DFlash2 (k=7), NVFP4 KV, 1M context,
max-num-seqs 3, KV pool 3,247,455 tokens (3.10x), 512-token bench, temp 0:

| Config | count | code | prose | needle 144K latency |
|---|---|---|---|---|
| Triton dequant QSA | ~180 | ~97 | ~45 tok/s | 33-36 s |
| PrimTS FP4 MMA QSA | 176.3 | 97.0 | 44.2 tok/s | 20-24 s |

3 concurrent code sessions: 202.1 tok/s aggregate.
Kernel-level: PrimTS QSA is 1.65-2.86x the Triton kernel at rows 8-24,
but 0.68-0.78x at single-token decode.

Flash-Next NVFP4 + NVFP4 KV (storage-only Triton path): KV pool 543,108
tokens (2.07x of 262K) at a 5.6 GB pin, bench 77.9/65.3/48.8 tok/s.

## Known limitations

- `indexer_budget=4096` is incompatible with PrimTS
  (`block_topk <= 512`); budget stays 2048. Budget 1024 is also
  unsupported (`persistent_topk` k values).
- Single-token decode without speculation is slower on PrimTS than on
  the Triton kernel; the win is long-context prefill and spec rows.
- Fixed KV byte pins (`--kv-cache-memory-bytes`) are used instead of
  `--gpu-memory-utilization` for reproducible pools alongside other
  services; size them for your own stack.

## Build / run sketch

Build from source for sm110 (see upstream docs for the general flow),
then serve with the gates above, e.g.:

```bash
export QWEN4EXP_QSA_NVFP4_PRIMTS=1
vllm serve <Qwen4-35B-A3B-NVFP4-checkpoint> \
  --quantization modelopt --kv-cache-dtype nvfp4 \
  --max-model-len 1048576 --max-num-seqs 3 \
  --kv-cache-memory-bytes 23800000000 \
  --speculative-config '{"method":"dflash","model":"<Dflash2-drafter>","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16"}'
```

Model weights are not included in this repository; obtain checkpoints
from their publishers under their respective licenses.

## License and credits

Apache License 2.0, same as upstream vLLM. FlashInfer kernels are
Apache 2.0 (flashinfer-ai/flashinfer). Thanks to the vLLM and
FlashInfer projects, to the checkpoint publishers, and to
pastoriomarco, whose public NemoClaw-Thor recipe repository was the
starting reference for the Thor serving setup and the online-FP8
side/HC recipe (P4 gate credit), and to Hiroki for the fork-unique
PrimTS NVFP4 QSA enablement on SM11x (P1) built on FlashInfer's
PrimTS CuTe DSL kernels.
