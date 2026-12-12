# vllm-thor — Jetson AGX Thor (sm110) 向け非公式 vLLM フォーク

> **非公式フォークです。** NVIDIA、vLLM プロジェクト、FlashInfer とは
> 無関係で、承認も受けていません。上流 vLLM（Apache License 2.0）ベースで、
> ライセンスは本リポジトリの `LICENSE` を参照してください。
> ローカル変更はすべて env gate による opt-in で、既定はオフです
> （特記ある場合を除く）。

## 概要

[vLLM](https://github.com/vllm-project/vllm) の個人フォークで、
NVIDIA Jetson AGX Thor 1台（compute capability 11.0、tcgen05 搭載）で
Qwen4-35B-A3B と Qwen3.8-Flash-Next の NVFP4 チェックポイントを
サービングするために調整しています。NVFP4 KV キャッシュ +
FlashInfer PrimTS FP4 MMA attention（上流では sm100 系に gate されている
カーネル経路を sm110 で有効化）を含みます。

## 動作環境（実測環境）

- Jetson AGX Thor、L4T R39.2.2（JetPack 7.2 系）、Ubuntu 24.04.5 aarch64
- 統合メモリ 128 GB LPDDR5X（273 GB/s）、CUDA 13.2、driver 595.113
- Python 3.12、torch 2.14.0+cu130、flashinfer-python 0.7.6.post1
- ベース: 上流 vLLM main `01aeb8a5`（2026-12-11）

## ブランチ

| ブランチ | 用途 |
|---|---|
| `thor-main-test` | 共通ベース: sm110 MoE gate、Qwen4Exp レシピ移植、DFlash2 有効化 |
| `thor-fn` | Flash-Next 追加分（非QAT QSA モデル向け NVFP4 KV） |
| `thor-fp4mma` | SM11x 向け PrimTS NVFP4 QSA attention（現行 standing） |
| `thor-sm110` | 旧上流ベースの旧プロファイル（参照用） |

## ローカル変更（新しい順）

- `83a6408f61` SM11x 向け PrimTS NVFP4 QSA attention（opt-in）
  （`QWEN4EXP_QSA_NVFP4_PRIMTS=1`）
- `36c24cf46d` 非QAT QSA モデル向け NVFP4 KV（opt-in）
  （`QWEN4EXP_ALLOW_NVFP4_KV=1`。動的ブロックスケールで QAT スケール不要）
- `8d8e73b586` aux hidden-state tap 付き DFlash speculative decoding
  （draft KV は BF16 必須: `--speculative-config` に
  `"kv_cache_dtype":"bfloat16"`。でないと acceptance が崩壊します）
- `a8bc621e3b` screened lm_head（FP8 スクリーン、exact top-k）
- `53b0f9f6ac` / `5a724b7551` unfused QSA indexer、side FP8 対象外化
- `d6c3af601e` draft decode の FULL CUDA graphs（opt-in）
- `397b38087a` MTP draft-vocab screening
- `28d93d5291` side / MTP-dense / HC 層の online FP8
- `0541d4cab3` FLASHINFER_CUTEDSL NvFp4 MoE を sm_110 で許可

レシピ env gate: `QWEN4EXP_SIDE_FP8`、`QWEN4EXP_MTP_DENSE_FP8`、
`QWEN4EXP_HC_FP8`、`QWEN4EXP_DRAFT_HEAD_FP8`、
`QWEN4EXP_QSA_UNFUSE_INDEXER`、`QWEN4EXP_LM_HEAD_SCREENED`、
`QWEN4EXP_DRAFT_VOCAB=<path>`。

## 実測結果（Thor 1台、2026-12-11/12）

Qwen4-35B-A3B uncensored NVFP4 + DFlash2（k=7）、NVFP4 KV、1M コンテキスト、
max-num-seqs 3、KV プール 3,247,455 トークン（3.10倍）、
512 トークン bench、temp 0:

| 構成 | count | code | prose | needle 144K レイテンシ |
|---|---|---|---|---|
| Triton dequant QSA | ~180 | ~97 | ~45 tok/s | 33-36 秒 |
| PrimTS FP4 MMA QSA | 176.3 | 97.0 | 44.2 tok/s | 20-24 秒 |

code 3セッション同時: 合計 202.1 tok/s。
カーネル単体: PrimTS QSA は rows 8-24 で Triton の 1.65-2.86倍、
単トークン decode では 0.68-0.78倍。

Flash-Next NVFP4 + NVFP4 KV（storage-only Triton 経路）:
KV プール 543,108 トークン（262K の 2.07倍、pin 5.6 GB）、
bench 77.9/65.3/48.8 tok/s。

## 既知の制限

- `indexer_budget=4096` は PrimTS と非互換（`block_topk <= 512`）。
  budget は 2048 のままです。1024 も未対応（`persistent_topk` の k 値）。
- speculation なし単トークン decode では PrimTS は Triton より遅いです。
  利点は長文脈プリフィルと spec rows です。
- 再現性のあるプールのため `--gpu-memory-utilization` ではなく
  固定 KV バイト pin（`--kv-cache-memory-bytes`）を使っています。
  自分のスタックに合わせて調整してください。

## ビルド / 起動の概略

sm110 向けにソースビルドし（一般手順は上流ドキュメント参照）、
上記 gate でサービングします。例:

```bash
export QWEN4EXP_QSA_NVFP4_PRIMTS=1
vllm serve <Qwen4-35B-A3B-NVFP4-checkpoint> \
  --quantization modelopt --kv-cache-dtype nvfp4 \
  --max-model-len 1048576 --max-num-seqs 3 \
  --kv-cache-memory-bytes 23800000000 \
  --speculative-config '{"method":"dflash","model":"<Dflash2-drafter>","num_speculative_tokens":7,"kv_cache_dtype":"bfloat16"}'
```

モデル重みは本リポジトリに含まれません。各配布元のライセンスに従って
チェックポイントを入手してください。

## ライセンスと謝辞

上流 vLLM と同じ Apache License 2.0。FlashInfer カーネルも
Apache 2.0（flashinfer-ai/flashinfer）です。vLLM と FlashInfer の
プロジェクト、チェックポイント配布元、そして Thor サービング構成と
レシピ移植の出発点となった公開レシピリポジトリ NemoClaw-Thor の
pastoriomarco 氏に感謝します。
