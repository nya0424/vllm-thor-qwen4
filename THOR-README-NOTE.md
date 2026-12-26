# Note on THOR-README.md / THOR-README_ja.md

These two files are carried over verbatim from the private fork branch
`thor-main-036` (final state 2026-12-22). README finalization is still
pending the fork maintainer's own review; treat the content as provisional.

**Benchmark numbers: re-measurement pending.** All performance numbers in
THOR-README.md were measured on the v0.35-era base (fork base
`61fffbc9c8`, bench artifacts dated 2026-12-22). This branch
(`thor-qwen4-036`) rebases the patches onto upstream vLLM `v0.36.0`
(released 2026-12-25). Re-measurement on this base has not been run yet,
so those numbers should not be quoted as representative of this branch.

**Scope of this branch.** `thor-qwen4-036` carries exactly three patches on
top of `v0.36.0`, as separate commits:

1. `[Qwen4Exp] Opt-in NVFP4 KV for non-QAT QSA models (env gate)`
   (`QWEN4EXP_ALLOW_NVFP4_KV=1`)
2. `[Qwen4Exp] Add opt-in online FP8 for side, MTP-dense and HC layers`
   (recipe credit: pastoriomarco, NemoClaw-Thor recipe repository)
3. `[Qwen4Exp] Opt-in PrimTS NVFP4 QSA attention on SM11x (env gate)`
   (PrimTS SM11x enablement by Hiroki; `QWEN4EXP_QSA_NVFP4_PRIMTS=1`)

The other local changes described in THOR-README.md (DFlash2 enablement,
screened lm_head, draft-vocab screening, unfused QSA indexer, FULL CUDA
graphs for draft decode, sm110 MoE gate) are not part of this branch: the
plan is an MTP-first baseline, with DFlash2 to follow later. Note that on
current upstream `main`, NVFP4 KV for any Qwen4Exp architecture (#74467)
and DFlash2 for Qwen4Exp (#72364) have since landed; a future rebase from
this tag to `main` should drop the NVFP4 KV commit in favor of the
upstream removal.