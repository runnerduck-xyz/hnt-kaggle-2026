Variant: stack_blend3_tau
See train.sh header for training order. Inference: predict.sh (per-clip, deterministic).
Device: inference uses CUDA with bf16 autocast when a GPU with native bf16 is present (same computation as S7c); otherwise it falls back to fp32 on CPU or on older GPUs. CPU fp32 matched S7c on a 40-clip test subset; CPU runtime is roughly 17 s per clip on a laptop CPU.

S8 (submission_04/bundle_s8es): identical to S7c-safe except predict.sh calls assemble.py variant stack_blend3_tau_es, which adds a fixed +1.5 to the Spanish (es) language score after the 0.2 prior correction. The constant is in code (ES_BIAS); weights and train.sh are unchanged.

S10n (submission_04/bundle_s10n): S8 plus a fixed +1.0 on the news_politics category score (NEWS_BIAS in assemble.py, variant stack_blend3_tau_es_news). Weights and train.sh unchanged.
