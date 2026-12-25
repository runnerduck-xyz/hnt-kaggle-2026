Variant: stack_blend3_tau
See train.sh header for training order. Inference: predict.sh (per-clip, deterministic).
Device: inference uses CUDA with bf16 autocast when a GPU with native bf16 is present (same computation as S7c); otherwise it falls back to fp32 on CPU or on older GPUs. CPU fp32 matched S7c on a 40-clip test subset; CPU runtime is roughly 17 s per clip on a laptop CPU.

S8 (submission_04/bundle_s8es): identical to S7c-safe except predict.sh calls assemble.py variant stack_blend3_tau_es, which adds a fixed +1.5 to the Spanish (es) language score after the 0.2 prior correction. The constant is in code (ES_BIAS); weights and train.sh are unchanged.

S9 (submission_04/bundle_s9w): S8 plus six extra Track B v1 members (conE0_42, conE1_42, milv2_43, milmm_42, milaux_42, milfocal_42; five fold models each, same 80-band MIL and front end) averaged with mil 42/44/45 in the Track B v1 branch. train.sh trains them after stage 9 (srcA_f_42 is a byte copy of mil_f_42, the contrastive arms fine-tune from it).

S10 (submission_04/bundle_s10w): S9 without the Spanish bias (predict.sh calls variant stack_blend3_tau). Track B v1 branch has nine members; everything else as S7c-safe.
