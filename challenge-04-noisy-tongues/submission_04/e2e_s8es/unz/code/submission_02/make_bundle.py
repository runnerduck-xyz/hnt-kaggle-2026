"""Build a verification bundle for one submission variant.

Usage: python make_bundle.py <variant> <out_dir>
Bundle layout:
  train.sh, predict.sh, README.md
  weights/  (safetensors only)
  code/     (all training + inference code used)
"""
import sys, shutil, hashlib, zipfile, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
variant, out = sys.argv[1], Path(sys.argv[2])
# Blend members (env): BLEND_DSP_PREFIX weight prefix of the augmented DSP MLPs, BLEND_TB_KEYS Track B weight patterns.
DSP_PREFIX = os.environ.get('BLEND_DSP_PREFIX', 'dspaug')
TB_KEYS = os.environ.get('BLEND_TB_KEYS', 'mil_{f}_42')
ABS_KEYS = os.environ.get('BLEND_ABS_KEYS', 'milabs_{f}_42,milabs_{f}_44')
if out.exists():
    shutil.rmtree(out)
(out / 'weights').mkdir(parents=True)
(out / 'code').mkdir()
G3 = ROOT / 'grouped_03'
for arm in ('logmel', 'pcen', 'cnn'):
    for f in range(5):
        for s in (42, 43):
            shutil.copy(G3 / f'{arm}_{f}_{s}.safetensors', out / 'weights' / f'{arm}_{f}_{s}.safetensors')
            if arm != 'cnn':
                shutil.copy(G3 / f'clip_{arm}_{f}_{s}.safetensors', out / 'weights' / f'clip_{arm}_{f}_{s}.safetensors')
for f in range(5):
    for k in ('language', 'category'):
        shutil.copy(G3 / 'extended' / f'{k}_{f}.safetensors', out / 'weights' / f'stack_{k}_{f}.safetensors')
for i in range(3):
    shutil.copy(ROOT / 'submission_01' / 'bundle' / 'weights' / f'dsp{i}.safetensors', out / 'weights' / f'dsp{i}.safetensors')
if 'blend' in variant:
    for k in TB_KEYS.split(',') + (ABS_KEYS.split(',') if variant.startswith('stack_blend3') else []):
        for f in range(5):
            name = k.format(f=f) + '.safetensors'
            shutil.copy(ROOT / 'trackb' / name, out / 'weights' / name)
if 'dspaug' in variant or 'blend' in variant:
    for i in range(3):
        shutil.copy(ROOT / 'aug_dsp' / f'{DSP_PREFIX}{i}.safetensors', out / 'weights' / f'{DSP_PREFIX}{i}.safetensors')
if variant.endswith('_tau'):
    shutil.copy(HERE / 'priors.safetensors', out / 'weights' / 'priors.safetensors')
assert all(p.suffix == '.safetensors' for p in (out / 'weights').iterdir())

# Code: everything that produced the weights, plus inference.
src = {
    'comparison': ['features.py', 'compare.py'],
    'grouped_01': ['prepare.py', 'groups.py', 'mlp.py', 'folds.csv'],
    'grouped_02': ['common.py', 'cache.py'],
    'grouped_03': ['common.py', 'model.py', 'train.py', 'segments.py', 'category.py', 'stack.py', 'evaluate.py', 'pipeline.py', 'PLAN.md', 'README.md'],
    'submission_01/bundle': ['audio_model.py', 'train.py', 'predict.py'],
    'submission_02': ['infer.py', 'assemble.py', 'make_bundle.py', 'make_priors.py'],
    'aug_dsp': ['features_aug.py', 'cv.py', 'cv_tta.py', 'train_full.py', 'test_logits.py', 'corrupt.py', 'features_corrupt.py'],
    'trackb': ['trackb.py', 'trackb_abs.py', 'milnet.py', 'test_logits.py'],
}
for d, files in src.items():
    (out / 'code' / d).mkdir(parents=True, exist_ok=True)
    for fn in files:
        p = ROOT / d / fn
        if p.exists():
            shutil.copy(p, out / 'code' / d / fn)

aug = 'python -u "$HERE/code/aug_dsp/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/aug.npz" ' + DSP_PREFIX + '\n' if ('dspaug' in variant or 'blend' in variant) else ''
augarg = ' "$TMP/aug.npz"' if ('dspaug' in variant or 'blend' in variant) else ''
if 'blend' in variant:
    aug += 'python -u "$HERE/code/trackb/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/trackb.npz" "' + TB_KEYS + '"\n'
    augarg += ' "$TMP/trackb.npz"'
if variant.startswith('stack_blend3'):
    aug += 'python -u "$HERE/code/trackb/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/trackb_abs.npz" "' + ABS_KEYS + '"\n'
    augarg += ' "$TMP/trackb_abs.npz"'
(out / 'predict.sh').write_text(f'''#!/bin/bash
# Env: DATA_DIR (contains test/), TEST_CSV, WEIGHTS_DIR, OUT_CSV
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export SUB02_WEIGHTS="$WEIGHTS_DIR"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
python -u "$HERE/code/submission_02/infer.py" "$TEST_CSV" "$DATA_DIR" "$TMP/logits.npz"
{aug}python -u "$HERE/code/submission_02/assemble.py" "$TMP/logits.npz" {variant} "$OUT_CSV"{augarg}
''', newline='\n')
shutil.copy(HERE / 'train.sh', out / 'train.sh')
shutil.copy(ROOT / 'RULES_GUARD.md', out / 'code' / 'RULES_GUARD.md')
(out / 'README.md').write_text(f'Variant: {variant}\nSee train.sh header for training order. Inference: predict.sh (per-clip, deterministic).\n')

z = out.with_suffix('.zip')
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(out.rglob('*')):
        if p.is_file():
            zf.write(p, p.relative_to(out).as_posix())
h = hashlib.sha256(z.read_bytes()).hexdigest()
(out.parent / (out.name + '.sha256')).write_text(h + '\n')
print(z, h)
