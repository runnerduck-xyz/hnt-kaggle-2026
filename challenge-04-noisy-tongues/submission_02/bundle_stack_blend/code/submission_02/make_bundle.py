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
    for f in range(5):
        shutil.copy(ROOT / 'trackb' / f'mil_{f}_42.safetensors', out / 'weights' / f'mil_{f}_42.safetensors')
if 'dspaug' in variant or 'blend' in variant:
    for i in range(3):
        shutil.copy(ROOT / 'aug_dsp' / f'dspaug{i}.safetensors', out / 'weights' / f'dspaug{i}.safetensors')
assert all(p.suffix == '.safetensors' for p in (out / 'weights').iterdir())

# Code: everything that produced the weights, plus inference.
src = {
    'comparison': ['features.py', 'compare.py'],
    'grouped_01': ['prepare.py', 'groups.py', 'mlp.py', 'folds.csv'],
    'grouped_02': ['common.py', 'cache.py'],
    'grouped_03': ['common.py', 'model.py', 'train.py', 'segments.py', 'category.py', 'stack.py', 'evaluate.py', 'pipeline.py', 'PLAN.md', 'README.md'],
    'submission_01/bundle': ['audio_model.py', 'train.py', 'predict.py'],
    'submission_02': ['infer.py', 'assemble.py', 'make_bundle.py'],
    'aug_dsp': ['features_aug.py', 'cv.py', 'cv_tta.py', 'train_full.py', 'test_logits.py', 'corrupt.py', 'features_corrupt.py'],
    'trackb': ['trackb.py', 'milnet.py', 'test_logits.py'],
}
for d, files in src.items():
    (out / 'code' / d).mkdir(parents=True, exist_ok=True)
    for fn in files:
        p = ROOT / d / fn
        if p.exists():
            shutil.copy(p, out / 'code' / d / fn)

aug = 'python -u "$HERE/code/aug_dsp/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/aug.npz"\n' if ('dspaug' in variant or 'blend' in variant) else ''
augarg = ' "$TMP/aug.npz"' if ('dspaug' in variant or 'blend' in variant) else ''
if 'blend' in variant:
    aug += 'python -u "$HERE/code/trackb/test_logits.py" "$TEST_CSV" "$DATA_DIR" "$WEIGHTS_DIR" "$TMP/trackb.npz"\n'
    augarg += ' "$TMP/trackb.npz"'
(out / 'predict.sh').write_text(f'''#!/bin/bash
# Env: DATA_DIR (contains test/), TEST_CSV, WEIGHTS_DIR, OUT_CSV
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export SUB02_WEIGHTS="$WEIGHTS_DIR"
TMP="$(mktemp -d)"
python -u "$HERE/code/submission_02/infer.py" "$TEST_CSV" "$DATA_DIR" "$TMP/logits.npz"
{aug}python -u "$HERE/code/submission_02/assemble.py" "$TMP/logits.npz" {variant} "$OUT_CSV"{augarg}
''', newline='\n')
(out / 'train.sh').write_text('''#!/bin/bash
# Env: DATA_DIR (train/, train.csv), OUT_DIR, SEED. Offline, from scratch.
# Order reproduces the stages that produced weights/ (see code/grouped_03/README.md):
#  1. code/comparison/features.py            denoised descriptor cache
#  2. code/grouped_01/prepare.py             DSP inputs; folds.csv is the frozen split
#  3. code/grouped_02/cache.py               80-band log-mel cache
#  4. code/grouped_03/segments.py            segment features
#  5. code/grouped_03/pipeline.py            logmel/pcen x-vectors, clip MLPs, stack (+ --cnn for SplitCNN)
#  6. code/submission_01/bundle/train.py     full-data DSP MLPs (dsp0-2)
#  7. code/aug_dsp/features_aug.py 4 then code/aug_dsp/train_full.py   augmented DSP MLPs (dspaug0-2)
#  8. code/trackb/trackb.py <fold> 42 for fold 0..4                    Track B MIL nets (mil_f_42)
# Each script writes into its own folder; copy resulting *.safetensors into $OUT_DIR with the names in weights/.
set -euo pipefail
echo "See header: staged pipeline; scripts use repository-relative paths." >&2
''', newline='\n')
(out / 'README.md').write_text(f'Variant: {variant}\nSee train.sh header for training order. Inference: predict.sh (per-clip, deterministic).\n')

z = out.with_suffix('.zip')
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(out.rglob('*')):
        if p.is_file():
            zf.write(p, p.relative_to(out).as_posix())
h = hashlib.sha256(z.read_bytes()).hexdigest()
(out.parent / (out.name + '.sha256')).write_text(h + '\n')
print(z, h)
