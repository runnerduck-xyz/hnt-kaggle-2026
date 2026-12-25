#!/usr/bin/env bash
# Build a code-and-weights bundle folder + ZIP + SHA-256.
# Usage: tools/make_bundle.sh NAME WEIGHTS_FILE RECIPE   e.g. tools/make_bundle.sh cand_A runs/aug_b/epoch8/model.safetensors R2
set -euo pipefail
name=$1; weights=$2; recipe=$3
root=runs/bundles/$name; rm -rf "$root"; mkdir -p "$root/weights" "$root/tools"
cp baseline.py competition.py rescue.py infer.py train_aug.py train.sh requirements.txt "$root/"
cp tools/stress.py tools/stress_hard.py tools/line_detect.py "$root/tools/"
cp "$weights" "$root/weights/model.safetensors"
cat > "$root/predict.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
python "\$(dirname "\$0")/infer.py" --data "\${DATA_DIR:?}" --test-csv "\${TEST_CSV:?}" \\
    --weights "\${WEIGHTS_DIR:?}" --output "\${OUT_CSV:?}" --recipe $recipe
EOF
chmod +x "$root/predict.sh" "$root/train.sh"
(cd "$root" && sha256sum $(find . -type f ! -name MANIFEST.sha256 | sort) > MANIFEST.sha256)
rm -f "runs/bundles/$name.zip"
(cd runs/bundles && python -c "
import zipfile,os,sys
name=sys.argv[1]
with zipfile.ZipFile(name+'.zip','w',zipfile.ZIP_DEFLATED) as z:
    for d,_,fs in sorted(os.walk(name)):
        for f in sorted(fs):
            p=os.path.join(d,f); zi=zipfile.ZipInfo(os.path.relpath(p,name).replace(os.sep,'/'),(2026,12,19,0,0,0)); zi.compress_type=zipfile.ZIP_DEFLATED
            zi.external_attr=0o755<<16 if f.endswith('.sh') else 0o644<<16
            z.writestr(zi,open(p,'rb').read())
" "$name")
sha256sum "runs/bundles/$name.zip" | tee "runs/bundles/$name.zip.sha256"
