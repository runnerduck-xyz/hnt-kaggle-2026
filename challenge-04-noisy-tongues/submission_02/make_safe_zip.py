"""Zip bundle_s7c_safe exactly the way make_bundle.py zips a bundle (sorted paths, deflate, bundle-relative names)."""
import hashlib, zipfile
from pathlib import Path
out = Path(__file__).resolve().parent / 'bundle_s7c_safe'
z = out.with_suffix('.zip')
assert not z.exists(), 'refusing to overwrite an existing zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(out.rglob('*')):
        if p.is_file():
            zf.write(p, p.relative_to(out).as_posix())
h = hashlib.sha256(z.read_bytes()).hexdigest()
(out.parent / (out.name + '.sha256')).write_text(h + '\n')
names = zipfile.ZipFile(z).namelist()
print(z, h, len(names), 'files', z.stat().st_size, 'bytes')
