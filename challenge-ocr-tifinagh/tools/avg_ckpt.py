"""Uniform weight average of same-architecture checkpoints into one safetensors file.
Usage: python tools/avg_ckpt.py OUT_DIR IN_DIR [IN_DIR ...]"""
import sys
from pathlib import Path
from safetensors import safe_open
from safetensors.torch import save_file

out, ins = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
acc, alphabet = {}, None
for d in ins:
    with safe_open(d / "model.safetensors", framework="pt", device="cpu") as h:
        a = h.metadata()["alphabet"]
        assert alphabet in (None, a)
        alphabet = a
        for k in h.keys():
            t = h.get_tensor(k)
            if t.is_floating_point():
                acc[k] = acc.get(k, 0) + t.double() / len(ins)
            else:
                acc[k] = t  # e.g. num_batches_tracked: keep last
out.mkdir(parents=True, exist_ok=True)
save_file({k: (v.float() if v.is_floating_point() else v).contiguous() for k, v in acc.items()},
          out / "model.safetensors", metadata={"alphabet": alphabet})
print("wrote", out, len(acc), "tensors from", [str(d) for d in ins])
