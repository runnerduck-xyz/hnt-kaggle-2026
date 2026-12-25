"""Write threshold.safetensors (training data only; no test data involved).

1. thr_calib = q-quantile of the max-cosine-to-prototype score on the calibration run's held-out
   KNOWN images (q chosen by the simulated open-set validation).
2. Transfer to the final (all-data) model by quantile matching on TRAINING-image scores:
   r = fraction of the calibration run's own training images scoring below thr_calib;
   thr_final = r-quantile of the final model's scores on its own training images.
   This corrects for score-scale differences between the two runs."""
import argparse
import os

import numpy as np
import torch
from safetensors.torch import save_file

p = argparse.ArgumentParser()
p.add_argument("--calib_run", required=True)
p.add_argument("--final_run", default=None)
p.add_argument("--q", type=float, required=True)
p.add_argument("--out_dir", required=True)
a = p.parse_args()
z = np.load(os.path.join(a.calib_run, "val_cos.npz"))
s, lg, y, kc = z["cos"], z["logits"], z["y"], z["known_classes"]
thr = float(np.quantile(s, a.q))
print(f"calib held-out known n={len(y)} closed acc={(kc[lg.argmax(1)] == y).mean():.4f}  q={a.q} -> cos threshold {thr:.5f}")
if a.final_run:
    tc = np.load(os.path.join(a.calib_run, "train_cos.npy"))
    tf = np.load(os.path.join(a.final_run, "train_cos.npy"))
    r = float((tc < thr).mean())
    thr_f = float(np.quantile(tf, r))
    print(f"calib train-score quantile of threshold r={r:.4f}; final-model threshold {thr_f:.5f} "
          f"(calib train median {np.median(tc):.4f}, final train median {np.median(tf):.4f})")
    thr = thr_f
os.makedirs(a.out_dir, exist_ok=True)
save_file({"threshold": torch.tensor([thr], dtype=torch.float32)}, os.path.join(a.out_dir, "threshold.safetensors"))
print(f"threshold written: {thr:.5f}")
