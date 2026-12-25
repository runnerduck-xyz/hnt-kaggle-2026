"""DSP descriptors on original + A story-corrupted copies per train clip.
Each copy: sub-crop 60-100%, speed 0.9-1.1, random smooth EQ, then corrupt()
(hiss, crackle, babble, wow/flutter, band-limit, reverb, dropouts, clipping).
Babble/noise sources: 24 preloaded clips from the SAME fold.
Usage: python features_corrupt.py A out.npz seed
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import features_aug as fa
from corrupt import corrupt
from features_aug import np, ThreadPoolExecutor, resample_poly, bank
import time

A, out, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
pool_ids = {}
for f in range(5):
    r = np.random.default_rng(seed * 7 + f)
    pool_ids[f] = r.choice(np.flatnonzero(fa.fold == f), 24, replace=False)
with ThreadPoolExecutor(12) as ex:
    flat = [i for f in range(5) for i in pool_ids[f]]
    audio = dict(zip(flat, ex.map(fa.load, flat)))
babble = {f: [audio[i] for i in pool_ids[f]] for f in range(5)}


def work(i):
    rng = np.random.default_rng(seed * 100000 + i)
    x = fa.load(i)
    res = [fa.desc(x)]
    pool = [b for j, b in zip(pool_ids[fa.fold[i]], babble[fa.fold[i]]) if j != i]
    for _ in range(A):
        L = int(len(x) * rng.uniform(.6, 1.0))
        s = rng.integers(0, len(x) - L + 1)
        z = x[s:s + L]
        if rng.random() < .5:
            up = int(rng.choice([9, 19, 21, 11]))
            z = resample_poly(z, up, {9: 10, 19: 20, 21: 20, 11: 10}[up]).astype('f')
        z = corrupt(z, rng, pool)
        eq = None
        if rng.random() < .6:
            knots = rng.uniform(-6, 6, 6)
            eq = (10 ** (np.interp(np.linspace(0, 5, bank.shape[0]), np.arange(6), knots) / 10)).astype('f')
        res.append(fa.desc(z, eq))
    return np.stack(res)


if __name__ == '__main__':
    t = time.time()
    rows = []
    with ThreadPoolExecutor(12) as ex:
        for k, r in enumerate(ex.map(work, range(len(fa.ids)))):
            rows.append(r)
            if k % 250 == 0:
                print(k, round(time.time() - t), flush=True)
    X = np.stack(rows)
    assert np.isfinite(X).all()
    np.savez(HERE / out, X=X, ids=np.array(fa.ids))
    print('done', X.shape, round(time.time() - t), flush=True)
