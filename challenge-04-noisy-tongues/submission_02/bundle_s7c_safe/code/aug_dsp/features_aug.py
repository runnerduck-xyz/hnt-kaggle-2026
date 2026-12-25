"""Feature-level augmentation for the DSP category model (train only).

For every training clip compute the submission_01 DSP descriptor (436 dims) on
the original audio plus A augmented copies:
  - random sub-crop keeping 60-100% of the clip
  - speed perturbation 0.9-1.1 (resample)
  - random smooth spectral EQ (+-6 dB) applied to the power spectrum
  - additive noise from another clip of the SAME fold at 8-25 dB SNR
    (same fold keeps validation audio out of other folds' training data)
Writes aug_dsp/features.npz: X (n, 1+A, 436), ids.
Usage: python features_aug.py [A]
"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'submission_01' / 'bundle'))
from audio_model import describe, dsp, bank, window, rfft, resample_poly, sf, np, ThreadPoolExecutor
import csv, time

rows = list(csv.DictReader((ROOT / 'grouped_01' / 'folds.csv').open()))
ids = [r['Id'] for r in rows]
fold = np.array([int(r['fold']) for r in rows])
paths = [ROOT / 'data' / r['audio_path'] for r in rows]
A = int(sys.argv[1]) if len(sys.argv) > 1 else 4


def load(i):
    x, sr = sf.read(paths[i], dtype='float32', always_2d=True)
    x = x.mean(1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr)
    return x


def desc(x, eq=None):
    if len(x) < 16000:
        x = np.pad(x, (0, 16000 - len(x)))
    x = x / max(x.std(), 1e-6)
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::320]
    p = (np.abs(rfft(frames * window, n=512)) ** 2) @ bank.T
    if eq is not None:
        p = p * eq
    floor = np.partition(p, len(p) // 5, axis=0)[len(p) // 5]
    clean = np.maximum(p - 1.5 * floor, .1 * p)
    return np.r_[describe(clean)[48:], dsp(x, clean)].astype('f')


def work(i):
    rng = np.random.default_rng(int(sys.argv[3]) * 100000 + i if len(sys.argv) > 3 else 1000 + i)
    x = load(i)
    out = [desc(x)]
    same = np.flatnonzero(fold == fold[i])
    for _ in range(A):
        z = x
        keep = rng.uniform(.6, 1.0)
        L = int(len(z) * keep)
        s = rng.integers(0, len(z) - L + 1)
        z = z[s:s + L]
        if rng.random() < .7:
            up = int(rng.choice([9, 19, 21, 11]))
            down = {9: 10, 19: 20, 21: 20, 11: 10}[up]
            z = resample_poly(z, up, down).astype('f')
        if rng.random() < .7:
            j = int(rng.choice(same[same != i]))
            nz = load(j)
            if len(nz) < len(z):
                nz = np.tile(nz, len(z) // len(nz) + 1)
            o = rng.integers(0, len(nz) - len(z) + 1)
            nz = nz[o:o + len(z)]
            snr = rng.uniform(8, 25)
            z = z + nz * (z.std() / max(nz.std(), 1e-6)) * 10 ** (-snr / 20)
        eq = None
        if rng.random() < .8:
            knots = rng.uniform(-6, 6, 6)
            eq = (10 ** (np.interp(np.linspace(0, 5, bank.shape[0]), np.arange(6), knots) / 10)).astype('f')
        out.append(desc(z.astype('f'), eq))
    return np.stack(out)


if __name__ == '__main__':
    t = time.time()
    res = []
    with ThreadPoolExecutor(6) as pool:
        for k, r in enumerate(pool.map(work, range(len(ids)))):
            res.append(r)
            if k % 250 == 0:
                print(k, round(time.time() - t), flush=True)
    X = np.stack(res)
    assert np.isfinite(X).all()
    np.savez(HERE / (sys.argv[2] if len(sys.argv) > 2 else "features.npz"), X=X, ids=np.array(ids))
    print('done', X.shape, round(time.time() - t))
