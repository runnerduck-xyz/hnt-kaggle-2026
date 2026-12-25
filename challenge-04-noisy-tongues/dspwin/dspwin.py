"""Window-level background and temporal-change DSP descriptors (CLAUDE_S7C_SCORE_PLAN.md item 3).

Per clip (original audio, mono, 16 kHz, unit-std like the existing DSP path), 2 s windows at 1 s stride
with the tail window included. Frames: 25 ms Hann, 20 ms hop, 512-point FFT.
Per window, 20 descriptors:
  8 raw log band energies (8 log-spaced bands, 60 Hz - 8 kHz, mean frame power),
  8 floor-subtracted log band energies (window band power minus 1.5 x the clip's 20th-percentile frame band
    power, floored at 10% of the window power; mirrors the existing DSP 'clean' rule),
  spectral flux (mean positive log-spectrum change between frames),
  spectral flatness (mean log geometric/arithmetic ratio),
  harmonicity (mean best normalized autocorrelation over 2.5-20 ms lags, frames above the clip's median energy),
  pause fraction (share of frames more than 10 dB below the clip's 90th-percentile frame energy).
Each descriptor is pooled over windows by median, interquartile range, 90th percentile and mean absolute
adjacent-window change: 80 features per clip. Per-clip deterministic; no cross-clip statistics.

Usage: python dspwin/dspwin.py   (writes dspwin/train_feats.npz for grouped_01/folds.csv order)
"""
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft, irfft
from scipy.signal import resample_poly

SR, WIN, HOP, NFFT = 16000, 400, 320, 512
FPS = SR // HOP  # 50 frames per second
WF, WS = 2 * FPS, FPS  # 2 s windows, 1 s stride, in frames
_f = np.fft.rfftfreq(NFFT, 1 / SR)
_edges = np.geomspace(60, 8000, 9)
BANDS = np.stack([(_f >= lo) & (_f < hi) for lo, hi in zip(_edges[:-1], _edges[1:])]).astype('f4')
HANN = np.hanning(WIN).astype('f4')
NAMES = [f'band{i}' for i in range(8)] + [f'clean{i}' for i in range(8)] + ['flux', 'flatness', 'harmonicity', 'pause']
FEATURE_NAMES = [f'{n}_{s}' for n in NAMES for s in ('median', 'iqr', 'p90', 'delta')]


def load(path):
    x, sr = sf.read(str(path), dtype='float32', always_2d=True)
    x = x.mean(1)
    if not x.size or not np.isfinite(x).all() or abs(x).max() < 1e-10:
        return None
    if sr != SR:
        x = resample_poly(x, SR, sr).astype('f4')
    if len(x) < 2 * SR:
        x = np.pad(x, (0, 2 * SR - len(x)))
    return x / max(x.std(), 1e-6)


def describe(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, WIN)[::HOP] * HANN
    spec = np.abs(rfft(frames, n=NFFT)) ** 2 + 1e-10  # (n, 257)
    band = spec @ BANDS.T + 1e-10  # (n, 8)
    floor = np.percentile(band, 20, axis=0)
    logspec = np.log(spec)
    flux = np.r_[0.0, np.maximum(np.diff(logspec, axis=0), 0).mean(1)]
    flat = logspec.mean(1) - np.log(spec.mean(1))
    energy = np.log(spec.sum(1))
    # harmonicity: normalized autocorrelation from the power spectrum, best lag in 2.5-20 ms
    ac = irfft(spec, n=NFFT)[:, :321]
    ac = ac / np.maximum(ac[:, :1], 1e-10)
    harm = ac[:, 40:321].max(1)
    loud = energy > np.median(energy)
    pause = energy < np.percentile(energy, 90) - np.log(10.0)
    n = len(spec)
    starts = np.unique(np.r_[np.arange(0, max(n - WF, 0) + 1, WS), max(n - WF, 0)])
    rows = []
    for s in starts:
        sl = slice(s, s + WF)
        bw = band[sl].mean(0)
        clean = np.maximum(bw - 1.5 * floor, .1 * bw)
        lw = loud[sl]
        rows.append(np.r_[np.log(bw), np.log(clean), flux[sl].mean(), flat[sl].mean(),
                          harm[sl][lw].mean() if lw.any() else 0.0, pause[sl].mean()])
    W = np.asarray(rows, 'f8')  # (windows, 20)
    q25, med, q75, p90 = np.percentile(W, [25, 50, 75, 90], axis=0)
    delta = np.abs(np.diff(W, axis=0)).mean(0) if len(W) > 1 else np.zeros(W.shape[1])
    return np.stack([med, q75 - q25, p90, delta], 1).ravel().astype('f4')  # (80,) ordered as FEATURE_NAMES


def features(path):
    x = load(path)
    return None if x is None else describe(x)


if __name__ == '__main__':
    root = Path(__file__).resolve().parent.parent
    rows = list(csv.DictReader((root / 'grouped_01' / 'folds.csv').open()))
    t0 = time.time()
    out = np.zeros((len(rows), len(FEATURE_NAMES)), 'f4')
    ok = np.ones(len(rows), bool)
    with ThreadPoolExecutor(6) as pool:
        for i, z in enumerate(pool.map(features, [root / 'data' / r['audio_path'] for r in rows])):
            if z is None:
                ok[i] = False
            else:
                out[i] = z
            if i % 500 == 0:
                print(time.strftime('%H:%M:%S'), i, len(rows), round(time.time() - t0, 1), flush=True)
    assert np.isfinite(out).all()
    np.savez(Path(__file__).resolve().parent / 'train_feats.npz', ids=np.array([r['Id'] for r in rows]), X=out, ok=ok,
             names=np.array(FEATURE_NAMES))
    print('saved', out.shape, 'failed', int((~ok).sum()), 'seconds', round(time.time() - t0, 1), flush=True)
