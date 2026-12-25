"""Wax-cylinder corruption augmentation, modelled on the official story:
hiss, crackle, crowd murmur, warping (wow/flutter), cracks (dropouts),
smoke/water damage (band-limiting), plus clipping and room reverb.
Train audio only; noise sources are clips from the SAME fold.

corrupt(x, rng, babble_pool) -> corrupted waveform (16 kHz float32)
"""
import numpy as np
from scipy.signal import butter, sosfilt, fftconvolve

SR = 16000


def _pink(n, rng):
    w = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.arange(len(w)) + 1.0
    return np.fft.irfft(w / np.sqrt(f), n).astype('f')


def _mix(x, noise, snr_db):
    return x + noise * (x.std() / max(noise.std(), 1e-8)) * 10 ** (-snr_db / 20)


def corrupt(x, rng, babble):
    x = x.astype('f').copy()
    n = len(x)
    # warping: wow/flutter = slow time-varying resampling
    if rng.random() < .5:
        t = np.arange(n) / SR
        depth = rng.uniform(.002, .02)
        rate = rng.uniform(.3, 4)
        warp = t + depth / (2 * np.pi * rate) * np.sin(2 * np.pi * rate * t + rng.uniform(0, 6.3))
        x = np.interp(np.clip(warp, 0, t[-1]) * SR, np.arange(n), x).astype('f')
    # smoke/water damage: band-limit
    if rng.random() < .6:
        lo = rng.uniform(80, 500)
        hi = rng.uniform(2500, 7000)
        x = sosfilt(butter(4, [lo, hi], 'bandpass', fs=SR, output='sos'), x).astype('f')
    # room reverb
    if rng.random() < .35:
        L = int(SR * rng.uniform(.15, .8))
        ir = rng.standard_normal(L).astype('f') * np.exp(-np.arange(L) / (SR * rng.uniform(.05, .25)))
        ir[0] = 1
        x = fftconvolve(x, ir / np.abs(ir).sum() * 4, mode='full')[:n].astype('f')
    # crowd murmur: babble of 3-6 other clips
    if rng.random() < .6 and len(babble) >= 3:
        k = rng.integers(3, 7)
        b = np.zeros(n, 'f')
        for j in rng.choice(len(babble), k, replace=False):
            s = babble[j]
            if len(s) < n:
                s = np.tile(s, n // len(s) + 1)
            o = rng.integers(0, len(s) - n + 1)
            b += s[o:o + n] / max(s.std(), 1e-6)
        x = _mix(x, b, rng.uniform(3, 20))
    # hiss
    if rng.random() < .7:
        noise = rng.standard_normal(n).astype('f') if rng.random() < .5 else _pink(n, rng)
        x = _mix(x, noise, rng.uniform(0, 25))
    # crackle: sparse clicks/pops
    if rng.random() < .6:
        rate = rng.uniform(2, 60)  # per second
        m = rng.poisson(rate * n / SR)
        pos = rng.integers(0, n, m)
        amp = rng.standard_normal(m) * x.std() * rng.uniform(1, 8)
        c = np.zeros(n, 'f')
        c[pos] = amp
        width = rng.integers(2, 30)
        c = np.convolve(c, np.hanning(width), mode='same').astype('f')
        x = x + c
    # cracks: dropouts
    if rng.random() < .3:
        for _ in range(rng.integers(1, 8)):
            L = int(SR * rng.uniform(.02, .3))
            s = rng.integers(0, max(n - L, 1))
            x[s:s + L] *= rng.uniform(0, .2)
    # clipping / saturation
    if rng.random() < .3:
        g = rng.uniform(1.5, 6)
        x = (np.tanh(g * x / max(np.abs(x).max(), 1e-6)) / np.tanh(g)).astype('f') * x.std()
    return x.astype('f')
