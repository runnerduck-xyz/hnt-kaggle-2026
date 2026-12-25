"""Train-only grouped OOF screen of modulation features on the mel cache.

Run from Challenge 4 with python -I experiments/colab_signal/modulation.py.
The diagnostic does not fit, read, or score competition test audio.
"""

import os
from pathlib import Path
import sys

for variable in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from safetensors.numpy import load_file
from scipy.signal import welch
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
import bench

FRAMES_PER_SECOND = 50
MODULATION_EDGES = (0.1, 0.5, 1, 2, 4, 8, 16, 25.1)
BLEND_WEIGHT = 0.15
PRIOR_STRENGTH = 0.2


def clip_features(mel):
    bands = mel.reshape(len(mel), 8, 10).mean(axis=2, dtype=np.float32)
    spectral = np.concatenate((bands.mean(axis=0), bands.std(axis=0)))

    # Normalization keeps modulation features separate from mean spectral level.
    frequencies, power = welch(
        bands, fs=FRAMES_PER_SECOND, nperseg=min(512, len(bands)), nfft=512,
        axis=0, detrend="constant",
    )
    totals = np.maximum(power[1:].sum(axis=0), 1e-12)
    modulation = [
        np.log1p(100 * power[(frequencies >= low) & (frequencies < high)].sum(axis=0) / totals)
        for low, high in zip(MODULATION_EDGES, MODULATION_EDGES[1:])
    ]
    return spectral, np.concatenate(modulation)


def extract_features():
    cache_dir = ROOT / "grouped_02"
    with np.load(cache_dir / "net.npz", allow_pickle=False) as metadata:
        if not np.array_equal(metadata["ids"], bench.F.Id.to_numpy()):
            raise ValueError("Mel cache and grouped folds disagree on ID order")
    lengths = np.load(cache_dir / "lengths.npy", allow_pickle=False)
    if len(lengths) != len(bench.F) or np.any(lengths <= 0):
        raise ValueError("Invalid mel cache clip lengths")
    mel = np.memmap(cache_dir / "mel.bin", mode="r", dtype=np.uint8).reshape(-1, 80)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    if offsets[-1] != len(mel):
        raise ValueError("Mel cache frame count does not match clip lengths")
    spectral, modulation = zip(*[
        clip_features(mel[start:stop]) for start, stop in zip(offsets, offsets[1:])
    ])
    return np.stack(spectral), np.stack(modulation)


def grouped_log_probabilities(features, labels):
    output = np.empty((len(labels), len(bench.CATS)), dtype=np.float64)
    for fold in np.unique(bench.FOLD):
        held_out = bench.FOLD == fold
        train = ~held_out
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
        model.fit(scaler.transform(features[train]), labels[train])
        if not np.array_equal(model.classes_, np.arange(len(bench.CATS))):
            raise ValueError(f"Fold {fold} does not cover every category")
        output[held_out] = model.predict_log_proba(scaler.transform(features[held_out]))
    return output


def main():
    spectral, modulation = extract_features()
    labels = bench.Y_CAT.argmax(axis=1)
    control = grouped_log_probabilities(spectral, labels)
    extended = grouped_log_probabilities(np.column_stack((spectral, modulation)), labels)
    components = bench.components()
    priors = load_file(str(ROOT / "submission_02" / "bundle_s7c" / "weights" / "priors.safetensors"))
    language = (components["lang_stack"] - PRIOR_STRENGTH * priors["log_prior_language"]).argmax(1)
    category_bias = PRIOR_STRENGTH * priors["log_prior_category"]
    base = sum(components[name] for name in ("dsp_aug12", "tb_x3", "tb_abs2")) / 3
    baseline = (base - category_bias).argmax(1)
    rare_labels = [bench.CATS.index(name) for name in (
        "comedy", "travel_events", "autos_vehicles", "howto_style"
    )]
    rare_groups = np.unique(bench.GROUP[np.isin(labels, rare_labels)])
    common = np.flatnonzero(~np.isin(bench.GROUP, rare_groups))
    print(f"Clips: {len(labels)}. Spectral features: {spectral.shape[1]}. Modulation features: {modulation.shape[1]}.")
    print(f"S7c: {bench.score(language, baseline)[0]:.8f}")
    for name, log_probabilities in (("Spectral control", control), ("Spectral + modulation", extended)):
        candidate = ((1 - BLEND_WEIGHT) * base + BLEND_WEIGHT * log_softmax(log_probabilities, axis=1) - category_bias).argmax(1)
        delta = bench.score(language, candidate)[0] - bench.score(language, baseline)[0]
        fold_deltas = []
        for fold in np.unique(bench.FOLD):
            rows = np.flatnonzero(bench.FOLD == fold)
            fold_deltas.append(bench.score(language, candidate, rows)[0] - bench.score(language, baseline, rows)[0])
        mean, low, high, probability = bench.paired((language, baseline), (language, candidate))
        common_delta = bench.score(language, candidate, common)[0] - bench.score(language, baseline, common)[0]
        print(f"{name}: stand-alone category F1 {bench.score(language, log_probabilities.argmax(1))[2]:.6f}")
        print(f"  Blend delta {delta:+.6f}; fold deltas {', '.join(f'{v:+.6f}' for v in fold_deltas)}")
        print(f"  Paired bootstrap {mean:+.6f} [{low:+.6f}, {high:+.6f}]; P(gain) {probability:.3f}")
        print(f"  Without {len(rare_groups)} rare groups: {common_delta:+.6f}")


if __name__ == "__main__":
    main()
