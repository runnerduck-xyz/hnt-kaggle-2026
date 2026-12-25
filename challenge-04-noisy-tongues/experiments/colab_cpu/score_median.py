"""Fixed median ensemble comparison on the original grouped OOF folds."""

import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmark"))
import bench


def main():
    components = bench.components()
    priors = load_file(str(ROOT / "submission_02/bundle_s7c/weights/priors.safetensors"))
    language_prior = priors["log_prior_language"]
    category_prior = priors["log_prior_category"]
    language = (components["lang_stack"] - 0.2 * language_prior).argmax(1)
    dsp, track_b, track_b_absolute = (
        components[name] for name in ("dsp_aug12", "tb_x3", "tb_abs2")
    )
    baseline = ((dsp + track_b + track_b_absolute) / 3 - 0.2 * category_prior).argmax(1)
    assert abs(bench.score(language, baseline)[0] - 0.7042) < 0.00005
    branches = np.stack([dsp, track_b, track_b_absolute])
    centered = branches - branches.max(axis=-1, keepdims=True)
    candidate = (np.median(centered, axis=0) - 0.2 * category_prior).argmax(1)

    def delta(rows=None):
        return bench.score(language, candidate, rows)[0] - bench.score(language, baseline, rows)[0]

    pooled = delta()
    fold_deltas = [delta(np.flatnonzero(bench.FOLD == fold)) for fold in range(5)]
    mean, low, high, probability = bench.paired((language, baseline), (language, candidate))
    rare_labels = [bench.CATS.index(label) for label in (
        "comedy", "travel_events", "autos_vehicles", "howto_style"
    )]
    rare_groups = np.unique(bench.GROUP[bench.Y_CAT[:, rare_labels].any(axis=1)])
    retained = np.flatnonzero(~np.isin(bench.GROUP, rare_groups))
    retained_delta = delta(retained)
    folds_up = sum(change > 0 for change in fold_deltas)

    for name, prediction in (("S7c", baseline), ("Median", candidate)):
        total, lang_score, category_score = bench.score(language, prediction)
        print(f"{name}: total {total:.6f}, language {lang_score:.6f}, category {category_score:.6f}")
    print(f"Pooled delta {pooled:+.6f}; folds {' '.join(f'{d:+.6f}' for d in fold_deltas)}")
    print(f"Bootstrap mean {mean:+.6f}, 90% interval [{low:+.6f}, {high:+.6f}], P(gain) {probability:.3f}")
    print(f"Excluding {len(rare_groups)} rare groups {retained_delta:+.6f}")
    print(f"Changed category rows {np.count_nonzero(baseline != candidate)}")
    passes = pooled >= 0.010 and folds_up >= 4 and probability >= 0.85 and retained_delta > 0
    print(f"GATE: {'PASS' if passes else 'FAIL'}")


if __name__ == "__main__":
    main()
