"""Score the registered Track B focal-loss experiment on saved OOF logits."""
import sys
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "benchmark"))
import bench

components = bench.components()
priors = load_file(str(ROOT / "submission_02/bundle_s7c_safe/weights/priors.safetensors"))
language = (components["lang_stack"] - .2 * priors["log_prior_language"]).argmax(1)
category_scores = (components["dsp_aug12"] + components["tb_x3"] + components["tb_abs2"]) / 3
category_scores -= .2 * priors["log_prior_category"]
baseline = category_scores.argmax(1)
candidate_scores = category_scores.copy()
original = log_softmax(bench._trackb("mil_{}_42.npz")[:, 5:], axis=1)

for fold in range(5):
    held_out = bench.FOLD == fold
    with np.load(HERE / f"milfocal_{fold}_42.npz", allow_pickle=False) as output:
        assert np.array_equal(output["ids"], bench.F.Id.values[held_out])
        logits = output["logits"][:, 5:]
        assert np.isfinite(logits).all()
        candidate_scores[held_out] += (log_softmax(logits, axis=1) - original[held_out]) / 9
candidate = candidate_scores.argmax(1)


def delta(indices=None):
    return bench.score(language, candidate, indices)[0] - bench.score(language, baseline, indices)[0]


fold_gains = [delta(np.flatnonzero(bench.FOLD == fold)) for fold in range(5)]
mean, low, high, probability = bench.paired((language, baseline), (language, candidate))
truth = bench.Y_CAT.argmax(1)
rare = [bench.CATS.index(name) for name in ("comedy", "travel_events", "autos_vehicles", "howto_style")]
groups = np.unique(bench.GROUP[np.isin(truth, rare)])
assert len(groups) == 29
robust_gain = delta(np.flatnonzero(~np.isin(bench.GROUP, groups)))
assert round(bench.score(language, baseline)[0], 4) == .7042
print("S7c total, language, category:", bench.score(language, baseline))
print("Focal total, language, category:", bench.score(language, candidate))
print(f"Pooled {delta():+.6f}; fold deltas:", [round(x, 6) for x in fold_gains])
print(f"Group bootstrap {mean:+.6f} [{low:+.6f}, {high:+.6f}], P(gain) {probability:.3f}")
print(f"Without {len(groups)} rare-category groups: {robust_gain:+.6f}")
education = bench.CATS.index("education")
for name in ("news_politics", "entertainment", "science_technology"):
    label = bench.CATS.index(name)
    fixes = ((truth == label) & (baseline == education) & (candidate == label)).sum()
    regressions = ((truth == label) & (baseline == label) & (candidate == education)).sum()
    print(f"{name}: education corrections {fixes}, regressions {regressions}")
passed = delta() >= .010 and probability >= .85 and sum(x > 0 for x in fold_gains) >= 4 and robust_gain > 0
print("GATE:", "PASS" if passed else "FAIL")
