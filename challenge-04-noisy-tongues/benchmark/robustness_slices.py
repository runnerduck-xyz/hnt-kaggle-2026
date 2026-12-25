"""Score frozen Noisy Tongues OOF candidates on training-only group slices."""
import hashlib

import numpy as np
from safetensors.numpy import load_file

import bench


def main():
    fold_file = bench.ROOT / "grouped_01/folds.csv"
    assert hashlib.sha256(fold_file.read_bytes()).hexdigest() == (
        "b2ec71ce3e5c648f6dc1e2d88add5750228d371a6bc4c9db84c3cb36192e5dab"
    )
    components = bench.components()
    priors = load_file(str(bench.ROOT / "submission_02/bundle_blend3_tau/weights/priors.safetensors"))
    baseline = bench.submissions(components)
    language = components["lang_stack"]
    category = (components["dsp_aug12"] + components["tb_x3"] + components["tb_abs2"]) / 3
    candidates = {
        "S5": baseline["S5"],
        "S6": baseline["S6"],
        "S7": ((language - 0.2 * priors["log_prior_language"]).argmax(1),
               (category - 0.2 * priors["log_prior_category"]).argmax(1)),
    }
    rare_languages = np.isin(bench.Y_LANG, [bench.LANG.index(label) for label in ("es", "zu")])
    rare_categories = bench.Y_CAT[:, bench.Y_CAT.sum(axis=0) < 40].any(axis=1)
    slices = {
        "all": np.ones(len(bench.F), dtype=bool),
        "exclude_rare_language_groups": ~np.isin(bench.GROUP, bench.GROUP[rare_languages]),
        "exclude_rare_category_groups": ~np.isin(bench.GROUP, bench.GROUP[rare_categories]),
    }
    slices["exclude_both"] = slices["exclude_rare_language_groups"] & slices["exclude_rare_category_groups"]
    print("slice,clips,groups,model,weighted_f1,language_f1,category_f1,delta_vs_s5,delta_vs_s6,observed_category_f1")
    for name, mask in slices.items():
        index = np.flatnonzero(mask)
        scores = {model: bench.score(*prediction, index) for model, prediction in candidates.items()}
        observed = bench.Y_CAT[index].any(axis=0)
        for model, (weighted, lang, cat) in scores.items():
            predicted = bench.onehot(candidates[model][1][index], len(bench.CATS))
            restricted = bench.macro_f1_multilabel(
                bench.Y_CAT[index][:, observed], predicted[:, observed]
            )
            print(f"{name},{len(index)},{len(np.unique(bench.GROUP[index]))},{model},"
                  f"{weighted:.5f},{lang:.5f},{cat:.5f},"
                  f"{weighted - scores['S5'][0]:+.5f},{weighted - scores['S6'][0]:+.5f},"
                  f"{restricted:.5f}")


if __name__ == "__main__":
    main()
