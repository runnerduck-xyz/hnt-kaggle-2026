"""Passage-grouped train/holdout split for language-prior experiments.

Rows sharing any consecutive N-word span are linked (union-find). Whole components go to
one side. Oversized components are reported; holdout is filled from components under a cap.

Usage: python tools/grouped_split.py --data data --out runs/grouped_split
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import dataset_split, normalize, read_rows, train_csv, write_rows  # noqa: E402


def shingles(text, n):
    words = text.split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def components(rows, n):
    parent = {name: name for name in rows}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for name, text in rows.items():
        for span in shingles(text, n):
            if span in owner:
                a, b = find(name), find(owner[span])
                if a != b:
                    parent[a] = b
            else:
                owner[span] = name
    groups = defaultdict(list)
    for name in rows:
        groups[find(name)].append(name)
    return list(groups.values())


def overlap(fit, held, n):
    spans = set().union(*(shingles(t, n) for t in fit.values()))
    eligible = [t for t in held.values() if len(t.split()) >= n]
    hit = sum(bool(shingles(t, n) & spans) for t in eligible)
    return {"eligible": len(eligible), "share_span": hit}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/grouped_split"))
    parser.add_argument("--n", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=0.12)
    parser.add_argument("--max-component", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    rows = {k: normalize(v) for k, v in read_rows(train_csv(args.data)).items()}
    fit0, held0 = dataset_split(rows, 42)
    report = {"random_split_overlap": overlap(fit0, held0, args.n)}
    groups = components(rows, args.n)
    sizes = sorted(map(len, groups), reverse=True)
    report["components"] = {"count": len(groups), "largest": sizes[:10],
                            "singletons": sum(s == 1 for s in sizes),
                            "rows_in_components_gt_cap": sum(s for s in sizes
                                                             if s > args.max_component),
                            "size_hist": dict(sorted(Counter(
                                min(s, 1000) if s < 10 else (10 * (s // 10) if s < 100 else 100)
                                for s in sizes).items()))}
    eligible = [g for g in groups if len(g) <= args.max_component]
    random.Random(args.seed).shuffle(eligible)
    target = round(len(rows) * args.fraction)
    held = set()
    for group in eligible:
        if len(held) >= target:
            break
        held.update(group)
    fit = {k: v for k, v in rows.items() if k not in held}
    holdout = {k: v for k, v in rows.items() if k in held}
    report["grouped_split"] = {"fit": len(fit), "holdout": len(holdout),
                               "overlap": overlap(fit, holdout, args.n),
                               "overlap_3gram": overlap(fit, holdout, 3),
                               "missing_glyphs_in_fit": sorted(set("".join(holdout.values()))
                                                               - set("".join(fit.values()))),
                               "holdout_len_median": sorted(map(len, holdout.values()))[len(holdout) // 2],
                               "config": vars(args) | {"data": str(args.data), "out": str(args.out)}}
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "holdout.csv", holdout)
    write_rows(args.out / "fit.csv", fit)
    (args.out / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
