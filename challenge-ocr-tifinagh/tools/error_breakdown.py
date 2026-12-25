"""Break OCR errors into operation types for one prediction CSV against references.

Usage: python tools/error_breakdown.py REF.csv PRED.csv [--profiles P.json] [--out report.json]
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from competition import image_score, normalize, read_rows  # noqa: E402


def operations(ref, hyp):
    """Return Levenshtein alignment as a list of (op, ref_char, hyp_char, ref_index)."""
    n, m = len(ref), len(hyp)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        table[i][0] = i
    for j in range(m + 1):
        table[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            table[i][j] = min(table[i - 1][j] + 1, table[i][j - 1] + 1,
                              table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and table[i][j] == table[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                ops.append(("sub", ref[i - 1], hyp[j - 1], i - 1))
            i, j = i - 1, j - 1
        elif i and table[i][j] == table[i - 1][j] + 1:
            ops.append(("del", ref[i - 1], "", i - 1))
            i -= 1
        else:
            ops.append(("ins", "", hyp[j - 1], i))
            j -= 1
    return ops[::-1]


def image_report(ref, hyp):
    ref, hyp = normalize(ref), normalize(hyp)
    score, cer, wer = image_score(ref, hyp)
    ops = operations(ref, hyp)
    kinds = Counter(op for op, *_ in ops)
    space = sum(" " in (a, b) for _, a, b, _ in ops)
    # Deletion of a glyph equal to a neighbour: the CTC repeat-collapse signature.
    repeat = sum(op == "del" and a != " " and (
        (k > 0 and ref[k - 1] == a) or (k + 1 < len(ref) and ref[k + 1] == a))
        for op, a, _, k in ops)
    ref_words, hyp_words = Counter(ref.split()), Counter(hyp.split())
    overlap = sum((ref_words & hyp_words).values())
    bag_f1 = 2 * overlap / max(1, sum(ref_words.values()) + sum(hyp_words.values()))
    return {
        "score": score, "cer": cer, "wer": wer, "ref_len": len(ref), "hyp_len": len(hyp),
        "ins": kinds["ins"], "del": kinds["del"], "sub": kinds["sub"],
        "space_ops": space, "repeat_del": repeat, "empty": not hyp,
        "short": len(hyp) < 0.5 * len(ref), "long": len(hyp) > 1.5 * len(ref),
        # Words mostly right but order wrong: line-order / band-merge signature.
        "order_suspect": bag_f1 >= 0.7 and wer >= 0.3,
        "confusions": [(a, b) for op, a, b, _ in ops if op == "sub"],
    }


def summarize(reports):
    if not reports:
        return {"images": 0}
    chars = sum(r["ref_len"] for r in reports)
    total = lambda key: sum(r[key] for r in reports)  # noqa: E731
    errors = total("ins") + total("del") + total("sub")
    return {
        "images": len(reports),
        "score": statistics.mean(r["score"] for r in reports),
        "cer": statistics.mean(r["cer"] for r in reports),
        "wer": statistics.mean(r["wer"] for r in reports),
        "ref_chars": chars,
        "ins_per_char": total("ins") / chars, "del_per_char": total("del") / chars,
        "sub_per_char": total("sub") / chars,
        "share_of_char_errors": {k: total(k) / max(1, errors) for k in ("ins", "del", "sub")},
        "space_op_share": total("space_ops") / max(1, errors),
        "repeat_del_share": total("repeat_del") / max(1, errors),
        "empty": total("empty"), "short_lt_half": total("short"), "long_gt_1_5x": total("long"),
        "order_suspect": total("order_suspect"),
        "perfect": sum(r["score"] == 0 for r in reports),
        "score_ge_0_5": sum(r["score"] >= 0.5 for r in reports),
        "top_confusions": Counter(c for r in reports for c in map(tuple, r["confusions"]))
        .most_common(12),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    refs, preds = read_rows(args.reference), read_rows(args.prediction, require_text=False)
    reports = {name: image_report(text, preds.get(name, "")) for name, text in refs.items()}
    result = {"all": summarize(list(reports.values()))}
    if args.profiles:
        profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
        for label, test in (("contrast_le_20", lambda c: c <= 20),
                            ("contrast_le_50", lambda c: c <= 50),
                            ("contrast_gt_50", lambda c: c > 50)):
            result[label] = summarize([r for n, r in reports.items() if test(profiles[n][1])])
        result["aspect_le_2_9"] = summarize([r for n, r in reports.items()
                                             if profiles[n][0] <= 2.9])
    worst = sorted(reports, key=lambda n: -reports[n]["score"])[:25]
    result["worst"] = [{"image": n, "score": round(reports[n]["score"], 3),
                        "ref": normalize(refs[n]), "hyp": normalize(preds.get(n, ""))}
                       for n in worst]
    text = json.dumps(result, ensure_ascii=False, indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    summary = {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                   for kk, vv in v.items() if kk != "top_confusions"}
               for k, v in result.items() if k != "worst"}
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
