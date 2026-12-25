"""Inspect the OCR data and reproduce the score described on Kaggle."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import random
import statistics
import unicodedata


def normalize(value):
    return " ".join(unicodedata.normalize("NFC", value).split())


def read_rows(path, require_text=True):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"image", "text"} if require_text else {"image"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} requires columns {sorted(required)}")
        for row in reader:
            image = row["image"]
            if not image or "/" in image or "\\" in image or not image.endswith(".png"):
                raise ValueError(f"Invalid image ID in {path}: {image!r}")
            if image in rows:
                raise ValueError(f"Duplicate image ID in {path}: {image}")
            rows[image] = row.get("text") or ""
    if not rows:
        raise ValueError(f"No image IDs in {path}")
    return rows


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "text"])
        writer.writerows(rows.items())


def distance(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for index, token in enumerate(left, 1):
        current = [index]
        for column, other in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[column] + 1,
                               previous[column - 1] + (token != other)))
        previous = current
    return previous[-1]


def image_score(reference, prediction):
    reference, prediction = normalize(reference), normalize(prediction)
    if not reference:
        raise ValueError("Empty reference")
    words = reference.split()
    cer = distance(reference, prediction) / len(reference)
    wer = distance(words, prediction.split()) / len(words)
    return min(1.0, 0.6 * cer + 0.4 * wer), cer, wer


def evaluate(references, predictions):
    unknown = predictions.keys() - references.keys()
    if unknown:
        raise ValueError(f"Unknown prediction IDs, e.g. {next(iter(unknown))}")
    scores = [image_score(text, predictions.get(image, ""))
              for image, text in references.items()]
    return dict(zip(("score", "cer", "wer"), map(statistics.mean, zip(*scores))))


def score_slices(references, predictions, profiles):
    if missing := references.keys() - profiles.keys():
        raise ValueError(f"Missing image profiles for {len(missing)} references")
    strata = {
        "local_contrast_at_most_20": lambda ratio, contrast, edge: contrast <= 20,
        "local_contrast_at_most_50": lambda ratio, contrast, edge: contrast <= 50,
        "local_contrast_above_50": lambda ratio, contrast, edge: contrast > 50,
        "aspect_ratio_at_most_2_9": lambda ratio, contrast, edge: ratio <= 2.9,
    }
    results = {}
    for name, predicate in strata.items():
        selected = {image: text for image, text in references.items()
                    if predicate(*profiles[image])}
        results[name] = {"images": len(selected)}
        if selected:
            subset = {image: predictions[image] for image in selected if image in predictions}
            results[name].update(evaluate(selected, subset))
    return results


def train_csv(data):
    published = data / "train_meta.csv"
    return published if published.is_file() else data / "train.csv"


def dataset_split(rows, seed):
    # Keep identical normalized transcriptions in the same partition.
    labels = sorted({normalize(value) for value in rows.values()})
    random.Random(seed).shuffle(labels)
    if len(labels) < 2:
        raise ValueError("Validation requires at least two distinct transcriptions")
    heldout = set(labels[:max(1, round(len(labels) * 0.12))])
    train, valid = {}, {}
    for image, value in rows.items():
        target = normalize(value)
        if not target:
            raise ValueError(f"Empty training transcription: {image}")
        (valid if target in heldout else train)[image] = target
    return train, valid


def visual_features(path):
    import numpy as np
    from PIL import Image, ImageFilter

    with Image.open(path) as image:
        ratio = image.width / image.height
        gray = image.convert("L")
    gray.thumbnail((420, 420), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32)
    background = np.asarray(gray.filter(ImageFilter.GaussianBlur(5)), dtype=np.float32)
    contrast = np.quantile(np.abs(pixels - background), 0.95)
    horizontal = np.abs(np.diff(pixels, axis=1))
    vertical = np.abs(np.diff(pixels, axis=0))
    edge_strength = (horizontal.mean() if horizontal.size else 0)
    edge_strength += vertical.mean() if vertical.size else 0
    return ratio, float(contrast), float(edge_strength)


def visual_summary(locations, ids):
    import numpy as np

    sample = random.Random(761).sample(list(ids), min(500, len(ids)))
    features = [visual_features(locations[name]) for name in sample]
    quantiles = np.quantile(features, (0.1, 0.5, 0.9), axis=0).round(2).T.tolist()
    return {
        "sample": len(sample),
        **dict(zip(("aspect_ratio_q10_q50_q90", "local_contrast_q10_q50_q90",
                    "thumbnail_edge_strength_q10_q50_q90"), quantiles)),
    }


def audit(data, output, seed):
    from PIL import Image, ImageOps

    train = read_rows(train_csv(data))
    test = read_rows(data / "sample_submission.csv")
    test_meta = read_rows(data / "test_meta.csv", require_text=False)
    if test.keys() != test_meta.keys():
        raise ValueError("test_meta.csv and sample_submission.csv disagree on IDs")
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    visual = {}
    fit, validation = dataset_split(train, seed)
    for split, rows in (("train", train), ("test", test)):
        directory = data / split
        if not directory.exists():
            directory = data
        locations = {path.name: path for path in directory.rglob("*.png")
                     if path.name in rows}
        if locations.keys() != rows.keys():
            missing = rows.keys() - locations.keys()
            raise ValueError(f"{split}: {len(missing)} missing PNGs, e.g. {next(iter(missing))}")
        dimensions = Counter()
        modes = Counter()
        for path in locations.values():
            with Image.open(path) as image:
                dimensions[image.size] += 1
                modes[image.mode] += 1
        results[split] = {"rows": len(rows), "common_sizes": dimensions.most_common(10),
                          "modes": dict(modes)}
        visual[split] = visual_summary(locations, rows)
        if split == "train":
            with ThreadPoolExecutor(max_workers=4) as pool:
                features = pool.map(visual_features, (locations[name] for name in validation))
                profiles = dict(zip(validation, features))
            (output / "validation_profiles.json").write_text(json.dumps(profiles),
                                                             encoding="utf-8")
            write_rows(output / "validation_reference.csv", validation)
        sample = random.Random(42).sample(list(rows), min(24, len(rows)))
        contact_sheet = Image.new("RGB", (1050, ((len(sample) + 2) // 3) * 125), "white")
        from PIL import ImageDraw
        draw = ImageDraw.Draw(contact_sheet)
        for index, name in enumerate(sample):
            x, y = (index % 3) * 350, (index // 3) * 125
            with Image.open(locations[name]) as image:
                thumbnail = ImageOps.contain(image.convert("RGB"), (340, 100))
                contact_sheet.paste(thumbnail, (x, y))
            draw.text((x, y + 102), name, fill="black")
        contact_sheet.save(output / f"{split}_preview.jpg")
    labels = [normalize(value) for value in train.values()]
    texts = Counter(labels)
    results["labels"] = {
        "unique": len(texts),
        "rows_with_repeated_text": sum(count for count in texts.values() if count > 1),
        "alphabet": dict(Counter("".join(labels)).most_common()),
        "chars_min_median_max": [min(map(len, labels)), statistics.median(map(len, labels)),
                                 max(map(len, labels))],
        "spaces_per_image": dict(sorted(Counter(label.count(" ") for label in labels).items())),
        "labels_with_raw_linebreaks": sum("\n" in value or "\r" in value for value in train.values()),
        "fit_rows": len(fit),
        "validation_rows": len(validation),
        "split_seed": seed,
        "validation_only_characters": sorted(set("".join(validation.values()))
                                             - set("".join(fit.values()))),
    }
    report = json.dumps(results, ensure_ascii=False, indent=2)
    (output / "audit.json").write_text(report + "\n", encoding="utf-8")
    (output / "visual_shift.json").write_text(json.dumps(visual, indent=2) + "\n", encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit_args = commands.add_parser("audit")
    audit_args.add_argument("data", type=Path)
    audit_args.add_argument("--output", type=Path, default=Path("runs/audit"))
    audit_args.add_argument("--seed", type=int, default=42)
    score_args = commands.add_parser("score")
    score_args.add_argument("reference", type=Path)
    score_args.add_argument("prediction", type=Path)
    score_args.add_argument("--profiles", type=Path, help="Optional validation image features JSON")
    check_args = commands.add_parser("check")
    check_args.add_argument("sample_submission", type=Path)
    check_args.add_argument("prediction", type=Path)
    args = parser.parse_args()
    if args.command == "audit":
        audit(args.data, args.output, args.seed)
    elif args.command == "score":
        references, predictions = read_rows(args.reference), read_rows(args.prediction)
        result = evaluate(references, predictions)
        if args.profiles:
            profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
            result["slices"] = score_slices(references, predictions, profiles)
        print(json.dumps(result, indent=2))
    else:
        expected, predictions = read_rows(args.sample_submission), read_rows(args.prediction)
        if expected.keys() != predictions.keys():
            raise ValueError(f"{len(expected.keys() - predictions.keys())} missing and "
                             f"{len(predictions.keys() - expected.keys())} unknown IDs")
        with args.prediction.open(encoding="utf-8-sig", newline="") as handle:
            if next(csv.reader(handle)) != ["image", "text"]:
                raise ValueError("Prediction header must be image,text")
        empty = sum(not normalize(text) for text in predictions.values())
        print(f"{len(predictions)} unique IDs match. Empty predictions: {empty}.")


if __name__ == "__main__":
    main()
