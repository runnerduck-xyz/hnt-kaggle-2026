"""Replay a trusted local Plankton bundle in a new directory. No submission API."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import re
import stat
import subprocess
import sys
import time
from zipfile import ZipFile

import numpy as np
from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[2]
BASH = Path(r"C:\Program Files\Git\bin\bash.exe")
REQUIRED = {"train.sh", "predict.sh", "train.py", "predict.py", "common.py",
            "requirements.txt", "configs/final.json", "weights/model.safetensors"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(archive, work, expected):
    digest = sha256(archive)
    sidecar = archive.with_suffix(".sha256")
    if sidecar.exists():
        recorded = sidecar.read_text(encoding="utf-8-sig").split()[0].lower()
        require(digest == recorded, f"Digest mismatch in {sidecar}")
    if expected:
        require(digest == expected.lower(), "Unexpected ZIP SHA-256")
    dest = work / "extracted"
    with ZipFile(archive) as z:
        names = set()
        for entry in z.infolist():
            name = entry.filename.rstrip("/")
            win = PureWindowsPath(name)
            require(not win.anchor and win.as_posix() == name and
                    all(part not in (".", "..") and not part.endswith((" ", ".")) and
                        not re.search(r'[<>:"|?*]', part) and not PureWindowsPath(part).is_reserved()
                        for part in win.parts), f"Unsafe path {name}")
            require(not stat.S_ISLNK(entry.external_attr >> 16), f"Symlink {name}")
            require(name.casefold() not in names, f"Duplicate path {name}")
            names.add(name.casefold())
            if not entry.is_dir():
                valid = name in REQUIRED or (name.endswith(".py") and win.parts[0].lower() != "weights")
                require(valid, f"Unexpected bundle file {name}")
                require(entry.file_size > 0, f"Empty file {name}")
        require(REQUIRED <= set(z.namelist()), f"Missing {REQUIRED - set(z.namelist())}")
        z.extractall(dest)  # Reads every member through CRC validation.

    config = json.loads((dest / "configs/final.json").read_text(encoding="utf-8-sig"))
    count = 0
    with safe_open(dest / "weights/model.safetensors", framework="numpy") as weights:
        meta = weights.metadata()
        require(json.loads(meta["config"]) == config, "Config differs from weights")
        require(math.isfinite(float(meta["threshold"])), "Invalid threshold")
        for name in weights.keys():
            arr = weights.get_tensor(name)
            require(np.isfinite(arr).all(), f"Non-finite tensor {name}")
            count += arr.size
    require(0 < count <= 5_000_000 and count == int(meta["n_values"]), f"Invalid tensor count {count}")
    return dest, digest, count


def read_csv(path, header):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        require(next(rows, None) == header, f"Wrong header in {path}")
        result = {}
        for row in rows:
            require(len(row) == len(header) and re.fullmatch(r"[A-Za-z0-9_-]+", row[0]),
                    f"Bad row in {path} at line {rows.line_num}")
            require(row[0] not in result, f"Duplicate ID in {path}")
            if len(header) == 2:
                require(row[1] in {str(i) for i in range(15)}, f"Invalid label in {path}")
            result[row[0]] = row[-1]
    return result


def check_predictions(path, ids, baseline=None):
    labels = read_csv(path, ["id", "label"])
    require(list(labels) == list(ids), f"IDs or order differ in {path}")
    if baseline is not None:
        mismatches = sum(v != baseline[k] for k, v in labels.items())
        require(mismatches == 0, f"{mismatches}/{len(labels)} mismatches in {path}")
    return labels


def inputs(data, work):
    ids = list(read_csv(data / "test.csv", ["id"]))
    require(len(ids) == 3000, "Expected 3000 test IDs")
    require(list(read_csv(data / "sample_submission.csv", ["id", "label"])) == ids,
            "Sample IDs differ from test.csv")
    require(all((data / "test" / (i + ".png")).is_file() for i in ids), "Missing PNG")
    for name, order in [("full", ids), ("shuffled", random.Random(7).sample(ids, len(ids))),
                        ("half", random.Random(11).sample(ids, len(ids) // 2))]:
        folder = data
        if name == "half":
            folder = work / "half_data"
            images = folder / "test"
            images.mkdir(parents=True)
            for i in order:
                image = i + ".png"
                (images / image).hardlink_to(data / "test" / image)
            require({p.stem for p in images.iterdir()} == set(order), "Wrong half-set contents")
        listing = work / f"test_{name}.csv"
        with listing.open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id"])
            writer.writerows([i] for i in order)
        yield name, order, folder, listing


def run_prediction(dest, data, listing, output):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update(DATA_DIR=data.as_posix(), TEST_CSV=listing.as_posix(),
               WEIGHTS_DIR=(dest / "weights").as_posix(), OUT_CSV=output.as_posix(),
               PATH=str(Path(sys.executable).parent) + os.pathsep + env["PATH"],
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    log = output.with_suffix(".log")
    with log.open("xb") as stream:
        subprocess.run([str(BASH), "--noprofile", "--norc", "predict.sh"],
                       cwd=dest, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    warnings = [line for line in log.read_text(errors="replace").splitlines()
                if re.search(r"warning|traceback|error", line, re.I)]
    for line in warnings:
        print(line, flush=True)
    return warnings


def replay(archive, work, reference=None, expected=None):
    work.mkdir(parents=True, exist_ok=False)
    dest, digest, count = unpack(archive, work, expected)
    print(f"ZIP {digest}  tensors {count:,} values", flush=True)
    report = {"archive": str(archive), "sha256": digest, "n_values": count, "runs": {}}
    full = None
    for name, ids, data, listing in inputs(ROOT / "data", work):
        output = work / f"pred_{name}.csv"
        start = time.monotonic()
        print(f"Running {name}, {len(ids)} images. Log {output.with_suffix('.log')}", flush=True)
        warnings = run_prediction(dest, data, listing, output)
        labels = check_predictions(output, ids, full)
        if name == "full":
            full = labels
            if reference:
                check_predictions(reference, ids, full)
                report["matched_reference"] = str(reference)
        result = {"rows": len(ids), "seconds": round(time.monotonic() - start, 2),
                  "csv_sha256": sha256(output), "log_flags": warnings}
        if name != "full" or reference:
            result["mismatches"] = 0
        report["runs"][name] = result
        print(name, result, flush=True)
    require(sha256(archive) == digest, "ZIP changed during replay")
    (work / "bundle.sha256").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    (work / "replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Replay matched. Review raw logs under {work}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="A new directory on the data volume")
    parser.add_argument("--reference", type=Path, help="Require identical full predictions")
    parser.add_argument("--sha256", help="Expected SHA-256, in addition to any sidecar")
    args = parser.parse_args()
    replay(args.archive.resolve(strict=True), args.output.resolve(), args.reference, args.sha256)
