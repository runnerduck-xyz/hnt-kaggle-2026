"""Collect a fixed FLEURS test sample for evaluation only."""
import csv
import hashlib
import io
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
import soundfile as sf
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parent
SOURCE = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
CONFIGS = {"ar": "ar_eg", "en": "en_us", "es": "es_419", "fr": "fr_fr", "zu": "zu_za"}
PER_LANGUAGE = 12


def collect(language, config):
    base = f"{SOURCE}/{config}"
    metadata = requests.get(f"{base}/test.tsv", timeout=30)
    metadata.raise_for_status()
    # The TSV starts with sentence ID and recording filename.
    sentences = {row[1]: row[0] for row in csv.reader(metadata.text.splitlines(), delimiter="\t") if len(row) >= 2}
    seen = set()
    output = []
    with requests.get(f"{base}/audio/test.tar.gz", stream=True, timeout=30) as response:
        response.raise_for_status()
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                name = Path(member.name).name
                sentence = sentences.get(name)
                if not member.isfile() or sentence is None or sentence in seen:
                    continue
                clip, rate = sf.read(io.BytesIO(archive.extractfile(member).read()), dtype="float32")
                assert rate == 16000 and clip.ndim == 1 and np.isfinite(clip).all()
                if clip.size < 64000 or np.std(clip) < 1e-6:
                    continue
                seen.add(sentence)
                key = f"{language}_{len(seen):02d}"
                seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")
                noise = lfilter([1], [1, -.85], np.random.default_rng(seed).standard_normal(len(clip)))
                noise *= np.std(clip) / (10 ** .5 * np.std(noise))
                for condition, signal in (("original", clip), ("noise10", clip + noise)):
                    path = Path("audio") / language / f"{key}_{condition}.wav"
                    dest = ROOT / path
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(dest, signal / max(1, np.max(np.abs(signal)) / .99), rate, subtype="FLOAT")
                    output.append(dict(Id=f"{key}_{condition}", audio_path=path.as_posix(),
                                       language=language, condition=condition, config=config,
                                       source_recording=name, sentence_id=sentence,
                                       seconds=f"{clip.size / rate:.3f}",
                                       sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
                if len(seen) == PER_LANGUAGE:
                    break
    assert len(output) == PER_LANGUAGE * 2, (config, len(output))
    return output


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        rows = [row for result in pool.map(collect, CONFIGS, CONFIGS.values()) for row in result]
    for filename, fields in (("manifest.csv", list(rows[0])), ("input.csv", ["Id", "audio_path"])):
        with (ROOT / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    print(f"{len(rows)} inputs, {len(rows) // 2} source recordings")
