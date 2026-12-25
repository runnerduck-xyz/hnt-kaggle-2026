"""Train and run a small CNN/GRU CTC recognizer on competition images."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
import os
from pathlib import Path
import random
from time import perf_counter

import numpy as np
from PIL import Image, ImageFilter
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from competition import dataset_split, evaluate, normalize, read_rows, train_csv, write_rows


HEIGHT = 32
MAX_WIDTH = 1536
STRIDE = 4


def image_paths(data, split, ids):
    root = data / split
    if not root.is_dir():
        root = data
    images = {}
    for path in root.rglob("*.png"):
        if path.name in ids:
            if path.name in images:
                raise ValueError(f"Duplicate PNG filename within {root}: {path.name}")
            images[path.name] = path
    if missing := ids.keys() - images.keys():
        raise FileNotFoundError(f"{len(missing)} missing PNGs in {root}, e.g. {next(iter(missing))}")
    return images


def deskew(ink):
    thumbnail = ink.copy()
    thumbnail.thumbnail((512, 240), Image.Resampling.BILINEAR)
    pixels = np.asarray(thumbnail, dtype=np.float32)
    y, x = np.nonzero(pixels >= max(25, np.quantile(pixels, 0.88)))
    if not len(y):
        return ink
    weight = pixels[y, x]
    x = x.astype(np.float32) - pixels.shape[1] / 2
    offset = pixels.shape[1]

    def alignment(angle):
        row = np.rint(y - x * np.tan(np.deg2rad(angle))).astype(int) + offset
        mass = np.bincount(row, weights=weight)
        return mass @ mass

    coarse = max(range(-14, 15, 2), key=alignment)
    angle = max(np.arange(coarse - 1.5, coarse + 2, 0.5), key=alignment)
    return ink.rotate(float(angle), Image.Resampling.BILINEAR, expand=True)


def preprocess(path):
    with Image.open(path) as source:
        gray = source.convert("L")
    if gray.width > 1800:
        gray.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
    background = gray.filter(ImageFilter.GaussianBlur(max(6, min(18, gray.height / 9))))
    residual = np.asarray(background, dtype=np.float32) - np.asarray(gray)
    tails = np.quantile(residual, (0.02, 0.98))
    if -tails[0] > tails[1]:
        residual = -residual
    contrast = max(8, np.quantile(residual, 0.98))
    ink = Image.fromarray((np.clip(residual / contrast, 0, 1) * 255).astype(np.uint8))
    ink = deskew(ink)
    pixels = np.asarray(ink)
    projection = (pixels > 60).sum(1)
    active = np.flatnonzero(projection >= max(3, projection.max() * 0.10))
    bands = np.split(active, np.flatnonzero(np.diff(active) > 5) + 1)
    lines = []
    for band in bands:
        if len(band) < 3:
            continue
        top, bottom = max(0, band[0] - 5), min(ink.height, band[-1] + 6)
        columns = np.flatnonzero((pixels[top:bottom] > 60).sum(0) >= 2)
        if len(columns) < 5:
            continue
        left, right = np.quantile(columns, (0.002, 0.998)).astype(int)
        crop = ink.crop((max(0, left - 5), top, min(ink.width, right + 6), bottom))
        width = min(MAX_WIDTH, max(24, round(crop.width * HEIGHT / crop.height)))
        lines.append(np.asarray(crop.resize((width, HEIGHT), Image.Resampling.BILINEAR)))
    if not lines:
        lines = [np.asarray(ink.resize((max(24, min(MAX_WIDTH, ink.width)), HEIGHT)))]
    gap = np.zeros((HEIGHT, 12), dtype=np.uint8)
    strip = np.concatenate([part for index, line in enumerate(lines)
                            for part in ((gap, line) if index else (line,))], axis=1)
    if strip.shape[1] > MAX_WIDTH:
        strip = np.asarray(Image.fromarray(strip).resize((MAX_WIDTH, HEIGHT),
                                                         Image.Resampling.BILINEAR))
    return strip


class Recognizer(nn.Module):
    def __init__(self, classes):
        super().__init__()
        blocks = []
        in_channels = 1
        for channels, pool in ((24, (2, 2)), (48, (2, 2)), (80, (2, 1)), (96, (2, 1))):
            blocks.extend([nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                           nn.BatchNorm2d(channels), nn.SiLU(), nn.MaxPool2d(pool)])
            in_channels = channels
        self.cnn = nn.Sequential(*blocks)
        self.rnn = nn.GRU(192, 128, num_layers=2, batch_first=True, bidirectional=True,
                          dropout=0.1)
        self.classifier = nn.Linear(256, classes)

    def forward(self, images, lengths):
        features = self.cnn(images).permute(0, 3, 1, 2).flatten(2)
        packed = nn.utils.rnn.pack_padded_sequence(features, lengths, batch_first=True,
                                                   enforce_sorted=False)
        encoded, _ = self.rnn(packed)
        sequence, _ = nn.utils.rnn.pad_packed_sequence(encoded, batch_first=True)
        return self.classifier(sequence)


def collate(strips, device):
    lengths = [(strip.shape[1] + STRIDE - 1) // STRIDE for strip in strips]
    raster = np.zeros((len(strips), 1, HEIGHT, STRIDE * max(lengths) + 16), dtype=np.uint8)
    for index, strip in enumerate(strips):
        raster[index, 0, :, :strip.shape[1]] = strip
    return torch.from_numpy(raster).to(device).float().div_(255), lengths


def decode(logits, lengths, alphabet):
    return [normalize("".join(alphabet[value - 1] for value, _ in groupby(tokens[:length])
                              if value))
            for tokens, length in zip(logits.argmax(dim=-1).tolist(), lengths)]


def batches(ids, strips, batch_size, generator):
    ids = list(ids)
    if generator is not None:
        generator.shuffle(ids)
    # Sort within windows so batches stay close in width without fixing epoch order.
    window = batch_size * 24
    for start in range(0, len(ids), window):
        pool = sorted(ids[start:start + window], key=lambda name: strips[name].shape[1])
        groups = [pool[i:i + batch_size] for i in range(0, len(pool), batch_size)]
        if generator is not None:
            generator.shuffle(groups)
        yield from groups


@torch.inference_mode()
def validation(model, rows, strips, alphabet, device, batch_size):
    model.eval()
    prediction = {}
    for ids in batches(rows, strips, batch_size, None):
        images, lengths = collate([strips[name] for name in ids], device)
        prediction.update(zip(ids, decode(model(images, lengths), lengths, alphabet)))
    return evaluate(rows, prediction), prediction


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    generator = random.Random(args.seed)
    all_rows = read_rows(train_csv(args.data))
    fitting, heldout = dataset_split(all_rows, args.seed)
    if args.all_data:
        fitting, heldout = {name: normalize(text) for name, text in all_rows.items()}, {}
    alphabet = "".join(sorted(set("".join(fitting.values()))))
    tokens = {char: index for index, char in enumerate(alphabet, 1)}
    encoded = {name: [tokens[char] for char in text] for name, text in fitting.items()}
    paths = image_paths(args.data, "train", all_rows)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        strips = dict(zip(paths, pool.map(preprocess, paths.values())))
    # CTC needs an extra frame between adjacent repeats.
    stretched = 0
    for name, target in encoded.items():
        steps = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if strips[name].shape[1] < steps * STRIDE:
            strips[name] = np.asarray(Image.fromarray(strips[name]).resize(
                (steps * STRIDE, HEIGHT), Image.Resampling.BILINEAR))
            stretched += 1
    args.output.mkdir(parents=True, exist_ok=True)
    model = Recognizer(len(alphabet) + 1).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_function = nn.CTCLoss()
    best = float("inf")
    print(f"Preprocessed {len(strips)} images. Stretched {stretched} short training strips. "
          f"Training on {args.device}.", flush=True)
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        losses = []
        for step, ids in enumerate(batches(fitting, strips, args.batch_size, generator), 1):
            images, lengths = collate([strips[name] for name in ids], args.device)
            targets = torch.tensor([item for name in ids for item in encoded[name]],
                                   device=args.device, dtype=torch.long)
            logits = model(images, lengths)
            loss = loss_function(logits.log_softmax(-1).transpose(0, 1), targets,
                                 lengths, [len(encoded[name]) for name in ids])
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite CTC loss in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(loss.detach())
            if step % 200 == 0:
                print(f"Epoch {epoch}: {step} batches in {perf_counter() - started:.1f}s",
                      flush=True)
        record = {"epoch": epoch, "loss": torch.stack(losses).mean().item()}
        metric = None
        if heldout:
            metric, predictions = validation(model, heldout, strips, alphabet,
                                             args.device, args.batch_size)
            record.update(metric)
        record["seconds"] = round(perf_counter() - started, 1)
        print(json.dumps(record), flush=True)
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        if metric is None or metric["score"] < best:
            weights = {name: tensor.cpu().contiguous()
                       for name, tensor in model.state_dict().items()}
            save_file(weights, args.output / "model.safetensors", metadata={"alphabet": alphabet})
            if metric is not None:
                best = metric["score"]
                write_rows(args.output / "validation.csv", predictions)


@torch.inference_mode()
def predict(args):
    rows = read_rows(args.test_csv, require_text=False)
    paths = image_paths(args.data, "test", rows)
    with safe_open(args.weights / "model.safetensors", framework="pt", device="cpu") as handle:
        alphabet = handle.metadata()["alphabet"]
        model = Recognizer(len(alphabet) + 1)
        model.load_state_dict({name: handle.get_tensor(name) for name in handle.keys()})
    model.to(args.device).eval()
    predictions = {}
    # One image per forward keeps numerical behavior independent of order and subset.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for name, strip in zip(paths, pool.map(preprocess, paths.values())):
            images, lengths = collate([strip], args.device)
            predictions[name] = decode(model(images, lengths), lengths, alphabet)[0]
    write_rows(args.output, {name: predictions[name] for name in rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    trainer = commands.add_parser("train")
    predictor = commands.add_parser("predict")
    for command in (trainer, predictor):
        command.add_argument("--data", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--workers", type=int, default=6)
    trainer.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    predictor.add_argument("--device", default="cpu")
    trainer.add_argument("--epochs", type=int, default=15)
    trainer.add_argument("--batch-size", type=int, default=12)
    trainer.add_argument("--seed", type=int, default=42)
    trainer.add_argument("--all-data", action="store_true")
    predictor.add_argument("--test-csv", required=True, type=Path)
    predictor.add_argument("--weights", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    (train if args.command == "train" else predict)(args)


if __name__ == "__main__":
    main()
