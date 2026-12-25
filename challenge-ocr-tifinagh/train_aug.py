"""Degradation training: continue the CNN/GRU CTC recognizer on corrupted training images.

Each sample is drawn from the fitting partition only. With probability --clean it stays clean;
otherwise it is corrupted on the fly (photometric loss, blur, resolution loss, clutter, warp,
optional vertical stacking of 2-3 fitting images with their texts joined top to bottom).
The corrupted image goes through one of the inference views (rescue.preprocess configs), so the
model sees the same input pipeline used at inference. Targets are never altered except by the
documented stacking join. Seeds are derived from (seed, epoch, index) for reproducibility.

Usage:
  python train_aug.py --data data --output runs/aug_a --init runs/control_e3 --epochs 6 --seed 42
  python train_aug.py ... --clean 1.0      # matched control continuation (no corruption)
  python train_aug.py ... --all-data       # final refit on all 11,500 rows
"""

import argparse
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
from baseline import HEIGHT, STRIDE, Recognizer, collate, image_paths  # noqa: E402
from competition import dataset_split, normalize, read_rows, train_csv  # noqa: E402
import rescue  # noqa: E402

VIEWS = [{}, {"denoise": 1, "open": 1}, {"denoise": 1, "open": 1, "denoise_div": 3, "thr": 80}]
RECIPES = ["contrast_noise", "blur", "lowres", "combo", "combo_clutter", "geo"]


def hard_corrupt(images, rng, np_rng, faint=0.0):
    """Multi-line hard pipeline (mirrors tools/stress_hard.py, fresh randomness)."""
    import stress_hard as sh
    from stress import blur, contrast, gradient, lowres, noise, tint
    record = {}
    height = int(np.median([im.height for im in images]))
    images = [im.convert("RGB").resize((max(8, round(im.width * height / im.height)), height))
              for im in images]
    gap = int(rng.uniform(0.0, 0.35) * height)
    width = max(im.width for im in images)
    fill = tuple(int(v) for v in np.median(np.asarray(images[0]).reshape(-1, 3), 0))
    canvas = Image.new("RGB", (width, len(images) * height + (len(images) - 1) * gap), fill)
    centered = rng.random() < 0.5
    for k, im in enumerate(images):
        canvas.paste(im, ((width - im.width) // 2 if centered else 0, k * (height + gap)))
    image = sh.warp(canvas, rng, fill, record)
    image = sh.clutter(image, rng, record)
    if rng.random() < 0.5:
        image = blur(image, rng, 0.5, 2.0, record)
    if rng.random() < 0.5:
        image = lowres(image, rng, 1.5, 4.0, record)
    arr = np.asarray(image, np.float32)
    if rng.random() < 0.4:
        arr = sh.blocky_illumination(arr, rng, record)
    if rng.random() < faint:  # dev_faint / test-like contrast range
        arr = contrast(arr, rng, 0.04, 0.2, record)
    else:
        arr = contrast(arr, rng, 0.15, 0.7, record)
    if rng.random() < 0.5:
        arr = gradient(arr, rng, record)
    if rng.random() < 0.4:
        arr = tint(arr, rng, record)
    if rng.random() < 0.2:
        arr = 255 - arr
    arr = noise(arr, rng, np_rng, record)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


class Corrupted(Dataset):
    def __init__(self, names, paths, texts, tokens, args):
        self.names, self.paths, self.texts, self.tokens = names, paths, texts, tokens
        self.args, self.epoch = args, 0

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        from stress import corrupt
        seed = (self.args.seed * 1_000_003 + self.epoch * 7_919 + index) % (2 ** 31)
        rng, np_rng = random.Random(seed), np.random.default_rng(seed)
        name = self.names[index]
        with Image.open(self.paths[name]) as source:
            image = source.convert("RGB")
        text = self.texts[name]
        roll = rng.random()
        if roll < self.args.clean:
            pass
        elif roll < self.args.clean + self.args.stack:
            extra = [self.names[rng.randrange(len(self.names))] for _ in range(rng.choice([0, 1, 2]))]
            images = [image]
            for other in extra:
                with Image.open(self.paths[other]) as source:
                    images.append(source.convert("RGB"))
            text = " ".join([text] + [self.texts[o] for o in extra])
            image = hard_corrupt(images, rng, np_rng, self.args.faint)
        else:
            image, _ = corrupt(image, rng.choice(RECIPES), rng.randrange(2 ** 31))
        strip = rescue.preprocess(image, VIEWS[rng.randrange(len(VIEWS))])
        target = [self.tokens[c] for c in normalize(text)]
        steps = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if strip.shape[1] < steps * STRIDE:
            strip = np.asarray(Image.fromarray(strip).resize((steps * STRIDE, HEIGHT),
                                                             Image.Resampling.BILINEAR))
        return strip, target


def batch_collate(items):
    strips, targets = zip(*items)
    images, lengths = collate(list(strips), "cpu")
    return images, lengths, list(targets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--init", type=Path, help="Warm-start weights directory")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--clean", type=float, default=0.35)
    parser.add_argument("--stack", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--faint", type=float, default=0.0,
                        help="Share of stacked/hard items drawn with faint contrast 0.04-0.2")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--all-data", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rows = read_rows(train_csv(args.data))
    fitting, _ = dataset_split(rows, 42)
    if args.all_data:
        fitting = {name: normalize(text) for name, text in rows.items()}
    alphabet = "".join(sorted(set("".join(fitting.values()))))
    model = Recognizer(len(alphabet) + 1)
    if args.init:
        with safe_open(args.init / "model.safetensors", framework="pt", device="cpu") as handle:
            if handle.metadata()["alphabet"] != alphabet:
                raise ValueError("Alphabet differs from warm-start weights")
            model.load_state_dict({n: handle.get_tensor(n) for n in handle.keys()})
    model.to(args.device)
    tokens = {char: index for index, char in enumerate(alphabet, 1)}
    paths = image_paths(args.data, "train", fitting)
    names = sorted(fitting)
    dataset = Corrupted(names, paths, fitting, tokens, args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    steps_per_epoch = math.ceil(len(names) / args.batch_size)
    total = steps_per_epoch * args.epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * min(step, total) / total)))
    loss_function = nn.CTCLoss(zero_infinity=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=1))
    print(f"{len(names)} fitting rows, {steps_per_epoch} steps/epoch, device {args.device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        dataset.epoch = epoch
        generator = torch.Generator().manual_seed(args.seed * 100 + epoch)
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, generator=generator,
                            num_workers=args.workers, collate_fn=batch_collate,
                            persistent_workers=False, prefetch_factor=4)
        model.train()
        started, losses = perf_counter(), []
        for step, (images, lengths, targets) in enumerate(loader, 1):
            images = images.to(args.device)
            flat = torch.tensor([t for target in targets for t in target], dtype=torch.long,
                                device=args.device)
            logits = model(images, lengths)
            loss = loss_function(logits.log_softmax(-1).transpose(0, 1), flat, lengths,
                                 [len(t) for t in targets])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            schedule.step()
            losses.append(loss.item())
            if step % 200 == 0:
                print(f"epoch {epoch} step {step}/{steps_per_epoch} loss {np.mean(losses[-200:]):.4f} "
                      f"{perf_counter() - started:.0f}s", flush=True)
        record = {"epoch": epoch, "loss": float(np.mean(losses)),
                  "seconds": round(perf_counter() - started, 1)}
        print(json.dumps(record), flush=True)
        with (args.output / "history.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        folder = args.output / f"epoch{epoch}"
        folder.mkdir(exist_ok=True)
        weights = {n: t.detach().cpu().contiguous() for n, t in model.state_dict().items()}
        save_file(weights, folder / "model.safetensors", metadata={"alphabet": alphabet})
    save_file(weights, args.output / "model.safetensors", metadata={"alphabet": alphabet})


if __name__ == "__main__":
    main()
