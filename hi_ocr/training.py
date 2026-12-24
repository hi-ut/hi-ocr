"""Train a small, randomly initialized CTC baseline from HI-OCR WebDataset."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import re
import cv2
import numpy as np
from .reader import Reader, prepare_line

CONFIGS = ("character", "line", "kao", "seal")


def checked(row, kind):
    raw = row["png"]["bytes"]
    meta = row["json"]
    if meta["category"] != kind or sha256(raw).hexdigest() != meta["image_sha256"]:
        raise ValueError("category or PNG checksum mismatch")
    text = meta["text"]
    if not isinstance(text, str) or (
        kind in ("line", "character") and not text.strip()
    ):
        raise ValueError("invalid label")
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
    if image is None:
        raise ValueError("invalid image")
    return image, text, meta["image_sha256"]


def records(source, revision, kind, split, limit):
    from datasets import Image, load_dataset

    if Path(source).is_dir():
        if revision:
            raise ValueError("set revision only for Hub datasets")
    elif not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Hub datasets require --revision with a full commit SHA")
    ds = load_dataset(source, name=kind, split=split, revision=revision, streaming=True)
    for row in islice(ds.cast_column("png", Image(decode=False)), limit):
        yield checked(row, kind)


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def train(args):
    if args.out.exists():
        raise FileExistsError(f"output already exists: {args.out}")
    import torch
    from torch import nn

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    def stream():
        for kind in args.configs:
            yield from records(args.source, args.revision, kind, "train", args.limit)

    chars = set()
    keys = set()
    for _, text, key in stream():
        if key in keys:
            raise ValueError("duplicate training image")
        keys.add(key)
        chars.update(text)
    if not keys:
        raise ValueError("empty training set")
    vocab = [""] + sorted(chars)
    ids = {ch: i for i, ch in enumerate(vocab)}

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            layers = []
            channels = 1
            for size in (16, 32, 64):
                layers.extend(
                    [
                        nn.Conv2d(channels, size, 3, padding=1),
                        nn.ReLU(),
                        nn.MaxPool2d(2),
                    ]
                )
                channels = size
            self.visual = nn.Sequential(*layers)
            self.sequence = nn.Sequential(
                nn.Conv1d(64 * 12, 96, 3, padding=1),
                nn.ReLU(),
                nn.Conv1d(96, len(vocab), 1),
            )

        def logits(self, images):
            return self.sequence(self.visual(images).flatten(1, 2)).transpose(1, 2)

        def forward(self, images, widths):
            return self.logits(images).argmax(2), widths // 8

    model = Net()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    loss_fn = nn.CTCLoss()
    losses = []
    for _ in range(args.epochs):
        total = 0
        seen = set()
        for image, text, key in stream():
            if key not in keys or key in seen:
                raise ValueError("training input changed")
            seen.add(key)
            data = prepare_line(image)
            logits = model.logits(torch.from_numpy(data)[None, None])
            target = torch.tensor([ids[c] for c in text])
            loss = loss_fn(
                logits.log_softmax(2).transpose(0, 1),
                target,
                [logits.shape[1]],
                [len(text)],
            )
            if not torch.isfinite(loss):
                raise ValueError("invalid CTC alignment or loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += loss.item()
        if seen != keys:
            raise ValueError("incomplete epoch")
        losses.append(total / len(keys))
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "model.onnx"
    model.eval()
    torch.onnx.export(
        model,
        (torch.zeros(1, 1, 96, 128), torch.tensor([128])),
        str(path),
        input_names=["images", "widths"],
        output_names=["ids", "lengths"],
        dynamic_axes={"images": {3: "width"}, "ids": {1: "time"}},
        opset_version=17,
        dynamo=False,
    )
    (args.out / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False), encoding="utf8"
    )
    reader = Reader(path, args.out / "vocab.json")
    for width in (64, 160):
        x = torch.rand(1, 1, 96, width)
        w = torch.tensor([width])
        outputs = reader.net.run(None, dict(images=x.numpy(), widths=w.numpy()))
        for expected, actual in zip(model(x, w), outputs, strict=True):
            np.testing.assert_array_equal(expected.detach().numpy(), actual)
    (args.out / "train.sha256").write_text("".join(key + "\n" for key in sorted(keys)))
    summary = dict(
        dataset=args.source if args.revision else "local",
        limit_per_config=args.limit,
        configs=args.configs,
        revision=args.revision,
        seed=args.seed,
        epochs=args.epochs,
        samples=len(keys),
        vocabulary=len(chars),
        mean_loss=losses,
        onnx_sha256=sha256(path.read_bytes()).hexdigest(),
    )
    (args.out / "run.json").write_text(json.dumps(summary, indent=2))
    return summary


def evaluate(args):
    reader = Reader(args.model / "model.onnx", args.model / "vocab.json")
    used = set((args.model / "train.sha256").read_text().splitlines())
    count = errors = length = 0
    for image, text, key in records(
        args.source, args.revision, "line", args.split, args.limit
    ):
        if key in used:
            raise ValueError("evaluation overlaps training or contains duplicates")
        used.add(key)
        count += 1
        length += len(text)
        errors += edit_distance(text, reader(image))
    if not length:
        raise ValueError("empty evaluation split")
    return dict(lines=count, characters=length, errors=errors, cer=errors / length)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("source")
        p.add_argument("--revision")
        p.add_argument("--limit", type=int, help="maximum records per configuration")
        if name == "train":
            p.add_argument("--out", type=Path, required=True)
            p.add_argument("--epochs", type=int, default=1)
            p.add_argument("--seed", type=int, default=17)
            p.add_argument(
                "--configs", choices=CONFIGS[:2], nargs="+", default=list(CONFIGS[:2])
            )
        elif name == "evaluate":
            p.add_argument("--model", type=Path, required=True)
            p.add_argument("--split", choices=("test", "validation"), required=True)
    args = parser.parse_args()
    if (args.limit is not None and args.limit < 1) or getattr(args, "epochs", 1) < 1:
        parser.error("positive counts required")
    if args.action == "check":
        result = Counter(
            {
                k: sum(
                    1
                    for _ in records(args.source, args.revision, k, "train", args.limit)
                )
                for k in CONFIGS
            }
        )
        if not all(result.values()):
            raise ValueError("empty configuration")
    else:
        result = train(args) if args.action == "train" else evaluate(args)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
