"""Portable single-page inference with explicit local inputs."""

import argparse
import hashlib
import json
import re
from pathlib import Path
import cv2
import numpy as np
from . import __version__
from .reader import Reader
from .router import route
from .policy import choose, features, lookup


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare(raw):
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), 128)
    if image is None:
        raise ValueError("image decode failed")
    if np.median(image[::16, ::16]) < 90:
        image = 255 - image
    scale = min(1, 3500 / max(image.shape))
    resized = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 96])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes(), scale


def honkoku(folder, image, boxes):
    import torch
    import transformers as tr
    from PIL import Image
    import io

    device = "cuda" if torch.cuda.is_available() else "cpu"
    options = dict(local_files_only=True, trust_remote_code=True)
    tok = tr.AutoTokenizer.from_pretrained(folder, local_files_only=True)
    proc = tr.AutoImageProcessor.from_pretrained(folder, **options)
    model = tr.AutoModel.from_pretrained(folder, **options).eval().to(device)
    results = []
    with torch.inference_mode(), Image.open(io.BytesIO(image)) as pil:
        for i in range(0, len(boxes), 16):
            batch = [pil.crop(box).convert("RGB") for box in boxes[i : i + 16]]
            ids = model.generate(
                proc(batch, return_tensors="pt").pixel_values.to(device)
            )
            results.extend(
                re.sub(
                    "<[^>]+>",
                    "",
                    tok.decode(seq, skip_special_tokens=False).replace("<UNK>", "□"),
                ).strip()
                for seq in ids.cpu()
            )
    return results


def page(
    raw, layout, reader, scale=1.0, *, sumi=None, htexts=None, context=None, params=None
):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
    if im is None or not 0 < scale <= 1:
        raise ValueError("invalid image or scale")
    rows = [row for block in layout for row in block]
    meta = dict(context or {})
    if htexts is not None and (
        len(htexts) != len(rows) or not all(isinstance(x, str) for x in htexts)
    ):
        raise ValueError("honkoku line mismatch")
    if params is not None and htexts is None:
        raise ValueError("routing requires honkoku")
    pred = route("".join(htexts), params) if params is not None else {}
    if pred and not meta.get("genre") and pred["genre"][2] != "expanded":
        meta.update(genre=pred["genre"][2], genre_source="text")
    lines = []
    for i, row in enumerate(rows):
        left, t, r, b = row[:4]
        if (
            not all(type(x) is int for x in (left, t, r, b))
            or not (0 <= left < r <= im.shape[1] and 0 <= t < b <= im.shape[0])
            or not isinstance(row[4], str)
        ):
            raise ValueError(f"invalid NDL line {i}")
        crop = im[t:b, left:r]
        f = features(crop)
        c = {"dev": reader(crop)}
        if sumi is not None:
            c["sumi"] = sumi(crop)
        if htexts is not None:
            c["honkoku"] = htexts[i]
        c["ndl"] = row[4]
        pick, why = choose(c, f, meta)
        lines.append(
            dict(
                id=i,
                box=[round(v / scale) for v in row[:4]],
                candidates=c,
                selected=pick,
                reason=why,
                text=c[pick],
                style=f,
            )
        )
    return dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        scale=scale,
        metadata=meta,
        estimates=pred,
        lines=lines,
        status="ok" if lines else "review_empty",
        primary_engine="dev",
        text="\n".join(x["candidates"]["dev"] for x in lines),
        integrated="\n".join(x["text"] for x in lines),
    )


def main():
    parser = argparse.ArgumentParser(prog="hi-ocr")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("original", type=Path)
    prep.add_argument("jpeg", type=Path)
    run = sub.add_parser("read")
    for key in ("jpeg", "layout", "model", "vocab", "output"):
        run.add_argument(key, type=Path)
    run.add_argument("--scale", type=float, default=1.0)
    run.add_argument("--sumi", type=Path)
    group = run.add_mutually_exclusive_group()
    group.add_argument("--honkoku-lines", type=Path)
    group.add_argument(
        "--trusted-honkoku-dir",
        type=Path,
        help="Executes custom Python code from this local model directory",
    )
    run.add_argument("--params", type=Path)
    run.add_argument("--catalog", type=Path)
    run.add_argument("--key")
    args = parser.parse_args()
    if args.mode == "prepare":
        data, scale = prepare(args.original.read_bytes())
        with args.jpeg.open("xb") as f:
            f.write(data)
        print(scale)
        return
    raw = args.jpeg.read_bytes()
    layout = read(args.layout)
    h = read(args.honkoku_lines) if args.honkoku_lines else None
    if args.trusted_honkoku_dir:
        folder = args.trusted_honkoku_dir.resolve(strict=True)
        if not folder.is_dir():
            parser.error("local directory required")
        h = honkoku(folder, raw, [row[:4] for block in layout for row in block])
    if args.catalog and not args.key:
        parser.error("--catalog requires --key")
    meta = lookup(read(args.catalog), args.key) if args.catalog else {}
    result = page(
        raw,
        layout,
        Reader(args.model, args.vocab),
        args.scale,
        sumi=Reader(args.sumi, args.vocab) if args.sumi else None,
        htexts=h,
        context=meta,
        params=read(args.params) if args.params else None,
    )
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
