"""Single-page and streaming batch inference."""

import argparse
import sys
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from . import __version__
from .reader import Reader, prepare_line
from .inference import Sessions, cuda_index
from .pipeline import run_batch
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


def page(
    raw,
    layout,
    reader,
    scale=1.0,
    *,
    sumi=None,
    htexts=None,
    context=None,
    params=None,
    sessions=None,
):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
    if im is None or not 0 < scale <= 1:
        raise ValueError("invalid image or scale")
    rows = [row for block in layout for row in block]
    meta = dict(context or {})
    for i, row in enumerate(rows):
        if not isinstance(row, (list, tuple)) or len(row) < 5:
            raise ValueError(f"invalid NDL line {i}")
        left, t, r, b = row[:4]
        if (
            not all(type(x) is int for x in (left, t, r, b))
            or not (0 <= left < r <= im.shape[1] and 0 <= t < b <= im.shape[0])
            or not isinstance(row[4], str)
        ):
            raise ValueError(f"invalid NDL line {i}")

    def validate(texts):
        if (
            not isinstance(texts, list)
            or len(texts) != len(rows)
            or not all(isinstance(x, str) for x in texts)
        ):
            raise ValueError("honkoku line mismatch")

    if htexts is not None:
        validate(htexts)
    elif params is not None and not (sessions and sessions.honkoku):
        raise ValueError("routing requires honkoku")

    def recognize(row):
        left, t, r, b = row[:4]
        crop = im[t:b, left:r]
        f = features(crop)
        if isinstance(reader, Reader) and isinstance(sumi, Reader):
            x = prepare_line(crop)
            return f, {"dev": reader.prepared(x), "sumi": sumi.prepared(x)}
        c = {"dev": reader(crop)}
        if sumi is not None:
            c["sumi"] = sumi(crop)
        return f, c

    future = None
    if sessions and sessions.honkoku and rows:
        boxes = [row[:4] for row in rows]
        if sessions.generator:
            future = sessions.generator.submit(sessions.honkoku, raw, boxes)
        else:
            htexts = sessions.honkoku(raw, boxes)
    pool = sessions.pool if sessions else None
    readings = list(pool.map(recognize, rows) if pool else map(recognize, rows))
    if future:
        htexts = future.result()
    if not rows and sessions and sessions.honkoku:
        htexts = []
    if sessions and sessions.honkoku:
        validate(htexts)
    pred = route("".join(htexts), params) if params is not None else {}
    if pred and not meta.get("genre") and pred["genre"][2] != "expanded":
        meta.update(genre=pred["genre"][2], genre_source="text")
    lines = []
    for i, (row, (f, c)) in enumerate(zip(rows, readings)):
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
    batch = sub.add_parser("batch", help="read a JSONL manifest with shared models")
    for key in ("manifest", "model", "vocab", "output"):
        batch.add_argument(key, type=Path)
    batch.add_argument("--resume", action="store_true")
    for cmd in (run, batch):
        cmd.add_argument("--sumi", type=Path)
        cmd.add_argument("--params", type=Path)
        cmd.add_argument("--catalog", type=Path)
        cmd.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        cmd.add_argument(
            "--batch-size", type=int, default=16, help="honkoku lines per generation"
        )
        cmd.add_argument(
            "--workers",
            type=int,
            default=4 if cmd is batch else 1,
            help="CPU line workers",
        )
        group = cmd.add_mutually_exclusive_group()
        group.add_argument(
            "--trusted-honkoku-dir",
            type=Path,
            help="Executes custom Python code from this local model directory",
        )
        if cmd is run:
            group.add_argument("--honkoku-lines", type=Path)
    run.add_argument("--key")
    args = parser.parse_args()
    if args.mode == "prepare":
        data, scale = prepare(args.original.read_bytes())
        with args.jpeg.open("xb") as f:
            f.write(data)
        print(scale)
        return
    try:
        cuda_index(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.workers < 1 or args.batch_size < 1:
        parser.error("workers and batch size must be positive")
    if args.mode == "read" and args.catalog and not args.key:
        parser.error("--catalog requires --key")
    with Sessions(args) as sessions:
        catalog = read(args.catalog) if args.catalog else None
        params = read(args.params) if args.params else None

        def recognize(raw, layout, scale, htexts, key):
            if catalog is not None and not key:
                raise ValueError("catalog requires key")
            return page(
                raw,
                layout,
                sessions.reader,
                scale,
                sumi=sessions.sumi,
                htexts=htexts,
                context=lookup(catalog, key) if catalog is not None else {},
                params=params,
                sessions=sessions,
            )

        if args.mode == "batch":
            print(
                json.dumps(
                    {
                        "onnx_providers": sessions.reader.net.get_providers(),
                        "honkoku_device": sessions.honkoku.device
                        if sessions.honkoku
                        else None,
                    }
                ),
                file=sys.stderr,
            )
            run_batch(args, recognize)
            return
        result = recognize(
            args.jpeg.read_bytes(),
            read(args.layout),
            args.scale,
            read(args.honkoku_lines) if args.honkoku_lines else None,
            args.key,
        )
    with args.output.open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
