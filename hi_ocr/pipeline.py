"""One page of read-ahead and one outstanding write, with verified restart."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from . import __version__


def signature(args):
    state = sha256(f"{__version__}/{args.batch_size}".encode())
    for key in ("model", "vocab", "sumi", "catalog", "params", "trusted_honkoku_dir"):
        path = getattr(args, key)
        if path is None:
            continue
        state.update(key.encode())
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for f in files:
            if f.is_file() and "__pycache__" not in f.parts:
                state.update(str(f.relative_to(path)).encode())
                with f.open("rb") as stream:
                    state.update(file_digest(stream, "sha256").digest())
    return state.digest()


def records(args):
    seen = set()
    with args.manifest.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or set(row) - {
                "id",
                "jpeg",
                "layout",
                "scale",
                "honkoku_lines",
                "key",
            }:
                raise ValueError(f"unexpected fields at line {number}")
            name = row.get("id")
            if not isinstance(name, str) or not re.fullmatch(
                r"[A-Za-z0-9_-]{1,128}", name
            ):
                raise ValueError(f"invalid id at line {number}")
            if name.lower() in seen:
                raise ValueError(f"duplicate id: {name}")
            seen.add(name.lower())
            if args.trusted_honkoku_dir and "honkoku_lines" in row:
                raise ValueError("choose only one honkoku input")
            yield name, row


def load_job(args, job, base):
    name, row = job
    folder = args.manifest.parent
    raw = (folder / row["jpeg"]).read_bytes()
    layout = (folder / row["layout"]).read_bytes()
    h = (folder / row["honkoku_lines"]).read_bytes() if "honkoku_lines" in row else None
    scale = row.get("scale", 1.0)
    key = row.get("key")
    fingerprint = sha256(
        base
        + sha256(raw).digest()
        + sha256(layout).digest()
        + (sha256(h).digest() if h is not None else b"")
        + json.dumps([scale, key]).encode()
    ).hexdigest()
    dest = args.output / (name + ".json")
    receipt = args.output / ".checks" / name
    if dest.exists():
        if not args.resume:
            raise FileExistsError(dest)
        expected = fingerprint + " " + sha256(dest.read_bytes()).hexdigest()
        if not receipt.is_file() or receipt.read_text() != expected:
            raise ValueError(f"inputs or result changed: {name}")
        return None
    return (
        dest,
        receipt,
        fingerprint,
        (raw, json.loads(layout), scale, json.loads(h) if h is not None else None, key),
    )


def publish(dest, receipt, fingerprint, result):
    data = json.dumps(result, ensure_ascii=False, indent=2).encode()
    # Link completed files without replacing a result from another run.
    # Writing the receipt first also lets a retry recover after interruption.
    for target, content in [
        (receipt, (fingerprint + " " + sha256(data).hexdigest()).encode()),
        (dest, data),
    ]:
        with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
            path = Path(tmp.name)
            try:
                tmp.write(content)
                tmp.close()
                try:
                    os.link(path, target)
                except FileExistsError:
                    if target != receipt or target.read_bytes() != content:
                        raise
            finally:
                path.unlink(missing_ok=True)


def run_batch(args, recognize):
    base = signature(args)
    (args.output / ".checks").mkdir(exist_ok=True, parents=True)
    jobs = iter(records(args))
    done = skipped = 0
    with ThreadPoolExecutor(1) as loader, ThreadPoolExecutor(1) as writer:

        def load_next():
            job = next(jobs, None)
            return loader.submit(load_job, args, job, base) if job else None

        pending = load_next()
        saving = None
        while pending:
            page = pending.result()
            pending = load_next()
            if page is None:
                skipped += 1
                continue
            dest, receipt, fingerprint, inputs = page
            result = recognize(*inputs)
            if saving:
                saving.result()
            saving = writer.submit(publish, dest, receipt, fingerprint, result)
            done += 1
        if saving:
            saving.result()
    print(json.dumps(dict(written=done, skipped=skipped)))
