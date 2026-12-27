"""Long-lived inference sessions for one device and an ordered page stream."""

import io
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack

from .reader import Reader, cuda_index


class Honkoku:
    def __init__(self, folder, device, batch_size):
        import torch
        import transformers as tr

        folder = folder.resolve(strict=True)
        if not folder.is_dir():
            raise ValueError("local directory required")
        index = cuda_index(device)
        if device == "auto" and not torch.cuda.is_available():
            index = None
        if index is not None and index >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {index} unavailable in PyTorch")
        self.device = "cpu" if index is None else f"cuda:{index}"
        self.batch_size = batch_size
        options = dict(local_files_only=True, trust_remote_code=True)
        self.tok = tr.AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.proc = tr.AutoImageProcessor.from_pretrained(folder, **options)
        self.model = (
            tr.AutoModel.from_pretrained(folder, **options).eval().to(self.device)
        )

    def __call__(self, image, boxes):
        import torch
        from PIL import Image

        results = []
        with torch.inference_mode(), Image.open(io.BytesIO(image)) as pil:
            for i in range(0, len(boxes), self.batch_size):
                batch = [
                    pil.crop(box).convert("RGB")
                    for box in boxes[i : i + self.batch_size]
                ]
                pixels = self.proc(batch, return_tensors="pt").pixel_values
                ids = self.model.generate(pixels.to(self.device))
                results.extend(
                    re.sub(
                        "<[^>]+>",
                        "",
                        self.tok.decode(seq, skip_special_tokens=False).replace(
                            "<UNK>", "□"
                        ),
                    ).strip()
                    for seq in ids.cpu()
                )
        return results


class Sessions:
    def __init__(self, args):
        self.honkoku = None
        if args.trusted_honkoku_dir:
            self.honkoku = Honkoku(
                args.trusted_honkoku_dir, args.device, args.batch_size
            )
        self.reader = Reader(args.model, args.vocab, args.device)
        self.sumi = Reader(args.sumi, args.vocab, args.device) if args.sumi else None
        if args.device.startswith("cuda") and not self.reader.cuda and not self.honkoku:
            raise RuntimeError("CUDA requested but no CUDA engine available")
        self.workers = args.workers
        self.stack = ExitStack()
        self.pool = self.generator = None

    def __enter__(self):
        # Never run two CUDA calls concurrently. CPU-only line readers can
        # overlap the optional GPU recognizer without duplicating its weights.
        if not self.reader.cuda and not (self.sumi and self.sumi.cuda):
            if self.workers > 1:
                self.pool = self.stack.enter_context(ThreadPoolExecutor(self.workers))
            if self.honkoku and self.honkoku.device != "cpu":
                self.generator = self.stack.enter_context(ThreadPoolExecutor(1))
        return self

    def __exit__(self, *exc):
        self.stack.close()
