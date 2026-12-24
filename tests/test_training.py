"""Synthetic-only CI. No external datasets or checkpoints."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import io
import json
import tarfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

from hi_ocr.training import CONFIGS, checked, edit_distance, train, evaluate, records


def example(kind, i):
    img = np.full((160, 40), 255, np.uint8)
    img[10 + i : 140, 15 + i : 20 + i] = 0
    raw = cv2.imencode(".png", img)[1].tobytes()
    return raw, dict(
        category=kind,
        text={"line": "イロ", "character": "イ"}.get(kind, ""),
        image_sha256=hashlib.sha256(raw).hexdigest(),
    )


class TestData(unittest.TestCase):
    def test_integrity(self):
        raw, meta = example("line", 0)
        for kind, buf in [("line", b"bad"), ("kao", raw)]:
            with self.assertRaises(ValueError):
                checked(dict(png=dict(bytes=buf), json=meta), kind)

    def test_distance(self):
        self.assertEqual(edit_distance("一二三", "一二四五"), 2)

    def test_leak(self):
        raw, meta = example("line", 0)
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "train.sha256").write_text(meta["image_sha256"])
            with (
                patch("hi_ocr.training.Reader"),
                patch(
                    "hi_ocr.training.records",
                    return_value=[
                        checked(dict(png=dict(bytes=raw), json=meta), "line")
                    ],
                ),
            ):
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    evaluate(
                        SimpleNamespace(
                            model=folder,
                            source=temp,
                            revision=None,
                            split="test",
                            limit=None,
                        )
                    )

    def test_existing_output(self):
        with TemporaryDirectory() as temp:
            with patch("hi_ocr.training.records") as read:
                with self.assertRaises(FileExistsError):
                    train(SimpleNamespace(out=Path(temp)))
                read.assert_not_called()

    @unittest.skipUnless(
        find_spec("datasets") and find_spec("torch"), "requires train extras"
    )
    def test_round_trip(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            card = ["---", "configs:"]
            for i, k in enumerate(CONFIGS):
                card.extend(
                    [
                        "- config_name: " + k,
                        "  data_files:",
                        "  - split: train",
                        "    path: " + k + ".tar",
                    ]
                )
                raw, meta = example(k, i)
                with tarfile.open(root / (k + ".tar"), "w") as tf:
                    for ext, payload in [
                        ("png", raw),
                        ("json", json.dumps(meta).encode()),
                    ]:
                        info = tarfile.TarInfo("sample." + ext)
                        info.size = len(payload)
                        tf.addfile(info, io.BytesIO(payload))
            (root / "README.md").write_text(
                "\n".join(card + ["---", "Synthetic sample"])
            )
            for k in CONFIGS:
                self.assertEqual(len(list(records(temp, None, k, "train", None))), 1)
            out = root / "model"
            result = train(
                SimpleNamespace(
                    source=temp,
                    revision=None,
                    out=out,
                    configs=CONFIGS[:2],
                    seed=1,
                    epochs=1,
                    limit=None,
                )
            )
            self.assertEqual(result["samples"], 2)
            self.assertEqual(
                json.loads((out / "vocab.json").read_text()), ["", "イ", "ロ"]
            )
            with patch(
                "hi_ocr.training.records",
                return_value=[(np.zeros((160, 40), np.uint8), "ロ", "novel")],
            ):
                self.assertEqual(
                    evaluate(
                        SimpleNamespace(
                            model=out,
                            source=temp,
                            revision=None,
                            split="test",
                            limit=None,
                        )
                    )["characters"],
                    1,
                )
