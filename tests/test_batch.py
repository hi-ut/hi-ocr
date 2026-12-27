"""Exercise the public CLI with synthetic pages and a tiny real ONNX graph."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2
import onnx
from onnx import helper as h, TensorProto as T
from hi_ocr.__main__ import main
from hi_ocr.reader import Reader, prepare_line
import onnxruntime as rt


class TestBatch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.out = self.d / "out"
        self.vocab = self.d / "vocab.json"
        self.vocab.write_text(json.dumps(["", "日", "月"]))
        self.model = self.d / "toy.onnx"
        # The CTC output depends on image width so out-of-order crops are visible.
        vi = h.make_tensor_value_info
        graph = h.make_graph(
            [
                h.make_node("Greater", ["widths", "threshold"], ["wide"]),
                h.make_node("Where", ["wide", "two", "one"], ["ids"]),
                h.make_node("Identity", ["one"], ["lengths"]),
            ],
            "width",
            [vi("images", T.FLOAT, [1, 1, 96, None]), vi("widths", T.INT64, [1])],
            [vi("ids", T.INT64, [1]), vi("lengths", T.INT64, [1])],
            initializer=[
                h.make_tensor(n, T.INT64, [1], [v])
                for n, v in [("one", 1), ("two", 2), ("threshold", 160)]
            ],
        )
        onnx.save(
            h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 17)]),
            str(self.model),
        )
        self.image = self.d / "p.jpg"
        cv2.imwrite(str(self.image), np.full((100, 80), 240, np.uint8))
        self.layout = self.d / "l.json"
        self.layout.write_text(
            json.dumps([[[40, 0, 75, 20, "a"], [0, 0, 30, 90, "b"]]])
        )
        self.jobs = self.d / "jobs.jsonl"
        self.items = [
            dict(id=k, jpeg="p.jpg", layout="l.json", scale=0.5) for k in ["one", "two"]
        ]
        self.manifest()

    def manifest(self):
        self.jobs.write_text("\n".join(map(json.dumps, self.items)))

    def cli(self, *argv):
        with patch("sys.argv", ["hi-ocr", *map(str, argv)]):
            main()

    def batch(self, *args):
        self.cli("batch", self.jobs, self.model, self.vocab, self.out, *args)

    def test_parity_and_reuse(self):
        single = self.d / "single.json"
        self.cli(
            "read",
            self.image,
            self.layout,
            self.model,
            self.vocab,
            single,
            "--scale",
            "0.5",
            "--sumi",
            self.model,
        )
        with (
            patch.object(rt, "InferenceSession", wraps=rt.InferenceSession) as sessions,
            patch("hi_ocr.__main__.prepare_line", wraps=prepare_line) as prepare,
        ):
            self.batch("--device", "cpu", "--sumi", self.model)
        self.assertEqual(sessions.call_count, 2)
        self.assertEqual(prepare.call_count, 4)
        self.assertEqual(json.loads(single.read_bytes())["text"], "日\n月")
        for item in self.items:
            self.assertEqual(
                single.read_bytes(), (self.out / (item["id"] + ".json")).read_bytes()
            )

    def test_resume(self):
        self.items[1]["layout"] = "absent.json"
        self.manifest()
        with self.assertRaises(FileNotFoundError):
            self.batch()
        self.assertTrue((self.out / "one.json").exists())
        self.items[1]["layout"] = "l.json"
        self.manifest()
        with patch.object(Reader, "__call__", autospec=True, return_value="月") as run:
            self.batch("--resume")
        self.assertEqual(run.call_count, 2)
        with self.assertRaises(FileExistsError):
            self.batch()
        self.layout.write_text("[]")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.batch("--resume")

    def test_tampered_output(self):
        self.batch()
        file = self.out / "two.json"
        file.write_text("bad")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.batch("--resume")
        self.assertEqual(file.read_text(), "bad")

    def test_invalid_id(self):
        self.items[0]["id"] = "../escape"
        self.manifest()
        with self.assertRaises(ValueError):
            self.batch()
        self.assertFalse((self.d / "escape.json").exists())

    def test_generator(self):
        with patch("hi_ocr.inference.Honkoku") as engine:
            engine.return_value.device = "cuda:0"
            engine.return_value.return_value = ["甲", "乙"]
            self.batch("--trusted-honkoku-dir", self.d / "model", "--device", "cuda:0")
            engine.assert_called_once()
            self.assertEqual(engine.return_value.call_count, 2)
        lines = json.loads((self.out / "one.json").read_bytes())["lines"]
        self.assertEqual([r["candidates"]["honkoku"] for r in lines], ["甲", "乙"])

    def test_single_cuda_provider(self):
        with (
            patch.object(
                rt, "get_available_providers", return_value=["CUDAExecutionProvider"]
            ),
            patch.object(rt, "InferenceSession") as new,
        ):
            new.return_value.get_providers.return_value = ["CUDAExecutionProvider"]
            r = Reader(self.model, self.vocab, "cuda:0")
            self.assertTrue(r.cuda)
            self.assertEqual(
                new.call_args.kwargs["providers"][0],
                ("CUDAExecutionProvider", {"device_id": 0}),
            )

    def test_unavailable_cuda(self):
        with patch.object(
            rt, "get_available_providers", return_value=["CPUExecutionProvider"]
        ):
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                self.batch("--device", "cuda:0")
            self.batch("--device", "auto")

    def test_model_change(self):
        self.batch()
        self.vocab.write_text(json.dumps(["", "甲", "乙"]))
        with self.assertRaisesRegex(ValueError, "changed"):
            self.batch("--resume")

    def test_ordered_single_gpu(self):
        with (
            patch.object(
                rt, "get_available_providers", return_value=["CUDAExecutionProvider"]
            ),
            patch.object(rt, "InferenceSession") as new,
            patch("hi_ocr.inference.Honkoku") as h,
        ):
            calls = []
            h.return_value.device = "cuda:0"

            def generate(*args):
                calls.append("generate")
                return ["a", "b"]

            h.return_value.side_effect = generate

            def run(*args):
                calls.append("onnx")
                return np.array([1]), np.array([1])

            new.return_value.get_providers.return_value = ["CUDAExecutionProvider"]
            new.return_value.run.side_effect = run
            self.batch("--trusted-honkoku-dir", self.d / "model", "--device", "cuda:0")
            self.assertEqual(calls, ["generate", "onnx", "onnx"] * 2)

    def test_partial_failure(self):
        with patch.object(
            Reader, "__call__", side_effect=["月", "日", RuntimeError("device lost")]
        ):
            with self.assertRaisesRegex(RuntimeError, "device lost"):
                self.batch("--workers", "1")
        self.assertTrue((self.out / "one.json").exists())
        self.assertFalse((self.out / "two.json").exists())
        self.batch("--device", "cpu", "--resume")
        self.assertTrue((self.out / "two.json").exists())
