import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
import onnx
from onnx import helper as h, TensorProto as T
from hi_ocr.__main__ import page, main, prepare
from hi_ocr.policy import lookup


class TestPage(unittest.TestCase):
    def setUp(self):
        image = np.full((120, 64), 255, np.uint8)
        image[12:100, 32:38] = 0
        self.raw = cv2.imencode(".jpg", image)[1].tobytes()
        self.boxes = [[[25, 4, 50, 110, "天地"]]]

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "orig.jpg").write_bytes(self.raw)
            with patch(
                "sys.argv",
                ["hi-ocr", "prepare", str(d / "orig.jpg"), str(d / "page.jpg")],
            ):
                main()
            (d / "layout.json").write_text(json.dumps(self.boxes))
            (d / "vocab.json").write_text(json.dumps(["", "日", "月"]))

            def info(name, dtype, shape):
                return h.make_tensor_value_info(name, dtype, shape)

            outputs = [info("ids", T.INT64, [1, 5]), info("lengths", T.INT64, [1])]
            nodes = [
                h.make_node(
                    "Constant",
                    [],
                    [key],
                    value=h.make_tensor(key, T.INT64, shape, values),
                )
                for key, shape, values in [
                    ("ids", [1, 5], [1, 1, 0, 1, 2]),
                    ("lengths", [1], [5]),
                ]
            ]
            graph = h.make_graph(
                nodes,
                "toy",
                [
                    info("images", T.FLOAT, [1, 1, 96, None]),
                    info("widths", T.INT64, [1]),
                ],
                outputs,
            )
            onnx.save(
                h.make_model(
                    graph, ir_version=9, opset_imports=[h.make_opsetid("", 17)]
                ),
                str(d / "toy.onnx"),
            )
            with patch(
                "sys.argv",
                [
                    "hi-ocr",
                    "read",
                    *[
                        str(d / f)
                        for f in [
                            "page.jpg",
                            "layout.json",
                            "toy.onnx",
                            "vocab.json",
                            "out.json",
                        ]
                    ],
                ],
            ):
                main()
                self.assertEqual(
                    json.loads((d / "out.json").read_text())["text"], "日日月"
                )
                with self.assertRaises(FileExistsError):
                    main()

    def test_priority(self):
        result = page(
            self.raw,
            self.boxes,
            lambda x: "本来",
            0.5,
            sumi=lambda x: "天地",
            htexts=["天地"],
        )
        self.assertEqual(result["text"], "本来")
        self.assertEqual(result["integrated"], "天地")
        self.assertEqual(result["lines"][0]["box"], [50, 8, 100, 220])

    def test_empty(self):
        self.assertEqual(page(self.raw, [], None)["status"], "review_empty")

    def test_invalid(self):
        with self.assertRaises(ValueError):
            page(self.raw, [[[0, 0, 90, 40, ""]]], None)
        with self.assertRaises(ValueError):
            page(self.raw, self.boxes, None, htexts=[])
        with self.assertRaises(ValueError):
            prepare(b"broken")

    def test_catalog(self):
        self.assertEqual(
            lookup({"a": [dict(level="group", id=1, forms=[], genre="古記録")]}, "a/1")[
                "genre"
            ],
            "古記録",
        )
