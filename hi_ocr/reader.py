import re
import cv2
import json
import numpy as np
import onnxruntime as rt
import itertools


def prepare_line(x):
    x = np.rot90(x)
    w = min(4576, max(8, round(96 * x.shape[1] / x.shape[0])))
    x = cv2.resize(x, (w, 96), interpolation=cv2.INTER_AREA)
    a = np.pad(1 - x.astype("f") / 255, ((0, 0), (0, -w % 8)))
    return a


def cuda_index(device):
    if device == "cpu":
        return None
    if device in ("auto", "cuda"):
        return 0
    if re.fullmatch(r"cuda:[0-9]+", device):
        return int(device.split(":")[1])
    raise ValueError("expected auto, cpu, cuda or cuda:N")


class Reader:
    def __init__(self, path, vocab, device="cpu"):
        index = cuda_index(device)
        o = rt.SessionOptions()
        o.intra_op_num_threads = 1
        o.inter_op_num_threads = 1
        providers = ["CPUExecutionProvider"]
        if (
            index is not None
            and "CUDAExecutionProvider" in rt.get_available_providers()
        ):
            providers.insert(0, ("CUDAExecutionProvider", {"device_id": index}))
        self.net = rt.InferenceSession(str(path), o, providers=providers)
        self.cuda = "CUDAExecutionProvider" in self.net.get_providers()
        with open(vocab, encoding="utf8") as f:
            self.v = json.load(f)

    def __call__(self, x):
        if x is None or not x.size:
            raise ValueError("empty crop")
        a = prepare_line(x)
        return self.prepared(a)

    def prepared(self, a):
        ids, lengths = self.net.run(
            ["ids", "lengths"],
            dict(images=a[None, None], widths=np.array([a.shape[1]], "int64")),
        )
        return "".join(
            self.v[j]
            for j, _ in itertools.groupby(ids.ravel()[: int(lengths.item())])
            if j
        )
