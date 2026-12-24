import re
import math
from collections import Counter


def clean(s):
    return re.sub(r"[\s□、。・]", "", s)


def route(text, params):
    s = clean(text)
    counts = Counter(s)
    counts.update(s[i : i + 2] for i in range(len(s) - 1))
    terms = {
        k: (1 + math.log(n)) * params["idf"][k]
        for k, n in counts.items()
        if k in params["idf"]
    }
    z = math.sqrt(sum(v * v for v in terms.values())) or 1
    result = {}
    picks = []
    for axis in ["era", "genre"]:
        m = params[axis]
        raw = [
            b + sum(v * weights.get(k, 0) for k, v in terms.items()) / z
            for b, weights in zip(m["b"], m["w"])
        ]
        p = 1 / sum(math.exp(a - max(raw)) for a in raw)
        name = m["labels"][raw.index(max(raw))]
        choice = name if p >= 0.5 and len(s) >= 5 and len(terms) >= 3 else "expanded"
        result[axis] = [name, p, choice]
        if choice != "expanded":
            picks.append(((p - 1 / len(raw)) / (1 - 1 / len(raw)), name))
    result["auto"] = max(picks)[1] if picks else "expanded"
    return result
