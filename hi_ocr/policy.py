import re
import collections
import cv2


def features(a):
    # Observed spacing of horizontal ink projections; no claim of exact script identification.
    q = cv2.resize(
        a, (64, min(4096, max(16, round(64 * len(a) / a.shape[1])))), interpolation=3
    )
    mask = cv2.threshold(q, 0, 1, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    gap = float((mask.sum(1) < 3).mean())
    density = float(mask.mean())
    mode = (
        "不明"
        if len(q) < 100 or density < 0.018 or density > 0.6
        else "連綿傾向"
        if gap < 0.09
        else "独立字傾向"
        if gap > 0.22
        else "混合"
    )
    return dict(gap=round(gap, 3), density=round(density, 3), visual=mode)


def lookup(index, path):
    from pathlib import PurePosixPath

    for key in [path, *map(str, PurePosixPath(path).parents)]:
        records = index.get(key, [])
        if not records:
            continue
        rec = dict(
            key=key,
            level=records[0]["level"],
            ids=[t["id"] for t in records],
            forms=sorted({v for t in records for v in t["forms"]}),
        )
        for field in ("genre", "style", "copy", "document_date", "title"):
            choices = {t.get(field) for t in records}
            rec[field] = choices.pop() if len(choices) == 1 else None
        return rec
    return {}


def choose(candidates, f, context):
    dev = candidates["dev"]

    def clean(s):
        return re.sub(r"\s", "", s)

    groups = collections.defaultdict(list)
    for k, t in candidates.items():
        if clean(t) and not re.search("[□�]", t):
            groups[clean(t)].append(k)
    if not groups:
        return "dev", "有効な一致候補なし"
    text, members = max(groups.items(), key=lambda x: len(x[1]))
    if "dev" in members or len(members) < 2 or len(text) < 2:
        return "dev", "開発版を保持"
    if len(members) >= 3:
        return members[0], "他3方式一致"
    if not clean(dev) or re.search("[□�]", dev):
        return members[0], "欠字を2方式一致で補完"
    if any("dev" in v and len(v) >= 2 for v in groups.values()):
        return "dev", "同数支持"
    if abs(len(text) - len(clean(dev))) > max(2, len(text) * 0.3):
        return "dev", "大幅な長さの差を保留"
    # Only apply metadata as a prior when two engines independently agree.
    copy = context.get("copy") or ""
    style = context.get("style") or f["visual"]
    genre = context.get("genre")
    if re.search("江戸|近世|明治|幕末", copy) and style in ("楷書", "独立字傾向"):
        pref = "ndl"
        why = "近世以降の書写・独立字"
    elif re.search("平安|鎌倉|南北朝|室町|中世", copy):
        pref = "sumi"
        why = "中世以前の書写"
    elif genre == "古記録" and style in ("連綿傾向", "草書", "行書"):
        pref = "sumi"
        why = "古記録・連綿"
    elif genre == "古文書" and style in ("連綿傾向", "草書", "行書"):
        pref = "honkoku"
        why = "古文書・連綿"
    elif genre == "帳簿・一覧等" or style in ("独立字傾向", "楷書"):
        pref = "ndl"
        why = "帳簿または独立字"
    else:
        return "dev", "属性の根拠不足"
    return (
        (pref, why + "・2方式一致")
        if pref in members
        else ("dev", "優先方式の裏付け不足")
    )
