# HI-OCR

HI-OCR は、手書きの日本史史料（古文書・古記録など）の画像から、縦書きの文字列を読み取るコマンドラインツールである。1ページの画像を行ごとに認識し、結果を JSON に書き出す。複数の OCR の読みを並べて比べ、本文とは別に校訂候補を示すこともできる。東京大学史料編纂所が開発している。

このリポジトリの `hi-ocr` コマンドの版は 1.0.0rc2（公開準備版）で、仕様は変わることがある。

## 日本中世史料の翻刻支援 / HI-OCR B265 Beta

**[HI-OCR B265 β版を使う（Hugging Face）](https://huggingface.co/ybeach/hi-ocr-b265)**　日本中世の古文書・古記録を翻刻するには、縦書きの行を切り出し、B265 の読みを原画像と照合しながら校訂する方法を推奨する。B265 は独自の重みと語彙を使い、Sumi-OCR に依存しない。

B265 は配布先の `hiocr265.py` で CPU 上で動く。下記の `hi-ocr read` は ONNX 用であり、B265 の重みや語彙は読み込めない。B265 を使う場合は、[日英のモデルカード](https://huggingface.co/ybeach/hi-ocr-b265) に従って別の仮想環境にダウンロードし、配布先のディレクトリで次のように実行する。

For medieval Japanese manuscripts, use [HI-OCR B265 Beta](https://huggingface.co/ybeach/hi-ocr-b265) in a separate environment. Follow the model card to install it, then run the commands below in the downloaded directory. B265 runs on CPU with its own weights and vocabulary, independently of Sumi-OCR. Its files are incompatible with the ONNX-based `hi-ocr read` command in this repository.

| 入力 / Input | 実行例 / Command |
|---|---|
| 切り出した縦書きの行を右から左へ（推奨） / Cropped columns, right to left (recommended) | `python hiocr265.py line right.png left.png` |
| ページ全体（実験機能） / Full page (experimental) | `python hiocr265.py page --json page.jpg` |

[東寺百合文書での評価](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/REPORT265.md)では、文字誤り率（CER）は6点64行の手動指定で **16.79%**、同じ6点のページ全体で **27.10%**、全14点のページ全体で **32.91%** だった。自動検出では行が丸ごと抜けることがある。未知の史料での精度は異なり得る。

On six previously evaluated Tōji documents, character error rate was **16.79%** for 64 manually selected columns and **27.10%** for the same six full pages. Across all 14 full pages it was **32.91%**. Automatic detection can miss entire columns. Check the results against the originals, especially on unseen manuscripts.

## このリポジトリの CLI でできること・できないこと

| 内容 | 対応 |
|---|---|
| 切り出された縦書きの行を文字に起こす | できる。認識モデルは別途用意する |
| 複数の OCR の読みを比べ、校訂候補を選ぶ | できる |
| 自分のデータで小型の認識モデルを学習・評価する | できる。[DATASETS.md](DATASETS.md) を参照 |
| ページ画像から行の位置と読む順番を見つける | できない。NDL古典籍OCR など外部のツールを使う |

**認識モデルは同梱していない。** インストールしただけでは史料画像を読めない。使えるモデルは「[2. 認識モデルを用意する](#2-認識モデルを用意する)」に示す。開発者が内部で使っているモデル（Sumi-OCR に追加学習したもの）、学習用の画像、目録データも含まない。

## 公開学習データ

[HI-OCR 日本史史料の文字・花押・印章・行画像](https://huggingface.co/datasets/ybeach/hi-ocr-dataset) を Hugging Face で公開している。全561,745件のうち、本ツールの文字認識の学習に使うのは、くずし字535,865件と縦書きの部分行1,555件である。花押23,859件と印章466件は分類用で、文字認識の学習には使わない。

[公開版を読み込む手順](DATASETS.md#hugging-face-のデータセットを使う) では全量をダウンロードせずに動作を確認できる。画像を再利用するときは、[データカード](https://huggingface.co/datasets/ybeach/hi-ocr-dataset) の利用条件に従い、出典と加工内容を明記する。

データセットの引用は [doi:10.57967/hf/12774](https://doi.org/10.57967/hf/12774) (Hugging Face)を用い、使用した版と構成を併記する。

## 処理の流れ

    原画像
      │ hi-ocr prepare（縮小・白黒反転の補正）
      ▼
    page.jpg ──▶ NDL古典籍OCR など（外部）──▶ layout.json（行の位置・順番・読み）
      │                                          │
      └────────────────┬─────────────────────────┘
                       │ hi-ocr read ＋ 認識モデル（model.onnx, vocab.json）
                       ▼
                  result.json（本文・校訂候補・各行の座標）

## インストール

Python 3.11 以上が必要である（動作確認は 3.13）。GPU は要らない。ソースコードを入手し、`pyproject.toml` のあるディレクトリで次を実行する。コマンド例は macOS / Linux のシェルを前提とする。

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install ".[test]"
    hi-ocr --help

正しく入ったかどうかは、付属のテストで確かめられる。

    python -m unittest discover -s tests -v

テストはその場で作る合成画像と架空の文字表だけを使い、史料画像や外部のモデルをダウンロードしない。プログラムの動作を確かめるもので、認識精度は測らない。学習用ライブラリを入れていない場合、学習のテスト1件は skipped と表示されるが、問題ではない。

## 1ページを読み取る

### 1. 画像を整える

    scale=$(hi-ocr prepare original.tif page.jpg)

長辺が 3500 画素を超える画像を縮小し、マイクロフィルムのネガのような暗い画像は白黒を反転して、グレースケールの JPEG にする。標準出力に出る数値は縮小率で、手順4で使う。

- 複数ページの TIFF は先頭の1枚だけを処理する。
- 写真に記録された回転情報（EXIF）は反映しない。横倒しの写真は、先に正しい向きで保存し直しておく。

### 2. 認識モデルを用意する

`hi-ocr read` に必要なのは、同じ学習で作られた次の2ファイルである。

- `model.onnx`: 認識モデル（ONNX 形式）
- `vocab.json`: モデルの出力番号と文字との対応表

入手方法は二つある。

- **公開モデルを使う**: [Sumi-OCR のウェブ版モデル](https://huggingface.co/Kotomiya07/sumi-ocr-web)の `sumi.onnx` と `vocab.json` を、そのまま `model.onnx` と `vocab.json` として使える（[2026年12月時点の版](https://huggingface.co/Kotomiya07/sumi-ocr-web/tree/b3833871124d0f7894f91b44bcc4cfd9721352f6)で動作を確認）。重みと語彙の商用利用・再配布の可否は配布元が保証していないため、利用前に配布元の説明を確認する。
- **自分で学習する**: [DATASETS.md](DATASETS.md) の手順で作る。初回の比較実験では全行が空出力となった。[評価結果](DATASETS.md#初回学習と比較評価) を確認されたい。

別々のモデルの `model.onnx` と `vocab.json` を組み合わせてはならない。エラーにならず、誤った文字が出力されることがある。

### 3. 行の位置を求める

`page.jpg`（原画像ではなく、手順1の出力）を国立国会図書館の OCR で処理し、結果を `layout.json` として用意する。

**[NDL古典籍OCR ver.3](https://github.com/ndl-lab/ndlkotenocr_cli)（NVIDIA の GPU が必要）**: `-a` オプションを付けずに実行した結果の JSON を、そのまま `layout.json` として使える。

**[NDL古典籍OCR-Lite](https://github.com/ndl-lab/ndlkotenocr-lite)（GPU 不要）**: 出力の形式が異なるため、次の Python スクリプトで変換する。`page.json` は Lite が出力した JSON である。

```python
import json

with open("page.json", encoding="utf8") as f:
    result = json.load(f)

layout = []
for block in result["contents"]:
    rows = []
    for line in block:
        xs = [x for x, y in line["boundingBox"]]
        ys = [y for x, y in line["boundingBox"]]
        rows.append([min(xs), min(ys), max(xs), max(ys), line["text"]])
    layout.append(rows)

with open("layout.json", "w", encoding="utf8") as f:
    json.dump(layout, f, ensure_ascii=False)
```

ほかのツールの結果や手作業で作る場合は、「[layout.json の形式](#layoutjson-の形式)」に従う。

### 4. 読み取る

    hi-ocr read page.jpg layout.json model.onnx vocab.json result.json --scale "$scale"

`--scale` を省くと、画像を縮小していた場合に、結果の座標が原画像とずれる。出力先のファイルがすでにあるときは、上書きせずエラーで終わる。

## 結果の見方

`result.json` の主な項目は次のとおりである。

| 項目 | 内容 |
|---|---|
| `text` | `model.onnx` が読んだ本文。1行ごとに改行で区切る |
| `integrated` | 複数の OCR を比べて選んだ本文（校訂候補） |
| `status` | 通常は `ok`。行が一つもないときは `review_empty` となり、目で見て確かめる必要がある |
| `lines` | 行ごとの詳細（次の表） |

`lines` の各要素:

| 項目 | 内容 |
|---|---|
| `box` | 原画像での行の位置 `[左, 上, 右, 下]`（画素） |
| `candidates` | 各 OCR の読み。`dev` は `model.onnx`、`ndl` は `layout.json` に書かれた読み、`sumi` と `honkoku` は後述の追加 OCR |
| `selected` | `integrated` に採用した OCR の名前 |
| `reason` | 採用した理由 |
| `text` | 採用した読み |
| `style` | 文字の続き具合を画像から大まかに分類した値。書体を厳密に判定したものではない |

`integrated` では `model.onnx` の読みを優先し、ほかの OCR が二つ以上一致したときだけ置き換えを検討する。そのため、追加の OCR を指定しなければ `integrated` は `text` と同じになる。`reason` の「開発版」は `model.onnx` を指す。

`integrated` は機械的な規則で選んだ候補であり、`text` より正しいとは限らない。翻刻として使う場合は、原画像と照らし合わせて確かめる。

## 校訂候補に使う OCR を加える

次のオプションはいずれも任意で、`hi-ocr read` に付ける。

| オプション | 用途 |
|---|---|
| `--sumi FILE` | 比較用の認識モデル（ONNX）を加える。`vocab.json` は `model.onnx` と共用するため、同じ語彙のモデルに限る |
| `--honkoku-lines FILE` | [honkoku-ocr](https://huggingface.co/yuta1984/honkoku-ocr) などで読んだ結果を加える。`layout.json` と同じ行数・順番の文字列を並べた JSON 配列を渡す |
| `--trusted-honkoku-dir DIR` | ダウンロード済みの honkoku-ocr をその場で実行する。`--honkoku-lines` とは同時に使えない |
| `--catalog FILE --key KEY` | 目録の情報（史料の種別、書写年代など）を、読みを選ぶ手がかりにする |
| `--params FILE` | honkoku の読みから年代と種別を推定する。honkoku の指定が必要 |

`--trusted-honkoku-dir` を使うには、先に `python -m pip install ".[honkoku]"` を実行する。このオプションは**指定したディレクトリにある Python コードを実行する**。入手元と内容を確認したディレクトリだけを指定すること。

`--catalog` と `--params` に渡すデータは同梱していない。形式は次節に示す。

## ファイル形式

自分でモデルやデータを用意する人のための説明である。JSON はすべて UTF-8 で保存する。

### layout.json の形式

ブロック（行のまとまり）の配列で、各ブロックは行の配列、各行は `[左, 上, 右, 下, 読み]` である。1行だけの例:

    [[[10, 12, 50, 200, "天地"]]]

- 座標は `page.jpg` 上の画素を整数で書く。左上が原点で、右と下の値はその画素自体を含まない。
- 負の値や画像からはみ出す座標があると、エラーで終わる。
- 読みがない場合は空文字列 `""` にする。
- 6番目以降の要素は無視する。

### 認識モデルの形式

| 名前 | 向き | 型と形 | 内容 |
|---|---|---|---|
| `images` | 入力 | float32 `[1, 1, 96, 幅]` | 行画像を左に90度回転して高さ96にしたもの。白が0、黒が1。幅は8の倍数 |
| `widths` | 入力 | int64 `[1]` | 画像の幅 |
| `ids` | 出力 | 整数 | 横方向の各位置で最も確からしい文字の番号 |
| `lengths` | 出力 | 整数、要素は1個 | `ids` の有効な長さ |

`vocab.json` は、番号順に文字を並べた JSON 配列である。0番は「文字なし」を表す CTC の空白記号（blank）に使う。`ids` で同じ番号が続く部分を一つにまとめ、0番を除いたものが読みになる。

### 目録（--catalog）の形式

`--key` に渡すパスをキーとする JSON オブジェクトである。完全に一致するキーがなければ、上の階層を順に探す。

    {"文書A/巻1": [{"level": "巻", "id": 1, "forms": [], "genre": "古文書", "copy": "鎌倉時代", "style": "草書"}]}

`level`、`id`、`forms` は必須である。読みの選択に使うのは次の3項目で、いずれも省略できる。

- `genre`（種別）: `古文書`、`古記録`、`帳簿・一覧等`
- `copy`（書写年代）: `平安`、`鎌倉`、`室町`、`江戸` などを含む文字列
- `style`（書体）: `楷書`、`行書`、`草書`

### 推定用の係数（--params）の形式

    {"idf": {"候": 1.2}, "era": {"labels": [...], "b": [...], "w": [{"候": 0.3}, ...]}, "genre": {...}}

`idf` は1文字または連続する2文字ごとの重み、`era`（年代）と `genre`（種別）は線形分類器の係数である。`labels`、切片 `b`、文字ごとの重み `w` を同じ順番に並べる。推定した種別は、目録に種別がないときだけ読みの選択に使う。推定した年代は、結果の `estimates` に記録するだけである。

## Docker で使う

推論用の Dockerfile を付属している。学習機能と honkoku-ocr の実行に必要なライブラリは含まない。

    docker build -t hi-ocr .
    docker run --rm hi-ocr --help

## 現在の制約

- [初回の CNN-CTC 実験（B265 とは別のモデル）](https://huggingface.co/ybeach/hi-ocr-cnn-ctc) は失敗を検証するための公開である。実用の翻刻には使用できない。132ページの共通行枠での文字誤り率は初回の CNN-CTC モデル100%、本番の HI-OCR v1.0 E10 認識器16.22%だった。本番モデルの重みは含まない。
- 公開データセットには独立した評価用の分割がない。全文の認識精度を測るには、学習に使っていない史料画像と対応する翻刻を別途用意する。

## ライセンス

このリポジトリの自作コードは [Apache License 2.0](LICENSE) で提供する。画像、翻刻、第三者のモデルや語彙には、それぞれの利用条件が適用される。詳しくは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照。

[B265 の利用条件 / B265 licensing](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/RIGHTS.md)

| B265 の配布物 / B265 files | ライセンス / License |
|---|---|
| 重み・語彙・認識設定・モデル統計 / Weights, vocabulary, recognition settings and model statistics | CC BY-SA 4.0 |
| 独自コード / Original code | Apache-2.0 |
| 独自の文書・評価結果 / Original documentation and evaluation results | CC BY 4.0 |

## 用語

- **翻刻**: くずし字などで書かれた史料を、現在の活字に置き換えること。また、その本文。
- **校訂候補**: 複数の読みを比べて選んだ、本文を直すときの参考になる読み。
- **古文書・古記録**: 古文書は手紙や命令書のように相手に宛てて書かれたもの、古記録は日記などの記録を指す。
- **ONNX**: 機械学習モデルを、作成に使ったライブラリによらず実行するためのファイル形式。
- **CTC**: 画像のどこにどの文字があるかを教えずに、行画像と文字列の組だけで学習する方法。
