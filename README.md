# HI-OCR

[日本語](#日本語) | [English](#english)

## 日本語

HI-OCR は、手書きの日本史史料（古文書・古記録など）の画像から、縦書きの文字列を読み取るコマンドラインツールである。1ページの画像を行ごとに認識し、結果を JSON に書き出す。複数の OCR の読みを並べて比べ、本文とは別に校訂候補を示すこともできる。東京大学史料編纂所が開発している。

**リリース候補 v1.0.0-rc.2**（Python パッケージ表記 `1.0.0rc2`）。正式版までに仕様が変わることがある。[変更履歴](CHANGELOG.md) · [ソフトウェアの引用情報](CITATION.cff)

### 公開版と所内運用版の違い

公開版は、外部で得た行区画と利用者が用意した ONNX モデルを使う。複数ページの一括認識、読みの比較、照合付きの再開に対応する。所内運用版 v1.1 に固有の追加学習済みモデル、古文書・古記録の全文データベースによる文脈補正、NDL の常駐処理、複数 GPU の運用制御は含まない。所内版や下記の B265 の評価値は、この CLI 単体の精度を示すものではない。

### 日本中世史料の翻刻支援（HI-OCR B265 β版）

**[HI-OCR B265 β版を使う（Hugging Face）](https://huggingface.co/ybeach/hi-ocr-b265)**　日本中世の古文書・古記録を翻刻するには、縦書きの行を切り出し、B265 の読みを原画像と照合しながら校訂する方法を推奨する。B265 は独自の重みと語彙を使い、Sumi-OCR に依存しない。

B265 は配布先の `hiocr265.py` で CPU 上で動く。下記の `hi-ocr read` は ONNX 用であり、B265 の重みや語彙は読み込めない。B265 を使う場合は、[日英のモデルカード](https://huggingface.co/ybeach/hi-ocr-b265) に従って別の仮想環境にダウンロードし、配布先のディレクトリで次のように実行する。

| 入力 | 実行例 |
|---|---|
| 切り出した縦書きの行を右から左へ（推奨） | `python hiocr265.py line right.png left.png` |
| ページ全体（実験機能） | `python hiocr265.py page --json page.jpg` |

[東寺百合文書での評価](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/REPORT265.md)では、文字誤り率（CER）は6点64行の手動指定で **16.79%**、同じ6点のページ全体で **27.10%**、全14点のページ全体で **32.91%** だった。自動検出では行が丸ごと抜けることがある。未知の史料での精度は異なり得る。

### このリポジトリの CLI でできること・できないこと

| 内容 | 対応 |
|---|---|
| 切り出された縦書きの行を文字に起こす | できる。認識モデルは別途用意する |
| 複数の OCR の読みを比べ、校訂候補を選ぶ | できる |
| 複数ページの認識でモデルを再利用する | `hi-ocr batch` を使う。CPU のみ、または CUDA 対応 GPU 1 基で実行できる |
| 自分のデータで小型の認識モデルを学習・評価する | できる。[DATASETS.md](DATASETS.md) を参照 |
| ページ画像から行の位置と読む順番を見つける | できない。NDL古典籍OCR など外部のツールを使う |

**認識モデルは同梱していない。** インストールしただけでは史料画像を読めない。使えるモデルは「[2. 認識モデルを用意する](#2-認識モデルを用意する)」に示す。開発者が内部で使っているモデル（Sumi-OCR に追加学習したもの）、学習用の画像、目録データも含まない。

### 公開学習データ

[HI-OCR 日本史史料の文字・花押・印章・行画像](https://huggingface.co/datasets/ybeach/hi-ocr-dataset) を Hugging Face で公開している。全561,745件のうち、本ツールの文字認識の学習に使うのは、くずし字535,865件と縦書きの部分行1,555件である。花押23,859件と印章466件は分類用で、文字認識の学習には使わない。

[公開版を読み込む手順](DATASETS.md#hugging-face-のデータセットを使う) では全量をダウンロードせずに動作を確認できる。画像を再利用するときは、[データカード](https://huggingface.co/datasets/ybeach/hi-ocr-dataset) の利用条件に従い、出典と加工内容を明記する。

データセットの引用は [doi:10.57967/hf/12774](https://doi.org/10.57967/hf/12774) (Hugging Face)を用い、使用した版と構成を併記する。

### 処理の流れ

    原画像
      │ hi-ocr prepare（縮小・白黒反転の補正）
      ▼
    page.jpg ──▶ NDL古典籍OCR など（外部）──▶ layout.json（行の位置・順番・読み）
      │                                          │
      └────────────────┬─────────────────────────┘
                       │ hi-ocr read ＋ 認識モデル（model.onnx, vocab.json）
                       ▼
                  result.json（本文・校訂候補・各行の座標）

### インストール

Python 3.11 以上が必要である（動作確認は 3.13）。GPU は要らない。ソースコードを入手し、`pyproject.toml` のあるディレクトリで次を実行する。コマンド例は macOS / Linux のシェルを前提とする。

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install ".[test]"
    hi-ocr --help

正しく入ったかどうかは、付属のテストで確かめられる。

    python -m unittest discover -s tests -v

テストはその場で作る合成画像と架空の文字表だけを使い、史料画像や外部のモデルをダウンロードしない。プログラムの動作を確かめるもので、認識精度は測らない。学習用ライブラリを入れていない場合、学習のテスト1件は skipped と表示されるが、問題ではない。

### 1ページを読み取る

#### 1. 画像を整える

    scale=$(hi-ocr prepare original.tif page.jpg)

長辺が 3500 画素を超える画像を縮小し、マイクロフィルムのネガのような暗い画像は白黒を反転して、グレースケールの JPEG にする。標準出力に出る数値は縮小率で、手順4で使う。

- 複数ページの TIFF は先頭の1枚だけを処理する。
- 写真に記録された回転情報（EXIF）は反映しない。横倒しの写真は、先に正しい向きで保存し直しておく。

#### 2. 認識モデルを用意する

`hi-ocr read` に必要なのは、同じ学習で作られた次の2ファイルである。

- `model.onnx`: 認識モデル（ONNX 形式）
- `vocab.json`: モデルの出力番号と文字との対応表

入手方法は二つある。

- **公開モデルを使う**: [Sumi-OCR のウェブ版モデル](https://huggingface.co/Kotomiya07/sumi-ocr-web)の `sumi.onnx` と `vocab.json` を、そのまま `model.onnx` と `vocab.json` として使える（[2026年12月時点の版](https://huggingface.co/Kotomiya07/sumi-ocr-web/tree/b3833871124d0f7894f91b44bcc4cfd9721352f6)で動作を確認）。重みと語彙の商用利用・再配布の可否は配布元が保証していないため、利用前に配布元の説明を確認する。
- **自分で学習する**: 小型モデルの学習手順と評価結果は [DATASETS.md](DATASETS.md) を参照。

別々のモデルの `model.onnx` と `vocab.json` を組み合わせてはならない。エラーにならず、誤った文字が出力されることがある。

#### 3. 行の位置を求める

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

#### 4. 読み取る

    hi-ocr read page.jpg layout.json model.onnx vocab.json result.json --scale "$scale"

`--scale` を省くと、画像を縮小していた場合に、結果の座標が原画像とずれる。出力先のファイルがすでにあるときは、上書きせずエラーで終わる。

### 複数ページをまとめて読み取る

`hi-ocr batch` は認識モデルを一度だけ読み込み、次のページの読み込みと前のページの保存を認識処理と並行して行う。比較用の ONNX モデルを指定すると、行画像の前処理を共通化する。外部のレイアウト認識は先に済ませておく。

1. 各ページに対して上記の手順 1〜3 を実行する。
2. UTF-8 の `pages.jsonl` に、1 行につき 1 ページを記す。下記の `scale` は例であり、各ページで `prepare` が出力した値を使う。

```jsonl
{"id":"p001","jpeg":"pages/001.jpg","layout":"pages/001.json","scale":0.5}
{"id":"p002","jpeg":"pages/002.jpg","layout":"pages/002.json","scale":1.0}
```

3. 以下を実行すると、単ページの `read` と同じ形式で `results/p001.json`、`results/p002.json` が得られる。

```sh
hi-ocr batch pages.jsonl model.onnx vocab.json results --device auto
```

画像や行区画の相対パスは `pages.jsonl` のあるディレクトリを基準とする。`id` は英数字と `_`、`-` のみで 1〜128 文字とし、大文字と小文字を区別せず一意にする。`scale` の既定値は 1.0。校訂用に各行に `honkoku_lines`（JSON ファイルのパス）や `key`（目録用のキー）も指定できる。`--catalog` 使用時は各ページに `key` が必要である。`honkoku_lines` と `--trusted-honkoku-dir` は併用できない。

#### GPU 1 基での実行と再開

- `--device auto`（既定）は各エンジンが利用できる CUDA デバイス 0 を選び、CUDA が使えなければ CPU を使う。`--device cpu` で CPU に限定できる。`--device cuda:0` は少なくとも一つのエンジンが GPU を利用できる場合に使う。複数の GPU がある場合も、指定した 1 基だけを使う。
- 標準のインストールと付属の Dockerfile では ONNX を CPU で実行する。CUDA 対応の PyTorch と下記の信頼済み honkoku モデルを組み合わせると、GPU での honkoku 推論と CPU での行認識が並行して進む。ONNX 自体を GPU で実行するには、別途 CUDA 対応の ONNX Runtime が必要である。GPU を共用する推論は順に実行する。
- `--workers 4` は一括処理時の CPU 行認識の既定値である（単ページでは 1）。`--batch-size 16` は honkoku が一度に処理する行数である。GPU メモリが不足する場合はこの値を下げ、新しい出力先で試す。
- 完了済みの JSON は上書きしない。中断後は同じコマンドに `--resume` を加える。画像、行区画、モデル、語彙、校訂用データ、行バッチサイズ、保存済み JSON の照合に成功したページだけをスキップする。出力先はハードリンクに対応するファイルシステムを使い、照合用の `.checks/` も保管する。GPU 障害後は `--device cpu --resume` でも再開できる。実行環境によって認識結果が変わる可能性があるため、同じ条件で比較したい場合は出力先を分ける。

CUDA と cuDNN が利用できる Linux 環境で ONNX モデルを GPU 1 基で試すには、CPU 版のパッケージが入っていない別の仮想環境を使う。互換性のある `onnxruntime-gpu` を選び、リポジトリ直下から次のように実行する。

```sh
python -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install "numpy>=1.26" "opencv-python-headless>=4.9" "onnxruntime-gpu>=1.18"
python -m hi_ocr batch pages.jsonl model.onnx vocab.json results-gpu --device cuda:0
```

### 結果の見方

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

### 校訂候補に使う OCR を加える

次のオプションは `hi-ocr read` で利用できる。`batch` では `--honkoku-lines` と `--key` を各ページの項目として指定する。

| オプション | 用途 |
|---|---|
| `--sumi FILE` | 比較用の認識モデル（ONNX）を加える。`vocab.json` は `model.onnx` と共用するため、同じ語彙のモデルに限る |
| `--honkoku-lines FILE` | [honkoku-ocr](https://huggingface.co/yuta1984/honkoku-ocr) などで読んだ結果を加える。`layout.json` と同じ行数・順番の文字列を並べた JSON 配列を渡す |
| `--trusted-honkoku-dir DIR` | ダウンロード済みの honkoku-ocr をその場で実行する。`--honkoku-lines` とは同時に使えない |
| `--catalog FILE --key KEY` | 目録の情報（史料の種別、書写年代など）を、読みを選ぶ手がかりにする |
| `--params FILE` | honkoku の読みから年代と種別を推定する。honkoku の指定が必要 |

`--trusted-honkoku-dir` を使うには、先に `python -m pip install ".[honkoku]"` を実行する。このオプションは**指定したディレクトリにある Python コードを実行する**。入手元と内容を確認したディレクトリだけを指定すること。

`--catalog` と `--params` に渡すデータは同梱していない。形式は次節に示す。

### ファイル形式

自分でモデルやデータを用意する人のための説明である。JSON はすべて UTF-8 で保存する。

#### layout.json の形式

ブロック（行のまとまり）の配列で、各ブロックは行の配列、各行は `[左, 上, 右, 下, 読み]` である。1行だけの例:

    [[[10, 12, 50, 200, "天地"]]]

- 座標は `page.jpg` 上の画素を整数で書く。左上が原点で、右と下の値はその画素自体を含まない。
- 負の値や画像からはみ出す座標があると、エラーで終わる。
- 読みがない場合は空文字列 `""` にする。
- 6番目以降の要素は無視する。

#### 認識モデルの形式

| 名前 | 向き | 型と形 | 内容 |
|---|---|---|---|
| `images` | 入力 | float32 `[1, 1, 96, 幅]` | 行画像を左に90度回転して高さ96にしたもの。白が0、黒が1。幅は8の倍数 |
| `widths` | 入力 | int64 `[1]` | 画像の幅 |
| `ids` | 出力 | 整数 | 横方向の各位置で最も確からしい文字の番号 |
| `lengths` | 出力 | 整数、要素は1個 | `ids` の有効な長さ |

`vocab.json` は、番号順に文字を並べた JSON 配列である。0番は「文字なし」を表す CTC の空白記号（blank）に使う。`ids` で同じ番号が続く部分を一つにまとめ、0番を除いたものが読みになる。

#### 目録（--catalog）の形式

`--key` に渡すパスをキーとする JSON オブジェクトである。完全に一致するキーがなければ、上の階層を順に探す。

    {"文書A/巻1": [{"level": "巻", "id": 1, "forms": [], "genre": "古文書", "copy": "鎌倉時代", "style": "草書"}]}

`level`、`id`、`forms` は必須である。読みの選択に使うのは次の3項目で、いずれも省略できる。

- `genre`（種別）: `古文書`、`古記録`、`帳簿・一覧等`
- `copy`（書写年代）: `平安`、`鎌倉`、`室町`、`江戸` などを含む文字列
- `style`（書体）: `楷書`、`行書`、`草書`

#### 推定用の係数（--params）の形式

    {"idf": {"候": 1.2}, "era": {"labels": [...], "b": [...], "w": [{"候": 0.3}, ...]}, "genre": {...}}

`idf` は1文字または連続する2文字ごとの重み、`era`（年代）と `genre`（種別）は線形分類器の係数である。`labels`、切片 `b`、文字ごとの重み `w` を同じ順番に並べる。推定した種別は、目録に種別がないときだけ読みの選択に使う。推定した年代は、結果の `estimates` に記録するだけである。

### Docker で使う

推論用の Dockerfile を付属している。学習機能と honkoku-ocr の実行に必要なライブラリは含まない。

    docker build -t hi-ocr .
    docker run --rm hi-ocr --help
    docker run --rm hi-ocr batch --help

### 公開データセットでの評価

公開データセットには独立した評価用の分割がない。全文の認識精度を測るには、学習に使っていない史料画像と対応する翻刻を別途用意する。

### ライセンス

このリポジトリの自作コードは [Apache License 2.0](LICENSE) で提供する。画像、翻刻、第三者のモデルや語彙には、それぞれの利用条件が適用される。詳しくは [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) を参照。

[B265 の利用条件](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/RIGHTS.md)

| B265 の配布物 | ライセンス |
|---|---|
| 重み・語彙・認識設定・モデル統計 | CC BY-SA 4.0 |
| 独自コード | Apache-2.0 |
| 独自の文書・評価結果 | CC BY 4.0 |

### 用語

- **翻刻**: くずし字などで書かれた史料を、現在の活字に置き換えること。また、その本文。
- **校訂候補**: 複数の読みを比べて選んだ、本文を直すときの参考になる読み。
- **古文書・古記録**: 古文書は手紙や命令書のように相手に宛てて書かれたもの、古記録は日記などの記録を指す。
- **ONNX**: 機械学習モデルを、作成に使ったライブラリによらず実行するためのファイル形式。
- **CTC**: 画像のどこにどの文字があるかを教えずに、行画像と文字列の組だけで学習する方法。

[日本語の冒頭へ](#日本語) · [English](#english)

---

## English

[日本語](#日本語) · [Installation](#installation) · [Reading a page](#reading-a-page) · [File formats](#file-formats) · [Licensing](#licensing)

HI-OCR is a command-line tool developed by the Historiographical Institute, the University of Tokyo. It reads vertical handwriting in images of Japanese historical sources, including documents and diaries. It processes each column on a page and saves the results as JSON. It can also compare readings from several OCR engines and suggest corrections alongside the primary transcription.

**Release candidate v1.0.0-rc.2** (Python version `1.0.0rc2`). The interface may change before the final release. [Changelog](CHANGELOG.md) · [Cite the software](CITATION.cff)

### Scope of the public release

The public CLI takes externally detected columns and a user-supplied ONNX model. It supports batch recognition, comparison of alternative readings and verified restart. The institute’s v1.1 deployment also uses a fine-tuned model, contextual correction from full-text databases, a persistent NDL service and multi-GPU scheduling. Those components are excluded here. Performance figures for that deployment and for B265 do not measure the standalone CLI.

### Transcribing medieval Japanese manuscripts with HI-OCR B265 Beta

**[Get HI-OCR B265 Beta on Hugging Face](https://huggingface.co/ybeach/hi-ocr-b265).** For medieval documents and records, we recommend cropping each vertical column separately and checking the draft transcription against the original image. B265 uses its own weights and vocabulary and has no dependency on Sumi-OCR.

B265 runs on a CPU using the included `hiocr265.py` script. The ONNX-based `hi-ocr read` command described below cannot load B265 weights or vocabulary. Follow the [bilingual model card](https://huggingface.co/ybeach/hi-ocr-b265) to install B265 in a separate virtual environment. Run these examples from the downloaded directory.

| Input | Command |
|---|---|
| Cropped columns, right to left (recommended) | `python hiocr265.py line right.png left.png` |
| Full page (experimental) | `python hiocr265.py page --json page.jpg` |

In the [Tōji Hyakugō Monjo evaluation](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/REPORT265.md), the character error rate (CER) was **16.79%** for 64 manually selected columns from six documents, **27.10%** for the same six full pages and **32.91%** across all 14 full pages. Automatic detection can miss entire columns. Performance on unseen manuscripts may differ.

### What the CLI in this repository can do

| Task | Support |
|---|---|
| Transcribe cropped vertical columns | Yes, with a separately supplied recognition model |
| Compare OCR readings and suggest corrections | Yes |
| Reuse models across pages | Run `hi-ocr batch` on a CPU or a single CUDA GPU |
| Train and evaluate a small recognition model on your own data | Yes. See [DATASETS.md](DATASETS.md) (in Japanese) |
| Detect columns and determine their reading order on a page | Use an external tool such as NDL Koten OCR |

**This repository includes no recognition model.** To read manuscript images after installation, follow [Step 2](#2-prepare-a-recognition-model). The distribution also excludes the developers’ internal model fine-tuned from Sumi-OCR, training images and catalog data.

### Public training data

The [HI-OCR dataset on Hugging Face](https://huggingface.co/datasets/ybeach/hi-ocr-dataset) contains 561,745 samples. The CLI uses 535,865 kuzushiji character images and 1,555 vertical column fragments for text recognition training. The remaining 23,859 stylized signatures (kaō) and 466 seals are for classification only.

The [dataset loading instructions](DATASETS.md#hugging-face-のデータセットを使う) explain how to try the dataset without downloading it in full. When reusing images, follow the [dataset card](https://huggingface.co/datasets/ybeach/hi-ocr-dataset), credit the sources and describe your modifications.

Cite the dataset using [doi:10.57967/hf/12774](https://doi.org/10.57967/hf/12774) (Hugging Face) and specify the revision and configuration you used.

### Workflow

    Original image
      │ hi-ocr prepare (resize and correct inverted tones)
      ▼
    page.jpg ──▶ External OCR (e.g. NDL Koten OCR) ──▶ layout.json
      │                                                 │ positions, order, readings
      └────────────────────┬────────────────────────────┘
                           │ hi-ocr read + model.onnx + vocab.json
                           ▼
                      result.json (transcription, suggestions, coordinates)

### Installation

The CLI requires Python 3.11 or later and has been tested with Python 3.13. It runs without a GPU. Download the source code and run the following commands in the directory containing `pyproject.toml`. The examples assume a macOS or Linux shell.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install ".[test]"
    hi-ocr --help

Run the bundled tests to check the installation.

    python -m unittest discover -s tests -v

The tests generate synthetic images and mock vocabularies locally. They do not download historical images or external models. They check program behavior without measuring recognition accuracy. If the training dependencies are missing, one training test will be marked `skipped`. This is expected.

### Reading a page

#### 1. Prepare the image

    scale=$(hi-ocr prepare original.tif page.jpg)

This command scales down images whose longer side exceeds 3,500 pixels, inverts dark images such as microfilm negatives and saves a grayscale JPEG. The number printed to standard output is the scale factor used in Step 4.

- For a multipage TIFF, only the first page is processed.
- The command ignores EXIF orientation. Rotate sideways photographs and save them upright before processing.

#### 2. Prepare a recognition model

`hi-ocr read` requires two files from the same training run.

- `model.onnx` contains the recognition model in ONNX format.
- `vocab.json` maps the model’s output IDs to characters.

There are two ways to obtain these files.

- **Use a public model.** Download `sumi.onnx` and `vocab.json` from the [Sumi-OCR web model](https://huggingface.co/Kotomiya07/sumi-ocr-web). Rename `sumi.onnx` to `model.onnx` and keep `vocab.json` unchanged. We tested [this December 2026 revision](https://huggingface.co/Kotomiya07/sumi-ocr-web/tree/b3833871124d0f7894f91b44bcc4cfd9721352f6). The distributor does not guarantee permission for commercial use or redistribution of the weights and vocabulary. Review the distributor’s terms before use.
- **Train your own model.** See [DATASETS.md](DATASETS.md) for training instructions and evaluation results for a small model.

Never mix `model.onnx` and `vocab.json` from different models. A mismatch can silently produce incorrect characters.

#### 3. Locate the columns

Run the National Diet Library’s OCR on `page.jpg` from Step 1. Use this processed image throughout the layout step. Save the layout as `layout.json`.

**[NDL Koten OCR v3](https://github.com/ndl-lab/ndlkotenocr_cli)** requires an NVIDIA GPU. Run it without `-a` and use its JSON output directly as `layout.json`.

**[NDL Koten OCR Lite](https://github.com/ndl-lab/ndlkotenocr-lite)** runs without a GPU. Its JSON format differs. Convert the Lite output, `page.json`, with this Python script.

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

For layouts made by hand or with another tool, follow the [layout.json format](#layoutjson-format).

#### 4. Run recognition

    hi-ocr read page.jpg layout.json model.onnx vocab.json result.json --scale "$scale"

If Step 1 resized the image, omitting `--scale` will misalign the output coordinates with the original image. If the output file already exists, the command stops with an error to prevent overwriting it.

### Reading multiple pages

`hi-ocr batch` loads each recognition model once. While it recognizes a page, it can read the next page and save the previous result. Both ONNX readers share column preprocessing. Run the external layout tool first.

1. Complete steps 1–3 above for each page.
2. Create a UTF-8 file named `pages.jsonl` with one record per page. Replace the example scales with the values printed by `prepare`.

```jsonl
{"id":"p001","jpeg":"pages/001.jpg","layout":"pages/001.json","scale":0.5}
{"id":"p002","jpeg":"pages/002.jpg","layout":"pages/002.json","scale":1.0}
```

3. Run the following command. It writes `results/p001.json` and `results/p002.json` in the same format as `read`.

```sh
hi-ocr batch pages.jsonl model.onnx vocab.json results --device auto
```

Paths in each record are relative to the manifest directory. Use unique case-insensitive IDs of 1–128 ASCII letters, digits, underscores or hyphens. The default scale is 1.0. Optional fields include `honkoku_lines` (path to a JSON file) and `key` (required with `--catalog`). Use either `honkoku_lines` or `--trusted-honkoku-dir` for a batch.

#### Using one GPU and resuming a run

- `--device auto` (default) selects CUDA device 0 for each supported engine and CPU otherwise. Use `--device cpu` for CPU only. Explicit `--device cuda:0` requires at least one GPU engine. Use `cuda:N` to select a single visible GPU by index.
- The standard install and supplied Dockerfile run ONNX on the CPU. With CUDA-enabled PyTorch and a trusted local honkoku model, GPU generation can overlap CPU recognition. ONNX execution on the GPU requires a separate CUDA-enabled ONNX Runtime installation. Readers sharing a GPU run sequentially.
- `--workers` sets CPU column concurrency (4 for batch, 1 for read). `--batch-size` sets the number of honkoku columns per generation (16 by default). If GPU memory is limited, try a smaller value in a new output directory.
- Existing results are never overwritten. After interruption, add `--resume` to verify page inputs, models, vocabulary, comparison data, generation batch size and output before skipping completed pages. Use a filesystem supporting hard links and keep the hidden `.checks/` directory with the results. After a GPU failure, you can restart with `--device cpu --resume`. Device changes may affect predictions. Use separate output directories for controlled comparisons.

To run ONNX on a single GPU on Linux, use a separate environment with compatible CUDA, cuDNN and `onnxruntime-gpu` versions. Keep the CPU-only `onnxruntime` package out of this environment. From the repository root, run the following commands.

```sh
python -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install "numpy>=1.26" "opencv-python-headless>=4.9" "onnxruntime-gpu>=1.18"
python -m hi_ocr batch pages.jsonl model.onnx vocab.json results-gpu --device cuda:0
```

### Understanding the results

The main fields in `result.json` are listed below.

| Field | Meaning |
|---|---|
| `text` | Primary transcription from `model.onnx`, with a newline between columns |
| `integrated` | Suggested transcription assembled by comparing OCR readings |
| `status` | Normally `ok`. If no columns are present, `review_empty` indicates that manual review is required |
| `lines` | Details for each column, described below |

Each entry in `lines` contains the following fields.

| Field | Meaning |
|---|---|
| `box` | Column position in the original image, in pixels, as `[left, top, right, bottom]` |
| `candidates` | Readings from each engine. `dev` comes from `model.onnx`, `ndl` from `layout.json`, and `sumi` and `honkoku` from the optional engines below |
| `selected` | Name of the engine selected for `integrated` |
| `reason` | Reason for the selection |
| `text` | Selected reading for this column |
| `style` | Rough visual estimate of how connected the characters are. It does not identify the script style precisely |

For `integrated`, the CLI favors `model.onnx` and considers a replacement only when at least two other engines agree. Without additional engines, `integrated` matches the top-level `text`. The Japanese label `開発版` in `reason` refers to `model.onnx`.

The selection rules can introduce errors. Check `integrated` against the original image before using it as a transcription.

### Adding OCR readings for comparison

The following options apply to `hi-ocr read`. For `batch`, supply `honkoku_lines` and `key` per page.

| Option | Purpose |
|---|---|
| `--sumi FILE` | Add a second ONNX model. It shares `vocab.json` with `model.onnx`, so the vocabularies must match |
| `--honkoku-lines FILE` | Supply readings from [honkoku-ocr](https://huggingface.co/yuta1984/honkoku-ocr) or another engine as a JSON array of strings, one per column in the same order as `layout.json` |
| `--trusted-honkoku-dir DIR` | Run a local copy of honkoku-ocr. Cannot be combined with `--honkoku-lines` |
| `--catalog FILE --key KEY` | Use catalog metadata, such as document type and copying period, to help select readings |
| `--params FILE` | Estimate the period and document type from honkoku readings. Requires a honkoku input option |

Before using `--trusted-honkoku-dir`, run `python -m pip install ".[honkoku]"`. **This option executes Python code in the specified directory.** Only use a directory whose source and contents you have verified.

Supply your own files for `--catalog` and `--params` using the formats below.

### File formats

Use these specifications when preparing your own data or model. Save all JSON files in UTF-8.

#### layout.json format

The outer array contains blocks. Each block is an array of columns, and each column is `[left, top, right, bottom, reading]`. Here is a single-column example.

    [[[10, 12, 50, 200, "天地"]]]

- Use integer pixel coordinates on `page.jpg`, with the origin at the upper left. The right and bottom bounds are exclusive.
- Negative or out-of-bounds coordinates cause an error.
- Use an empty string `""` if no reading is available.
- The CLI ignores the sixth and subsequent elements of each column entry.

#### Recognition model format

| Name | Direction | Type and shape | Meaning |
|---|---|---|---|
| `images` | Input | float32 `[1, 1, 96, width]` | Column image rotated 90° counterclockwise and resized to a height of 96 pixels. White is 0 and black is 1. Width must be a multiple of 8 |
| `widths` | Input | int64 `[1]` | Image width |
| `ids` | Output | Integers | Most likely character ID at each horizontal position |
| `lengths` | Output | One integer | Valid length of `ids` |

`vocab.json` is a JSON array of characters in ID order. ID 0 is the CTC blank. To decode the reading, collapse consecutive repetitions of each ID in `ids`, then remove all zeros.

#### Catalog format for `--catalog`

The catalog is a JSON object keyed by the path passed to `--key`. If there is no exact match, the CLI searches successive parent paths.

    {"文書A/巻1": [{"level": "巻", "id": 1, "forms": [], "genre": "古文書", "copy": "鎌倉時代", "style": "草書"}]}

`level`, `id` and `forms` are required. The following three optional fields influence reading selection. Keep the Japanese values in the input.

- `genre` (document type) accepts `古文書` (documents), `古記録` (historical records) or `帳簿・一覧等` (registers, lists and similar materials).
- `copy` (copying period) is a string containing a period name such as `平安` (Heian), `鎌倉` (Kamakura), `室町` (Muromachi) or `江戸` (Edo).
- `style` (script) accepts `楷書` (regular), `行書` (semi-cursive) or `草書` (cursive).

#### Classifier parameters for `--params`

    {"idf": {"候": 1.2}, "era": {"labels": [...], "b": [...], "w": [{"候": 0.3}, ...]}, "genre": {...}}

The ellipses stand for omitted entries. `idf` assigns weights to individual characters and adjacent character pairs. `era` (period) and `genre` (document type) contain linear classifier parameters. Keep the class order consistent across `labels`, intercepts `b` and per-character weights `w`. The estimated document type affects reading selection only if the catalog provides no type. The estimated period is recorded only in `estimates`.

### Running with Docker

The supplied Dockerfile builds an inference image. It excludes the dependencies for training and running honkoku-ocr.

    docker build -t hi-ocr .
    docker run --rm hi-ocr --help
    docker run --rm hi-ocr batch --help

### Evaluation with the public dataset

The public dataset has no independent evaluation split. To measure full-text recognition accuracy, prepare images of manuscripts excluded from training and their corresponding transcriptions.

### Licensing

The original code in this repository is available under the [Apache License 2.0](LICENSE). Images, transcriptions, third-party models and vocabularies retain their respective terms. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

[Licensing terms for B265](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/RIGHTS.md)

| B265 files | License |
|---|---|
| Weights, vocabulary, recognition settings and model statistics | CC BY-SA 4.0 |
| Original code | Apache-2.0 |
| Original documentation and evaluation results | CC BY 4.0 |

### Glossary

- **Transcription (翻刻)** means rendering historical handwriting such as kuzushiji in modern printed characters. It also refers to the resulting text.
- **Suggested correction (校訂候補)** is a reading selected by comparing multiple outputs to help a reviewer edit the transcription.
- **Historical documents and records (古文書・古記録)** include documents addressed to a recipient, such as letters and orders (古文書), and records such as diaries (古記録).
- **ONNX** is a file format that lets you run a machine learning model independently of the library used to train it.
- **CTC (Connectionist Temporal Classification)** trains a recognizer on paired column images and transcriptions without requiring the position of each character.

[日本語](#日本語) · [Back to English](#english)
