# 第三者のソフトウェア・モデルの利用条件

HI-OCR v1.0.0-rc.2 のソース配布に関する表示（2026年12月28日確認）。このリリースにはソースコード、テスト、文書、ビルド手順を収録する。Docker イメージや実行環境は配布しない。

HI-OCR の自作コードは [Apache License 2.0](LICENSE) で提供する。ここに挙げるソフトウェア、モデルの重み、語彙、学習データは、いずれも HI-OCR の配布物に含まない。使う人がそれぞれの配布元から入手し、その条件に従う。

## 別途公開している HI-OCR B265 β版

[HI-OCR B265](https://huggingface.co/ybeach/hi-ocr-b265) は専用の推論スクリプトで使用する。このリポジトリには同梱していない。B265 は Sumi-OCR の重み・語彙を使用しない。

B265 のモデル本体は CC BY-SA 4.0、独自コードは Apache-2.0、独自の文書・評価結果は CC BY 4.0 で提供する。第三者資料には各出典の条件が適用される。再配布時は [ファイル別の条件と表示例](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/RIGHTS.md) と [出典・加工記録](https://huggingface.co/ybeach/hi-ocr-b265/blob/main/SOURCES.md) を参照。

## 外部の OCR とモデル

| 名称 | 作成者 | 利用条件 | HI-OCR での使い方 |
|---|---|---|---|
| [NDL古典籍OCR](https://github.com/ndl-lab/ndlkotenocr_cli) | 国立国会図書館 | CC BY 4.0 | 行の位置、読む順番、読みを入力として使う |
| [NDL古典籍OCR-Lite](https://github.com/ndl-lab/ndlkotenocr-lite) | 国立国会図書館 | CC BY 4.0 | 同上（形式の変換が必要） |
| [honkoku-ocr](https://huggingface.co/yuta1984/honkoku-ocr/blob/b0bc83884980826b884a2cfde5ca4275b7d911db/README.md) | yuta1984 | CC BY-SA 4.0 | 比較用の読みとして使う（任意） |
| [Sumi-OCR のソースコード](https://github.com/Kotomiya07/sumi-ocr) | Kotomiya07 | MIT（Copyright (c) 2026 Kotomiya07）。SciPy に由来する部分は BSD-3-Clause | コードは転載していない |
| [Sumi-OCR のモデル（重み・語彙）](https://huggingface.co/Kotomiya07/sumi-ocr-web/blob/b3833871124d0f7894f91b44bcc4cfd9721352f6/README.md) | Kotomiya07 | **再配布の可否は未確認** | 認識モデルとして使える。開発者が内部で使うモデルは、これに追加学習したもの |

Sumi-OCR のソースコードの MIT ライセンスが、モデルの重みと語彙にも及ぶとは確認できていない。そのため、Sumi-OCR のモデルも、それに追加学習したモデルも配布物に含めていない。

honkoku-ocr のライセンス欄は指定したリビジョンのモデルカードの表示に基づく。[画像処理](https://huggingface.co/yuta1984/honkoku-ocr/blob/b0bc83884980826b884a2cfde5ca4275b7d911db/image_processing_kuzushiji.py)と[推論](https://huggingface.co/yuta1984/honkoku-ocr/blob/b0bc83884980826b884a2cfde5ca4275b7d911db/modeling_kuzushiji.py)の Python ファイルには個別のライセンス表示を確認できなかった。HI-OCR はこれらを転載しない。`--trusted-honkoku-dir` は利用者が用意したディレクトリのコードを実行するため、内容を確認してから指定する。

## Python ライブラリ

以下は直接依存する配布物と、任意で利用する GPU 版の主な表示である。リンク先で対象バージョンの条件を確認できる。

| 配布物 | 用途 | 主なライセンス |
|---|---|---|
| [setuptools](https://pypi.org/project/setuptools/) | ビルド | MIT |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) | 配列処理 | BSD-3-Clause ほか。バンドルされた数値計算ライブラリには別途表示あり |
| [opencv-python-headless](https://pypi.org/project/opencv-python-headless/) | 画像処理 | OpenCV 本体は Apache-2.0、[Python パッケージ作成用コード](https://github.com/opencv/opencv-python/blob/master/LICENSE.txt)は MIT。[第三者の表示](https://github.com/opencv/opencv-python/blob/master/LICENSE-3RD-PARTY.txt)も参照 |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) / [GPU 版](https://pypi.org/project/onnxruntime-gpu/) | 推論 | MIT。CUDA、cuDNN 等には各配布元の条件が適用される |
| [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) | テスト、学習 | Apache-2.0 |
| [Hugging Face Datasets](https://github.com/huggingface/datasets/blob/main/LICENSE) | 学習 | Apache-2.0 |
| [Pillow](https://github.com/python-pillow/Pillow/blob/main/LICENSE) | 学習、honkoku-ocr | MIT-CMU |
| [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | 学習、honkoku-ocr | BSD-3-Clause ほか。同梱部品の条件は配布物ごとに異なる |
| [Transformers](https://github.com/huggingface/transformers/blob/v4.46.3/LICENSE) | honkoku-ocr | Apache-2.0 |
| [Torchvision](https://github.com/pytorch/vision/blob/main/LICENSE) | honkoku-ocr | BSD-3-Clause |

## コンテナを作成する場合

付属の Dockerfile は [Python 公式イメージ](https://hub.docker.com/_/python) の `python:3.13-slim` を参照する。[イメージ作成用コード](https://github.com/docker-library/python/blob/master/LICENSE) は MIT、[CPython](https://docs.python.org/3/license.html) には PSF License 等が適用される。Debian の各パッケージや Python の依存ライブラリにも固有の条件がある。イメージを再配布する際は実際のビルドに含まれるバージョン、著作権表示、ライセンス文書、ソース提供等の要否を確認する。

## Scope of the release

The Apache-2.0 license covers the original HI-OCR code. This source release excludes third-party packages, container images, datasets, model weights and vocabularies. The links above identify the upstream terms. The Sumi-OCR source license does not establish permission to redistribute its weights. The optional honkoku integration executes user-supplied code. Review that code and its terms before use.

## 学習データを使う人へ

外部のデータセットで学習するときは、データセットの説明（データカード）と、元の史料画像の所蔵機関が定める条件の両方を確認する。
