# 第三者のソフトウェア・モデルの利用条件

HI-OCR が利用する、または組み合わせて使える第三者のソフトウェアとモデルについて、確認した利用条件をまとめる。**公開前の草案**であり、確認が済んでいない項目を含む。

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

## Python ライブラリ

`pip` でインストールすると、次のライブラリが各配布元から導入される。

| ライブラリ | 使う場面 | ライセンス |
|---|---|---|
| NumPy | 常に必要 | BSD-3-Clause ほか |
| opencv-python-headless | 常に必要 | Apache-2.0 |
| ONNX Runtime | 常に必要 | MIT |
| ONNX | テスト、学習 | Apache-2.0 |
| Hugging Face Datasets | 学習 | Apache-2.0 |
| Pillow | 学習、honkoku-ocr の実行 | 監査未了 |
| PyTorch | 学習、honkoku-ocr の実行 | 監査未了 |
| Transformers、Torchvision | honkoku-ocr の実行 | 監査未了 |

ライセンス欄は、各パッケージの配布情報に書かれた内容である。

## 確認が済んでいないこと

- 「監査未了」としたライブラリ、honkoku-ocr に付属する Python コード、Docker のベースイメージ（`python:3.13-slim`）の詳しい調査。
- ライブラリを同梱した形（Docker イメージなど）で配布する場合に必要な、各ビルドに含まれる第三者の著作権表示とライセンスの確認。

## 学習データを使う人へ

外部のデータセットで学習するときは、データセットの説明（データカード）と、元の史料画像の所蔵機関が定める条件の両方を確認する。
