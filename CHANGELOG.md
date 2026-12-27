# HI-OCR 変更履歴 / Changelog

## v1.0.0-rc.2

初回のソースコード配布用リリース候補。Python での版表記は `1.0.0rc2`。

- `prepare` で画像を整え、`read` で縦書きの行を認識する。JSON に本文、座標、校訂候補と選択理由を記録する。
- `batch` で複数ページのモデルを共有する。画像の先読み、保存の並列化、CPU・単一 GPU の選択、`--resume` による照合付き再開に対応する。
- `hi-ocr-data` でデータの検査、小型の行認識モデルの学習と評価を行える。
- 画像の行区画、モデルと語彙は利用者が用意する。所内運用版 v1.1 の文脈補正機能や B265 の重みは含まない。

### English

This first source release candidate provides single-page and batch recognition of vertical Japanese handwriting from external layouts and ONNX models. It records alternative readings and selection reasons, reuses inference sessions, overlaps input and output, and supports verified restart. It includes dataset checks and a small training baseline. It excludes model weights, vocabularies and the institutional v1.1 context correction service.

[Usage / 使い方](README.md) · [Data / データ](DATASETS.md) · [Third-party terms / 第三者の利用条件](THIRD_PARTY_NOTICES.md)
