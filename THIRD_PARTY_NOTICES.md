# 依存関係の確認記録（公開前草案）

以下の外部モデルやソフトウェア本体はソース配布候補に含めていない。

- [NDL古典籍OCR](https://github.com/ndl-lab/ndlkotenocr_cli) — 国立国会図書館、プログラムは CC BY 4.0 表示。外部で作成した行座標と読み順を入力にする。
- [honkoku-ocr](https://huggingface.co/yuta1984/honkoku-ocr/blob/b0bc83884980826b884a2cfde5ca4275b7d911db/README.md) — yuta1984、CC BY-SA 4.0 表示。比較用の任意入力。
- [Sumi-OCR ソース](https://github.com/Kotomiya07/sumi-ocr) は MIT（Copyright (c) 2026 Kotomiya07）。SciPy 由来部分は BSD-3-Clause。コードの転載はない。
- [Sumi-OCR モデル](https://huggingface.co/Kotomiya07/sumi-ocr-web/blob/b3833871124d0f7894f91b44bcc4cfd9721352f6/README.md) — Kotomiya07、認識重み・語彙の再配布許諾は未確認。派生モデルも非同梱。
- テスト環境の配布メタデータでは NumPy は BSD-3-Clause 等、opencv-python-headless は Apache-2.0、ONNX Runtime は MIT、テスト用 ONNX は Apache-2.0。バイナリ同梱時には各ビルドに含まれる第三者の表示とライセンスも別途確認する。
- 任意の PyTorch、Transformers、Torchvision、Pillow、モデル独自コードと Docker ベースイメージの完全な監査は未了。

## 学習用の追加依存

hi-ocr-data では Hugging Face Datasets、Pillow、PyTorch、ONNX を使用する。各ライブラリは別途インストールする。今回の公開候補には第三者の重み・語彙・学習データおよび生成済みモデルを含めない。外部データ利用者は各データカードと原資料の条件を確認する。自作コードの許諾は別に決定する。
