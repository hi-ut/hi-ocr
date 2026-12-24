# HI-OCR v1.0 公開準備版

手書き日本史料の縦書き行を読み、本文と校訂候補を別々に記録する推論ツール。パッケージ版 1.0.0rc2。自作コードは [Apache-2.0](LICENSE) で提供する。画像、翻刻、第三者のモデルと語彙にはそれぞれの利用条件が適用される。

## Hugging Face データから学習する

[データ仕様・学習・評価の手順](DATASETS.md) に従い、自前の語彙と小型の CNN-CTC モデルを生成できる。Sumi-OCR の重みを使う本番 E10 と学習系統が異なる。性能の同等性は検証していない。データセットの公開先は未確定。

    python -m pip install ".[test,train]"
    hi-ocr-data check ./sample40
    hi-ocr-data train ./sample40 --out ./run01
    python -m unittest discover -s tests -v

sample40 は別途用意する形式確認用のデータディレクトリ。配布ソースだけで実行できる合成データの学習試験は上記の最初と最後のコマンドで行う。

## 推論だけを試す

Python 3.13 の仮想環境で次を実行する。

    python -m pip install ".[test]"
    python -m unittest discover -s tests -v
    hi-ocr --help

基本テストは合成画像、固定値を返す小型 ONNX、架空の語彙を一時生成する。train が未導入なら学習テストをスキップする。実データや外部モデルをダウンロードしない。認識精度を測る試験ではない。

## 1ページの処理

    scale=$(hi-ocr prepare original.tif page.jpg)
    # page.jpg を外部の NDL 古典籍 OCR で処理して layout.json を用意する
    hi-ocr read page.jpg layout.json model.onnx vocab.json result.json --scale "$scale"

入力の先頭画像を読み、暗い画像を反転し、長辺を最大3500画素に縮小する。行領域と読み順は外部入力。layout.json は UTF-8 の三重配列で、各行の先頭5要素は処理済み画像における左、上、右、下、NDL の認識文字列。右と下は範囲外。負値や画像外の座標は拒否する。例は [[[10, 12, 50, 200, "天地"]]]。同じ画像から生成した結果を指定する。既存の出力先は上書きしない。

本文モデルは images（float32、NCHW、高さ96）、widths（int64）を入力とし、ids と lengths を返す ONNX。語彙は ID 順の JSON 配列で 0 を CTC blank とする。モデルの語彙は必ず照合する。縦行を左90度回転して推論する。CPU で動作する。

- --sumi FILE は同じ語彙の比較用モデルを追加する。
- --honkoku-lines FILE は行順の文字列配列を受け取る。代わりに --trusted-honkoku-dir DIR と追加依存 .[honkoku] でローカルのモデルを実行できる。独自 Python コードを実行するため、出所と内容を検証したディレクトリのみを指定する。
- --params FILE は honkoku の読みから年代・種別を推定する分類器の係数。--catalog FILE と --key KEY は任意の目録照合に使う。いずれも非同梱。
- text は主モデルの本文、integrated は選択後の本文。lines の candidates、selected、reason、box は各方式の読み、採用方式、理由、原画像座標。0行は review_empty として確認対象にする。

本番の E10 は Sumi-OCR から全層を追加学習したモデル。独立学習した方式とは扱わない。本番と同じ比較には全候補と対応する補助データが必要。推論用の Dockerfile は CPU 基本構成のみ。施設固有の常駐監視、学習環境、画像、目録、重み、語彙は含まない。[依存関係](THIRD_PARTY_NOTICES.md)も参照。
