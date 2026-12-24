# 学習データと再現手順

## 1. 入力

[WebDataset](https://huggingface.co/docs/hub/datasets-webdataset) の tar に同名の PNG と JSON を格納し、データセット側の README.md に構成ごとの data_files を定義する。4構成とも train を使用する。ソースコードの配布物に実画像は含まない。

|構成|用途|text|
|---|---|---|
|character|単文字の学習|文字|
|line|縦書きの部分行の学習|上から下への文字列|
|kao|花押の整合性検査|空文字|
|seal|印章の整合性検査|空文字|

JSON に category、text、image_sha256（格納した PNG バイト列の SHA-256 小文字16進表記）が必要。出典・加工内容・権利情報をデータ側に残す。分類が曖昧なものと、非公開の画像を除く。花押・印章は文字列学習には投入しない。検出モデルの学習には別途ページ上の正解位置と評価資料が必要。

## 2. 取得と確認

公開後は環境変数 HF_DATASET にリポジトリ ID、HF_REVISION に[データの固定リビジョン](https://huggingface.co/docs/datasets/loading)（40桁のコミット SHA）を指定する。現時点では未公開のため、実際に検証したのはローカル形式のみ。

    hi-ocr-data check "$HF_DATASET" --revision "$HF_REVISION"
    hi-ocr-data train "$HF_DATASET" --revision "$HF_REVISION" --limit 100 --out run01

ローカルの場合は ID をディレクトリパスに替え、--revision を省く。check は構成、画像の復号、ラベル、ハッシュを確認する。--limit は構成別の先頭件数。省略時は全件。特定の URL やアクセストークンをコードに記録しない。

## 3. 学習と利用

CPU向けの小規模な比較用モデル。既定では単文字、行の順に1件ずつ学習し、語彙は入力中の文字から生成する。--configs line で行のみに限定可能。事前学習済みモデルの読込は行わない。高さ96、縦行を左90度回転、幅方向は8倍単位。3段の畳み込み・プーリングと1次元畳み込みで時系列を出力し、CTC損失で最適化する。

出力先は新規ディレクトリを指定する。model.onnx と vocab.json は常に同じ実行の組を使う。学習時の画像ハッシュは train.sha256、条件と損失は run.json に記録する。全件のハッシュと語彙をメモリに保持する。全量学習の時間と認識精度は未測定。

    hi-ocr read page.jpg layout.json run01/model.onnx run01/vocab.json result.json

行領域の用意と原画像への座標変換は README を参照。独自語彙のモデルに Sumi 用語彙を流用しない。

## 4. 評価

独立した line の test または validation が別途必要。現状の train のみのデータセットでは実行しない。

    hi-ocr-data evaluate ./held-out --split test --model run01

CER は正規化なしの文字単位編集距離の合計を正解文字数の合計で割った値。学習時と同一の PNG や評価内重複は拒否する。再圧縮、同一原史料や同筆者の重複はハッシュだけで排除できないため、データセット作成時に分ける。出力は切り出した行での指標であり、ページ全文の精度は別途評価する。
