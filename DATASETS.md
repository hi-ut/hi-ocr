# 学習データの形式と、学習・評価の手順

`hi-ocr-data` コマンドを使い、行画像とその翻刻から小型の文字認識モデルを学習し、評価する手順を説明する。HI-OCR 全体の説明は [README](README.md) を参照。

ここで作るモデルは、手順の確認や比較の基準に使う小規模なものである。学習済みモデルは読み込まず、最初から学習する。全データを使った学習の時間と認識精度は未測定である。

[公開データセット](https://huggingface.co/datasets/ybeach/hi-ocr-dataset) を使う場合は、準備を済ませてから [Hugging Face のデータセットを使う](#hugging-face-のデータセットを使う) に進む。自分でデータを作る場合は手順1から読む。

## 準備

HI-OCR のソースのディレクトリで、学習用のライブラリを含めてインストールする。

    python -m pip install ".[test,train]"
    python -m unittest discover -s tests -v

テストは合成データで学習と評価を一通り実行する。手元にデータがなくても、環境が整ったかどうかを確かめられる。

## 1. データを用意する

データセットは次の四つの構成（種類ごとのまとまり）からなる。

| 構成 | 画像 | 使い道 | `text` に入れる値 |
|---|---|---|---|
| `character` | 1文字 | 学習 | その文字 |
| `line` | 縦書きの行（行の一部でもよい） | 学習・評価 | 上から下への文字列 |
| `kao` | 花押（かおう。署名代わりの記号） | データの検査のみ | 空文字列 |
| `seal` | 印章 | データの検査のみ | 空文字列 |

花押と印章は文字の学習に使わない。これらを画像から検出するモデルを作るには、ページ上の位置を示す正解データが別に必要である。

### ファイルの配置

[WebDataset](https://huggingface.co/docs/hub/datasets-webdataset) 形式を使う。構成ごとに tar ファイルを作り、同じ名前の PNG と JSON を組にして入れる。

    sample40/
    ├── README.md
    ├── character.tar
    ├── line.tar        … 000001.png, 000001.json, 000002.png, 000002.json, …
    ├── kao.tar
    └── seal.tar

`sample40` はディレクトリ名の例で、配布物には含まれない。

JSON には次の3項目が必要である。

```json
{"category": "line", "text": "天地", "image_sha256": "（64桁の16進数）"}
```

- `category`: 構成の名前
- `text`: 正解の文字列
- `image_sha256`: tar に入れた PNG ファイルの SHA-256（小文字の16進数）

データセットの `README.md` の先頭には、構成と tar の対応を書く。

```yaml
---
configs:
  - config_name: character
    data_files:
      - split: train
        path: character.tar
  - config_name: line
    data_files:
      - split: train
        path: line.tar
  - config_name: kao
    data_files:
      - split: train
        path: kao.tar
  - config_name: seal
    data_files:
      - split: train
        path: seal.tar
---
```

### データを作るときの注意

- 出典、加工の内容、権利に関する情報をデータセットに残す。
- 公開するデータセットには、非公開の画像と、分類があいまいなものを入れない。
- 同じ画像を2回入れない。学習が途中で止まる。
- 縦の長さに比べて文字数が多すぎる行は学習できず、`invalid CTC alignment or loss` と表示して止まる。目安として、文字数は「画像の高さ ÷ 画像の幅 × 12」以下にする。同じ文字が続く箇所があると、さらに余裕が要る。

## 2. データを確認する

    hi-ocr-data check ./sample40

四つの構成について、次の項目を検査し、構成ごとの件数を表示する。構成が一つでも欠けている場合や、件数が 0 の構成がある場合はエラーになる。

- 画像を読み込めるか。
- `category` が構成名と一致するか。
- 画像ファイルから計算した SHA-256 が `image_sha256` と一致するか。
- `text` が文字列か。`character` と `line` では、空文字列や空白だけの文字列もエラーになる。

この検査では、画像に写っている文字と `text` の内容が一致するかどうかは判定しない。翻刻の正誤は別途、画像と照らし合わせて確認する必要がある。

## 3. 学習する

    hi-ocr-data train ./sample40 --out ./run01

GPU は使わず、CPU で学習する。主なオプションは次のとおりである。

| オプション | 内容 | 省略時 |
|---|---|---|
| `--out DIR` | 出力先（必須） | |
| `--configs line` | 使う構成を限る | `character` と `line` の両方 |
| `--limit N` | 構成ごとに先頭の N 件だけを使う | 全件 |
| `--epochs N` | 全データを繰り返す回数 | 1 |
| `--seed N` | 乱数の種 | 17 |

`--out` にはまだ存在しないディレクトリを指定する。すでにあると、学習を始める前にエラーで終わる。

出力されるファイル:

| ファイル | 内容 |
|---|---|
| `model.onnx` | 認識モデル |
| `vocab.json` | 文字の対応表。学習データに現れた文字だけを含む |
| `run.json` | 学習の条件と損失 |
| `train.sha256` | 学習に使った画像のハッシュ値。評価データとの重複を調べるのに使う |

`model.onnx` と `vocab.json` は必ず同じ学習の組で使う。学習データに出てこない文字は認識できない。

作ったモデルでページを読む手順は [README](README.md#1ページを読み取る) のとおりで、手順4のモデルを次のように指定する。

    hi-ocr read page.jpg layout.json run01/model.onnx run01/vocab.json result.json --scale "$scale"

## 4. 評価する

学習に使っていない行画像を、別のデータセットとして用意する。`line` だけでよいが、`README.md` の `split` は `test` または `validation` とする。

    hi-ocr-data evaluate ./held-out --split test --model run01

表示される `cer` は文字誤り率（CER）で、0 に近いほどよい。正解に直すために必要な文字の挿入・削除・置換の回数を合計し、正解の総文字数で割った値である。余分な文字が多いと 1 を超える。旧字体と新字体、異体字、空白の違いも誤りに数える。

結果を読むときは次の点に注意する。

- 学習データと同じ PNG や、評価データの中で重複する PNG が見つかると、エラーで止まる。ただし、保存し直した画像、同じ史料の別の箇所、同じ筆者の別の史料は見分けられない。データを分ける段階で、史料や筆者が重ならないようにする。
- 切り出した行に対する値である。行の検出や読む順番の誤りを含むページ全体の精度は、別に評価する必要がある。

## Hugging Face のデータセットを使う

Hugging Face で公開されたデータセットも、ディレクトリの代わりにリポジトリ ID を渡して使える。再現できるよう、`--revision` に[データの版](https://huggingface.co/docs/datasets/loading)を示す40桁のコミット SHA を必ず指定する。ブランチ名やタグ名は使えない。

次の例は [初回公開版](https://huggingface.co/datasets/ybeach/hi-ocr-dataset/tree/188c208a4cbb1c0e1d3c6be6b71f2cc8c0108019) を使う。まず各構成の先頭1件を確認する。

    HF_DATASET="ybeach/hi-ocr-dataset"
    HF_REVISION="188c208a4cbb1c0e1d3c6be6b71f2cc8c0108019"
    hi-ocr-data check "$HF_DATASET" --revision "$HF_REVISION" --limit 1

4構成の件数がそれぞれ1になれば読み込みに成功している。全件の検査と、文字・行を各100件に限った試験学習は次のように実行する。


    hi-ocr-data check "$HF_DATASET" --revision "$HF_REVISION"
    hi-ocr-data train "$HF_DATASET" --revision "$HF_REVISION" --limit 100 --out run01

全量の検査では136本の tar（約25.4 GB）を読み込む。学習では語彙の作成と各 epoch でデータを読み直すため、全量を繰り返し使う場合は手元への保存を推奨する。公開版のファイル名は `character/train-00000.tar` などで、各構成のパスはデータカードで指定している。

全561,745件が `train` に属する。文字認識用の `character` と `line` は合計537,420件である。同じ字形が両方に含まれる可能性があるため、画像のハッシュの違いだけで独立した評価データと判断しない。引用時には [引用例](https://huggingface.co/datasets/ybeach/hi-ocr-dataset#引用方法--citation) に加え、使用した構成名とコミット SHA を記録する。

## 補足: モデルの構造

行画像を左に90度回転し、高さ96、幅を8の倍数にそろえて入力する。畳み込みとプーリングを3段重ね、続く1次元畳み込みで横方向の各位置の文字を予測する。損失関数は CTC、最適化は AdamW（学習率 0.001）で、1件ずつ学習する。学習中は、全画像のハッシュ値と文字の一覧をメモリに保持する。
