# rokko-geofusion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mr-Kondo/rokko-geofusion/blob/main/notebooks/geofusion_demo.ipynb)

## 標高・航空写真・地図から土地の特徴を調べる

国土地理院の標高データと航空写真に、OpenStreetMap（OSM）の建物・道路・水域などを重ねます。標高から斜面の傾きや点群を求め、航空写真から建物や植生などを分類します。既定の範囲は、神戸大学の六甲台キャンパス周辺の 2 km 四方です。

## 1 m 四方で照合し、分類の根拠を残す

共通の座標系と格子を使い、解像度が異なる 5 m の標高データと 0.5 m の航空写真の端をそろえます。地形、写真、画像分類、OSM の情報を 1 m 四方のセルごとにまとめるため、同じ場所で照合できます。各セルの `rule` 列で、分類に使ったルールを確認できます。

## 六甲台では地図で道路と建物の分類を補えた

- **地形**。標高は 26.7〜512.0 m、斜面の傾きは平均 14.2°
- **道路と建物**。OSM のデータで道路 484,236 セルと建物 87,797 セルを補完
- **位置合わせ**。画像分類と OSM の建物が最も重なる位置のずれは 0.0 m（4 m 刻みで検証）
- **点群の着色**。航空写真で着色できなかった点は 161,604 点中 0 点
- **高さの限界**。既定では建物や樹木を含む地表面の高さデータ（DSM）がなく、建物などの地面からの高さは判定不可

道路と建物の補完数は、画像分類のラベルを OSM の情報で補ったセルの数です。六甲台全体の分類精度は未評価です。

## 六甲台の分析を試す

### Google Colab で実行

[デモノートブック](https://colab.research.google.com/github/Mr-Kondo/rokko-geofusion/blob/main/notebooks/geofusion_demo.ipynb)を開き、上から順に実行します。フォークを使う場合は、最初のセルの `REPO_URL` を変更します。

### 手元の環境で実行

Python 3.10 以降が必要です。動作確認の基準は Python 3.12 です。

```bash
git clone https://github.com/Mr-Kondo/rokko-geofusion.git && cd rokko-geofusion
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
python scripts/check_environment.py --config configs/rokko.yaml
python scripts/run_pipeline.py --config configs/rokko.yaml --stage all
```

`--list-stages` で工程を一覧表示できます。個別に実行するには `--stage fusion` のように工程名を指定します。CPU でも実行できますが、点群の学習には時間がかかります。

出力は `outputs/<roi>/` に保存されます。図、ラスタ、着色点群（LAZ）、統合表（Parquet）、検証結果、報告書を確認できます。成果物の座標系や出典、処理条件は `<name>.meta.json` に記録します。

## 分析する地域やデータを変える

[configs/rokko.yaml](configs/rokko.yaml) の `roi` に分析範囲を指定します。六甲台の中心は北緯 34.7284°、東経 135.2348°です。座標系は範囲の指定に EPSG:4326、タイル取得に EPSG:3857 を使います。分析用の `crs.projected` は既定で EPSG:6673（JGD2011 の V 系）です。別の地域では必要に応じて変更します。

データの取得先も同じ設定ファイルで確認できます。ダウンロードした標高・航空写真と Overpass API の応答は `data/raw/_cache` に保存します。

設定ファイルを編集せずに値を変えるには `--set` を使います。

```bash
python scripts/run_pipeline.py --config configs/rokko.yaml --stage all \
  --set roi.radius_m=500 --set imagery.zoom=17 --set segmentation.enabled=false
```

Python から分析し、処理済みの範囲の一部を再取得せずに集計できます。集計範囲の指定順は西端、南端、東端、北端です。

```python
from rokko_geofusion.interactive import analyze_roi, summarize_subregion

analysis = analyze_roi(center=(34.7100, 135.2100), radius_m=500, name="kobe_port")
print(analysis.summary())
stats = summarize_subregion(analysis.config, [135.209, 34.709, 135.211, 34.711])
```

### 建物や樹木の高さを扱う

既定の標高データは国土地理院の 5 m メッシュです。欠損は 10 m メッシュで補います。この格子から作る点群では、植生の立体構造や建物の外壁は表現できません。DSM がない場合、高さを使う統合ルールは `metrics/fusion.json` に `skipped` と記録します。

手元の DSM を使うには、次のように指定します。

```yaml
lidar:
  dsm:
    provider: local_raster
    local: { path: data/raw/dsm.tif }
```

等間隔の XYZ データなら `provider: local_xyz` を指定し、`local` に `path` と `crs` を設定します。確認済みの CKAN データなら `provider: ckan` と `ckan.resource_url` を指定します。候補は `python scripts/download_lidar.py --discover "<query>"` で検索できます。

## 分析結果を確かめる

```bash
python scripts/validate.py --config configs/rokko.yaml
```

検証結果は `outputs/<roi>/metrics/validation.{json,md}` に保存されます。六甲台では全 7 項目のうち 5 項目が合格しました。DSM が必要な V3・V4 は判定できませんでした。同じマシンでの再実行は `bitwise_digest`、異なるマシン間は領域全体の統計に基づく `digest` で比較します。比較に使った値は `digest_inputs` に記録します。

### 航空写真の分類と点群の比較

既定の画像分類モデルは `IgorNer/segformer-b5-loveda` です。モデルのラベル対応を補正すると、OSM との照合で建物の再現率が 0.18 から 0.78、道路の適合率が 0.12 から 0.78 になりました。このモデルは中国の航空写真で学習しており、六甲台では水域の適合率が低めでした。統合時は OSM の水域を優先します。

PointNet では、座標だけの入力に色、地形、画像分類と GIS の情報を順に加えて比較しました。特徴量を加えるほど統合クラスとの一致度（AMI）は上がり、クラスタの分かれ具合を示すシルエット係数は下がりました。最後の入力には統合クラスにも使った画像分類が含まれるため、AMI は高く出やすくなります。正解ラベルを使った精度評価は行っていません。

### AI の報告書と元データを照合する

既定では Qwen3-VL をローカルで動かすため、API キーは不要です。VLM が画像から所見を出し、LLM が Python で計算した数値と所見を報告書にまとめます。モデルは数値の意味を取り違えることがあるため、報告の計測欄を `reports/analysis_payload.json` と照合してください。

初回はモデルの重みを取得します。検出したメモリに応じて約 4.3〜17.5 GB の重みを使います。ダウンロードが 0 B/s で止まったら、`HF_HUB_DISABLE_XET=1` で再実行します。モデル選択や外部 API の設定は [configs/rokko.yaml](configs/rokko.yaml) を参照してください。

## 開発とテスト

処理本体は `src/rokko_geofusion/`、実行用の CLI は `scripts/` にあります。開発時のルールは [CLAUDE.md](CLAUDE.md) を参照してください。

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m pytest -q -m "not network"
ruff check src scripts tests
```

## ライセンス

コードは [MIT ライセンス](LICENSE) です。標高と航空写真には国土地理院の利用規約が適用されます。GIS データの出典は © OpenStreetMap contributors（ODbL）です。派生データベースの `fusion_cells.parquet` には ODbL の継承条件が適用されます。モデルの重みには各モデルのライセンスが適用されます。`outputs/` の内容を再配布するときは、それぞれの条件を確認してください。
