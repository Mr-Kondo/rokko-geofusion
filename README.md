# rokko-geofusion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mr-Kondo/rokko-geofusion/blob/main/notebooks/geofusion_demo.ipynb)

標高、航空写真、地理情報システム（GIS）のデータを同じ座標系にそろえ、地形と土地被覆を分析するツールです。既定の対象範囲（ROI）は、神戸大学の六甲台キャンパス周辺の 2 km 四方です。中心は北緯 34.7284°、東経 135.2348°です。別の地域を分析するには、`configs/rokko.yaml` の `roi` を変更し、必要に応じて分析用の座標系 `crs.projected` を設定します。

標高から傾斜、斜面方位、局所起伏、陰影図、点群を作り、航空写真を SegFormer で分類します。地形、航空写真、画像分類、GIS の情報を 1 m 四方のセルに統合します。PointNet では、これらの情報が点群の特徴にどう影響するかを比較します。画像を読む VLM と、結果を報告書にまとめる LLM は、既定ではローカルモデルを使います。

| 処理           | 六甲台での出力                                                 |
| -------------- | -------------------------------------------------------------- |
| 標高・地形     | 5 m メッシュ、標高 26.7〜512.0 m、傾斜の平均 14.2°・最大 65.7° |
| 航空写真       | 解像度 0.5 m、4,020 × 4,020 ピクセルの RGB 画像                |
| GIS            | 建物 1,538 件、道路 970 件、水域 50 件、土地利用 98 件         |
| 点群           | 航空写真で着色した 161,604 点（LAZ）                           |
| 画像分類       | 6 クラスの分類結果と信頼度                                     |
| データ統合     | 4,040,100 セル、19 列の特徴量と分類結果                        |
| 点群の機械学習 | 1,680 タイルについて 4 種類の特徴量を比較                      |

六甲台での標高と航空写真の取得範囲は、いずれも ROI の 100% でした。

## 使い方

### Google Colab

[デモノートブック](https://colab.research.google.com/github/Mr-Kondo/rokko-geofusion/blob/main/notebooks/geofusion_demo.ipynb)を開き、上から順に実行します。セル 01 でリポジトリを取得してパッケージをインストールします。フォークを使う場合は、このセルの `REPO_URL` を変更します。

### コマンドライン

Python 3.10 以降が必要です。動作確認の基準は Colab と同じ Python 3.12 です。さらに新しいバージョンでは rasterio や geopandas のビルド済みパッケージがまだ提供されていないことがあります。

```bash
git clone https://github.com/Mr-Kondo/rokko-geofusion.git && cd rokko-geofusion
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
python scripts/check_environment.py --config configs/rokko.yaml
```

`all` には `pointcloud`（LAZ 入出力）、`ml`（機械学習）、`ai`（Anthropic SDK）、`viz`（可視化）が含まれます。必要な機能だけを入れるには、`all` を該当する名前に置き換えます。

```bash
python scripts/run_pipeline.py --config configs/rokko.yaml --stage all
python scripts/run_pipeline.py --config configs/rokko.yaml --stage fusion
python scripts/run_pipeline.py --list-stages
```

各工程のスクリプトは `scripts/` から個別に実行できます。設定ファイルを編集せずに値を変えるには、`--set` を使います。

```bash
python scripts/run_pipeline.py --config configs/rokko.yaml --stage all \
  --set roi.radius_m=500 --set imagery.zoom=17 --set segmentation.enabled=false
```

### Python API

`analyze_roi` で新しい範囲のデータを取得して分析し、`summarize_subregion` で処理済み範囲の一部を再ダウンロードせずに集計します。集計範囲は西端、南端、東端、北端の順に指定します。

```python
from rokko_geofusion.interactive import analyze_roi, summarize_subregion

analysis = analyze_roi(center=(34.7100, 135.2100), radius_m=500, name="kobe_port")
print(analysis.summary())
stats = summarize_subregion(analysis.config, [135.209, 34.709, 135.211, 34.711])
```

## データと座標系

| データ      | 取得元                                               | 内容                                                                                         |
| ----------- | ---------------------------------------------------- | -------------------------------------------------------------------------------------------- |
| 標高（DEM） | `cyberjapandata.gsi.go.jp/xyz/dem5a/{z}/{x}/{y}.txt` | 国土地理院の 5 m メッシュ。ズーム 15、256 × 256 の標高値を収めた CSV                         |
| 標高の補完  | `.../xyz/dem/{z}/{x}/{y}.txt`                        | 5 m メッシュの欠損を DEM10B（10 m メッシュ、ズーム 14）で補完                                |
| 航空写真    | `.../xyz/seamlessphoto/{z}/{x}/{y}.jpg`              | 全国のシームレス写真。代替は `ort`                                                           |
| GIS         | `overpass-api.de/api/interpreter`                    | OpenStreetMap の地物。用途を明示する `User-Agent` が必要（未指定時は 406）。ミラーを設定済み |
| カタログ    | `geospatial.jp/ckan/api/3/action/...`                | CKAN から候補データと取得 URL を検索                                                         |

標高と航空写真の出典は国土地理院、GIS データの出典は © OpenStreetMap contributors（ODbL）です。開発時に取得先の応答を確認しました。外部サービスの変更は `tests/test_network.py` で検出します。

### 地表面モデル（DSM）

既定では `lidar.dsm.provider: none` です。候補だった兵庫県の高精度 3D データは、開発時の CKAN 検索で該当データが見つからず、安定した公開ダウンロード URL を確認できませんでした。

DSM がない場合、地面からの高さ（nDSM）を示す `ndsm.tif` と `object_height` の統計は生成されません。高さを使う統合ルールは `skipped`、空間検証 V3・V4 は `unavailable` になります。

手元の GeoTIFF を使う場合は、次のように設定します。

```yaml
lidar:
  dsm:
    provider: local_raster
    local: { path: data/raw/dsm.tif }
```

等間隔の XYZ データなら `provider: local_xyz` を指定し、`local` に `path` と `crs`（例 `EPSG:6673`）を書きます。確認済みの CKAN リソースを使う場合は `provider: ckan` と `ckan.resource_url` を指定します。候補は `python scripts/download_lidar.py --discover "<query>"` で検索できます。

既定の標高データは、標高タイルを再サンプリングした格子です。この格子から作る点群では、LiDAR の生データに含まれる植生の立体構造、電線、建物の外壁は表現できません。既定の標高と点群のメタデータには `is_true_lidar: false` を記録します。

### 座標参照系（CRS）

| 設定         | 既定値    | 用途                                       |
| ------------ | --------- | ------------------------------------------ |
| `geographic` | EPSG:4326 | 対象範囲の指定とウェブ地図                 |
| `tile`       | EPSG:3857 | XYZ タイルの取得                           |
| `projected`  | EPSG:6673 | 全分析で使う JGD2011 / 平面直角座標系 V 系 |

各ラスタを分析用の座標系に一度だけ再投影し、共通の格子（`crs.grid_snap_m`、既定 10 m）にそろえます。これにより 0.5 m の航空写真と 5 m の DEM の外縁が一致します。解像度ごとに格子をそろえていたときは、縁の 801 点で色を取得できなかったため、`tests/test_crs.py` で再発を防いでいます。実装内の EPSG コードは `config.py` に限ります。

## 分析と検証

### 画像分類とデータ統合

既定の画像分類モデルは、解像度 0.3 m の航空写真データセット LoveDA で調整した `IgorNer/segformer-b5-loveda` です。プロジェクトのクラスとはラベル名で対応付けるため、Hugging Face の別のセマンティックセグメンテーションモデルも指定できます。汎用の ADE20K モデルは高速ですが、真上から撮った画像では精度が下がります。

既定モデルが公開する `id2label` は、学習済みのクラス番号とずれています。公開時のクラス 0 は六甲台で一度も予測されませんでした。`segmentation.label_overrides` で対応を補正した結果は次のとおりです。`python scripts/validate.py --check SEG` で確認できます。

| ラベルの対応 | 建物の IoU | 建物の再現率 | 道路の適合率 |
| ------------ | ---------- | ------------ | ------------ |
| 公開時       | 0.038      | 0.18         | 0.12         |
| 補正後       | 0.259      | 0.78         | 0.78         |

これは別に取得した OSM の地物との照合結果です。六甲台全体の分類精度は未評価です。学習データは中国の航空写真なので、日本で使う際には地域差があります。六甲台では不透水面を過大に分類し、水域の適合率も低めでした。データ統合では OSM の水域を優先します。

統合表には、1 m 四方のセルごとに 1 行を記録します。`rule` からセルの分類に使ったルールを確認できます。六甲台では GIS データにより、画像分類が見逃した道路 484,236 セルと建物 87,797 セルを補いました。

```text
x, y, z, r, g, b, elevation, object_height, slope, aspect, relief,
image_class, image_confidence, in_building, on_road, in_water,
building_height_osm, fused_class, rule
```

DSM がない場合、建物 2.5 m 以上、高木 3 m 以上、道路 1 m 以下の判定は省略します。`metrics/fusion.json` に `skipped`、ログに `RULE NOT APPLIED` を記録します。

OSM の建物形状は屋根の輪郭で、高さタグがあるのは一部です。高さの出典は `height_source` に記録します。OSM のリレーションからポリゴンを作る際は外周のみを使うため、中庭は建物に含まれます。

### 点群の機械学習

統合表から対象範囲をタイルに分け、ボクセル化してから点を抽出します。同じ点群に与える特徴量を変え、4 種類のセットを比較します。各セットでは同じタイルからデータ拡張で 2 つの入力を作り、NT-Xent 損失で PointNet を自己教師あり学習させます。

正解ラベルがないため、クラスタの分かれ具合を示すシルエット係数と、統合クラスとの一致度を示す調整済み相互情報量（AMI）を比較します。

六甲台での結果は、50 m 四方の 1,680 タイル、各 4,096 点、20 エポックで測定しました。

| 特徴量セット                 | 入力（累積）                                              | チャネル数 | 最終損失 | シルエット係数 | AMI   |
| ---------------------------- | --------------------------------------------------------- | ---------- | -------- | -------------- | ----- |
| A `xyz`                      | 座標                                                      | 3          | 0.116    | 0.415          | 0.184 |
| B `xyz_rgb`                  | 色を追加                                                  | 6          | 0.156    | 0.354          | 0.194 |
| C `xyz_rgb_terrain`          | 傾斜、斜面方位の sin・cos、局所起伏、高さとその有無を追加 | 12         | 0.135    | 0.222          | 0.196 |
| D `xyz_rgb_terrain_semantic` | 信頼度で重み付けした画像分類と GIS フラグを追加           | 20         | 0.127    | 0.215          | 0.229 |

特徴量を加えると AMI は上がり、シルエット係数は下がりました。D には統合クラスの算出にも使った画像分類が含まれるため、AMI が高く出やすくなります。

傾斜などの特徴量は回転や微小な位置ずれで変わらないため、同じタイルを容易に識別できていました。その状態では損失が 0.003 まで下がり、特徴量を増やすと評価指標が悪化しました。`pointcloud_ml.augment_feature_dropout` は、対策として入力ごとに座標以外のチャネルを一部隠します。

1 タイル当たりの点数は、GPU メモリが 9 GB 以上なら 4,096、Apple シリコンなら 2,048、CPU なら 1,024 が目安です。上限は `pointcloud_ml.num_points` です。実際の点数とバッチサイズを結果に記録します。比較に使うタイルは機種間で共通です。

### VLM と LLM

既定の `provider: local` では、Qwen3-VL（Apache-2.0）を両工程で使います。API キーは不要で、推論データは実行環境の外に送信されません。`model: auto` は `local_models.auto_tiers` に従ってモデルを選びます。判定には、CUDA では VRAM を、Apple シリコンではユニファイドメモリの半分を使います。

| 判定に使うメモリ       | モデル                      | 重みの容量 |
| ---------------------- | --------------------------- | ---------- |
| 30 GB 以上             | `Qwen/Qwen3-VL-8B-Instruct` | 17.5 GB    |
| 12 GB 以上、30 GB 未満 | `Qwen/Qwen3-VL-4B-Instruct` | 8.9 GB     |
| 12 GB 未満、または CPU | `Qwen/Qwen3-VL-2B-Instruct` | 4.3 GB     |

対応 GPU では bf16、T4 では fp16 で実行します。`auto` の代わりに Hugging Face のモデル ID を指定でき、`llm.model` にはテキスト専用モデルも使えます。外部 API を使う場合は `provider: anthropic` または `provider: openai` と、モデル名、API キーを指定します。

VLM の入力は、航空写真、着色点群、標高、傾斜、nDSM、分類結果を描いた画像です。画像には単位と座標系を添えます。出力は数値を含まない構造化データです。

LLM は Python で集計した数値と VLM の所見を受け取ります。計測（Measured）、観察（Observed）、推論（Inferred）、不確かさ（Uncertain）を分けて報告します。試験では、4B モデルが範囲全体の標高差（実際は 485 m）として、局所起伏の最大値（50 m）を報告したことがあります。入力には標高範囲と局所起伏の定義を明記しています。計測欄は `reports/analysis_payload.json` と照合してください。

`reports/*.json` の `runtime` にはモデル、デバイス、データ型、選択理由を記録します。ローカル推論が失敗すると、以前の結果を `status: "failed"` と対処方法で上書きします。

```bash
python scripts/run_vlm.py --config configs/rokko.yaml
python scripts/run_llm.py --config configs/rokko.yaml
# 入力だけを確認
python scripts/run_vlm.py --config configs/rokko.yaml --render-only
python scripts/run_llm.py --config configs/rokko.yaml --prompt-only
# モデルを実際に読み込み、応答を確認
RGF_TEST_LOCAL_MODEL=Qwen/Qwen3-VL-8B-Instruct python -m pytest -q -m local_model
```

モデルのダウンロードが 0 B/s で止まった場合は、`HF_HUB_DISABLE_XET=1` を設定して再実行します。Xet から HTTP に切り替え、途中まで取得したファイルから再開します。

### 空間検証と再現性

空間検証は `python scripts/validate.py --config configs/rokko.yaml` で実行します。結果は `outputs/<roi>/metrics/validation.{json,md}` に保存します。六甲台では全 7 項目のうち 5 項目が合格し、DSM が必要な 2 項目は判定できませんでした。

| 検証                           | 六甲台での結果                                       |
| ------------------------------ | ---------------------------------------------------- |
| V1 航空写真と GIS の位置合わせ | 建物の重なりが最大になるずれは 0.0 m                 |
| V2 格子の一致                  | 4 種類のラスタが同じ原点と EPSG:6673 を使用          |
| V3 DSM が DEM 以上か           | DSM 未設定のため `unavailable`                       |
| V4 建物の位置で nDSM が高いか  | DSM 未設定のため `unavailable`                       |
| V5 点群と航空写真の色の一致    | 161,604 点、未着色 0 点、相関係数 1.0000             |
| V6 再実行時の一致              | 同じ環境で再計算した傾斜と斜面方位がビット単位で一致 |
| SEG OSM 地物との照合           | 建物の再現率 0.78、道路の適合率 0.78                 |

V6 では、同一マシン内の比較に傾斜と斜面方位のバイト列から作る `bitwise_digest` を使います。マシンが異なる場合は、標高・傾斜・局所起伏の件数、平均、標準偏差を小数第 3 位に丸め、設定と格子を加えた `digest` を比較します。値が異なるときは `validation.json` の `digest_inputs` を項目ごとに確認できます。六甲台の `digest` は `5e8cd2bb14ce6077`、設定の識別値は `d7f8420a356ecdaa` です。

浮動小数点の末尾桁に誤差を加えた試験では 20 回すべてで `digest` が一致しました。範囲全体の標高が 1 cm 変わる場合、一部が 1 m 変わる場合、設定が変わる場合には値が変わります。地面がほぼ平らな箇所は、勾配が `1e-4`（約 0.006°）未満なら斜面方位を未定義とします。

同じ環境で再実行すると、MPS で分類した 16,160,400 セルがすべて一致しました。統合した 4,040,100 セルもルールごとの件数とクラスの割合が一致しました。分類タイルの角の重みを 0.0025 から 0.05 に修正した際は、クラスの境界にあるセルの分類が変わりました。該当するセルは全統合セルの約 0.005% です。GeoTIFF は実行日時 `created_utc` を含みます。再現性は画素値や指標の JSON で確認します。

ローカル推論では温度 0 で最有力トークンを選びます。Apple シリコンの bf16 で 2 回実行した結果は同一でした。fp16 と bf16 では出力が異なり、一部の CUDA カーネルによる非決定性は未測定です。

## 実行環境と所要時間

CPU、RAM、GPU、VRAM に応じてタイルとバッチのサイズ、点数を決めます。メモリ不足時は、バッチ、タイル、点数の順に縮小し、それでも足りなければ CPU に切り替えます。

| 環境             | 六甲台での実測・目安                                                                                        |
| ---------------- | ----------------------------------------------------------------------------------------------------------- |
| Colab A100 80 GB | 統合 146 秒、点群学習 526 秒、8B（bf16）で VLM 87 秒・LLM 54 秒                                             |
| Apple M シリーズ | MPS で画像分類約 13 秒、4B（bf16）で VLM 90 秒・LLM 5.5 分                                                  |
| Colab T4 / L4    | 4B をそれぞれ fp16 / bf16 で使用。実機の所要時間は未測定                                                    |
| CPU のみ         | 点群学習に時間がかかり、VLM と LLM は 2B を使用。Colab CPU では点数制限の適用前に 3.2 時間                  |
| メモリ・ディスク | RAM はピーク約 4 GB、ディスクは 1 ROI 当たり約 215 MB（うち統合 Parquet は 112 MB）。初回は別途モデルを取得 |

A100 と Apple シリコンでは、VLM と LLM の出力を所定の形式で読み取れました。報告の全数値が入力にあり、標高範囲と局所起伏を区別できていることも確認しました。T4 の fp16 動作は未確認です。Apple シリコンの試験では、読み込んだ 4B モデルを fp16 へ変換しても、NaN や文字化けなしで出力を読み取れました。この環境で初めから fp16 として読み込むと、transformers の重み変換が異常終了します。パイプラインでは bf16 で読み込みます。

六甲台では、標高タイル 13 枚、航空写真タイル 306 枚、Overpass への照会結果 4 件を `data/raw/_cache` に保存します。Overpass は利用頻度に制限があります。開発時には主サーバーが接続を拒否したため、ミラーも設定しています。

## ファイル構成

| パス                                            | 内容                                             |
| ----------------------------------------------- | ------------------------------------------------ |
| `configs/rokko.yaml`                            | 取得 URL、座標系、しきい値、モデル ID などの設定 |
| `src/rokko_geofusion/`                          | 処理本体                                         |
| `scripts/`                                      | 工程別の CLI と `run_pipeline.py`                |
| `notebooks/`                                    | `tools/build_notebook.py` で生成する Colab デモ  |
| `data/raw/`、`data/interim/`、`data/processed/` | 入力と中間生成物                                 |
| `outputs/<roi>/`                                | 図、指標、報告、ラスタ、点群                     |
| `tests/`                                        | 単体テストと空間整合性の検証                     |

出力先は対象範囲ごとに分かれます（六甲台では `outputs/rokkodai_34.72840_135.23480_r1000/`）。各成果物に付く `<name>.meta.json` で、座標系、出典、解像度、取得情報、処理条件、設定の識別値を確認できます。データと出力は Git の追跡対象外です。

## テストと開発

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m pytest -q -m "not network"
python -m pytest -q -m network
ruff check src scripts tests
```

座標の往復変換（誤差 1 mm 未満）、格子の整合、タイル計算、地形計算、値のサンプリングを検証します。HTTP エラーの分類、統合ルールの優先順位、メモリ不足時の縮小手順、AI への入力条件も確認します。ノートブックに処理ロジックを置かないこともテストで検証します。

開発時のルールは [CLAUDE.md](CLAUDE.md) を参照してください。座標系を明示し、大規模な点群は分割して読み込みます。生データは上書きせず、外部仕様は確認した値を使います。各マイルストーンの完了時にすべてのテストを通します。

## ライセンス

コードは [MIT ライセンス](LICENSE) です。標高と航空写真には国土地理院の利用規約、OpenStreetMap のデータには ODbL、モデルの重みには各モデルのライセンスが適用されます。派生データベースの `fusion_cells.parquet` には ODbL の継承条件が適用されます。`outputs/` の内容を再配布するときは、それぞれの条件を確認してください。
