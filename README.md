# MONAI Deploy Lab：Operator → Application → MAP

開源軟體課程作業：使用 **MONAI Deploy App SDK 3.5.0**（Holoscan 3.10.0），把訓練好的模型做成可部署的 Application，並打包成 MONAI Application Package (MAP)。

- 程式基準：官方 [monai-deploy-app-sdk](https://github.com/Project-MONAI/monai-deploy-app-sdk) tag `3.5.0`（commit `b37d094`）的範例
- 執行環境：Windows 11 筆電（**無 NVIDIA GPU**）→ WSL2 Ubuntu 26.04、Python 3.12.16 venv、Docker Desktop 29.9.3（WSL2 backend）
- 版本：`monai-deploy-app-sdk==3.5.0`、`holoscan-cu12==3.10.0`、`holoscan-cli==3.10.0`

## Repo 結構

| 路徑 | 內容 |
|---|---|
| `apps/simple_imaging_app/` | Lab 1：官方範例＋修改（`clip_operator.py` 為新增的 Operator） |
| `apps/mednist_classifier_monaideploy/` | Lab 2 / 進階：官方 MedNIST 分類 app（打包 MAP 用） |
| `apps/mednist_4ops/` | Lab 2 CP4：重構成四個 Operator 的版本 |
| `docker/Dockerfile.holoscan310` | Lab 3：修正 MAP 內 holoscan 版本漂移的 overlay |
| `logs/` | 每個 Checkpoint 的執行紀錄與比對結果（`logs/build/` 為打包 log 節錄） |
| `screenshots/` | 輸入影像與輸出結果圖 |
| `diagrams/` | 資料流圖（port mapping） |

模型檔 `classifier.zip`（來自官方 `mednist_classifier_data.zip`）沒有放進 repo，SHA-256 記錄在 `logs/model_checksum.txt`。

## 環境準備（slide 7、9）

```bash
uv venv --python 3.12 ~/mlops-lab3/.venv && source ~/mlops-lab3/.venv/bin/activate
uv pip install "monai-deploy-app-sdk==3.5.0" "holoscan-cu12==3.10.0" "holoscan-cli==3.10.0" \
    "setuptools<81" nvidia-cuda-runtime-cu12 scikit-image
# 沒有 GPU：讓 holoscan 找到 libcudart.so.12，並依建議調高 stack
export LD_LIBRARY_PATH=$(python -c "import nvidia.cuda_runtime,os;print(os.path.join(list(nvidia.cuda_runtime.__path__)[0],'lib'))"):$LD_LIBRARY_PATH
ulimit -s 32768
```
紀錄：`logs/env_check.txt`（`nvidia-smi` 不存在、`pip check` 正常）。

## Lab 1｜Simple Imaging App（slide 17–20）

| Checkpoint | 指令 / 內容 | 證據 |
|---|---|---|
| CP1 原始 app | `HOLOSCAN_INPUT_PATH=$APP/input HOLOSCAN_OUTPUT_PATH=./out_lab1 python $APP/app.py` | `logs/cp1_run.log`、`screenshots/cp1_final_output.png` |
| CP2 修改＋擴充 | Median kernel 改為 5×5；新增 `IntensityClipOperator`（2%–98% 百分位截斷並 rescale） | commit「Lab 1: …」的 diff、`logs/cp2_run.log`、`screenshots/cp2_final_output_modified.png` |

流程：`Sobel → Median(5×5) → IntensityClip → Gaussian`（`diagrams/lab1_dataflow.png`）

| Baseline | Modified |
|---|---|
| ![](screenshots/cp1_final_output.png) | ![](screenshots/cp2_final_output_modified.png) |

## Lab 2｜MedNIST 分類（slide 21–25）

- **CP3** 本地推論：`python apps/mednist_classifier_monaideploy/mednist_classifier_monaideploy.py` → `"AbdomenCT"`（`logs/cp3_run.log`、`logs/cp3_output.json`）
- **CP4** 四個 Operator：`Loader → Inference → ConfidenceCheck → ResultWriter`（`apps/mednist_4ops/app.py`、`diagrams/lab2_4ops_dataflow.png`）。輸出 JSON 依 slide 24 的 schema，包含 `confidence`、`review_required`、`model_version`、`model_sha256`、`inference_time_ms`。

| `CONFIDENCE_THRESHOLD` | confidence | review_required | 證據 |
|---|---|---|---|
| 0.9（預設） | 0.1937 | true | `logs/cp4_output.json` |
| 0.999999 | 0.1937 | true | `logs/cp4_output_review.json` |
| 0.15 | 0.1937 | false | `logs/cp4_output_th015.json` |

模型對這張圖的分數接近平均（AbdomenCT 0.1937、Hand 0.1919），正好說明 ConfidenceCheck 與人工複核的用途。

## Lab 3｜打包 MAP（slide 26–30）

```bash
APP=apps/simple_imaging_app
monai-deploy package "$APP" -c "$APP/app.yaml" -t simple_app:1.0 --platform x86_64 --cuda 12 -l DEBUG
TAG=simple_app-x64-workstation-dgpu-linux-amd64:1.0
docker run --rm "$TAG" show                                   # manifest
monai-deploy run "$TAG" -i "$APP/input" -o ./out_map          # 沒有 GPU → 失敗（需要 nvidia-ctk）
docker run --rm -v "$PWD/$APP/input:/var/holoscan/input" \
                -v "$PWD/out_map:/var/holoscan/output" "$TAG" # 在 CPU 上執行
```

| Checkpoint | 結果 | 證據 |
|---|---|---|
| CP5 建立 MAP | `simple_app-x64-workstation-dgpu-linux-amd64:1.0`（7.38 GB） | `logs/cp5_images.txt`、`logs/build/cp5_package_tail.log` |
| CP6 manifest | sdk monai-deploy 3.5.0、input/output、gpu: 1 | `logs/cp6_show.log` |
| CP6 `monai-deploy run` | 失敗：`"nvidia-ctk" not installed` | `logs/cp6_monai_deploy_run.log` |
| CP6 local vs MAP | `final_output.png` SHA-256 相同，max abs diff = 0 | `logs/cp6_docker_run.log`、`logs/cp6_compare.txt` |

### 發現的問題：MAP 內的版本漂移
SDK 3.5.0 沒有固定 holoscan 版本，打包時 image 內被裝成 `holoscan-cu12 4.6.0`（`logs/cp5_versions.txt`）。在 requirements 固定版本會讓打包時的 pip 失敗（`logs/build/cp5_package_try3_pip_error_tail.log`、`..._try4_pip_conflict_tail.log`），因此改用 `docker/Dockerfile.holoscan310` 在 MAP 上疊一層換回 3.10.0：

```bash
docker build -f docker/Dockerfile.holoscan310 --build-arg BASE=$TAG -t $TAG-holoscan3.10 .
```
換版後輸出仍與本機逐像素相同（`logs/cp6_overlay_compare.log`）。

## 進階｜MedNIST 打包成 MAP（slide 31）

```bash
APP=apps/mednist_classifier_monaideploy
monai-deploy package "$APP/mednist_classifier_monaideploy.py" -c "$APP/app.yaml" -t mednist_app:1.0 \
  --models ./mednist_model/classifier.zip --platform x86_64 --cuda 12 -l DEBUG
```
- 使用 holoscan 4.6.0 執行時失敗：`No module named 'holoscan.graphs'`（`logs/adv_docker_run_holoscan4.6_error.log`）
- 套用同一個 overlay 換回 3.10.0 後成功：`"AbdomenCT"`，與本機 CP3 相同；MAP 內模型 SHA-256 與本機一致（`logs/adv_compare.txt`）

## 故障定位摘要（slide 32）

| 症狀 | 原因 | 修正 |
|---|---|---|
| pip 拒絕安裝 SDK | Ubuntu 26.04 只有 Python 3.14（SDK 需 <3.14） | uv 建立 Python 3.12 venv |
| `libcudart.so.12` not found | 無 GPU／CUDA | `nvidia-cuda-runtime-cu12` + `LD_LIBRARY_PATH` |
| `No module named pkg_resources` | setuptools ≥ 81 | `setuptools<81` |
| package 預設 CUDA 13 | holoscan-cli 預設 `--cuda 13` | `--cuda 12` |
| `monai-deploy run` 失敗 | 需要 nvidia-ctk 與 GPU | `docker run` 掛載 `/var/holoscan/input`、`/var/holoscan/output` |
| MedNIST MAP `holoscan.graphs` 錯誤 | image 內 holoscan 漂移到 4.6.0 | `Dockerfile.holoscan310` overlay |

> 教學用影像類型分類模型，非疾病診斷模型。
