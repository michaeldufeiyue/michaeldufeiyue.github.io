# AeroGeoSem 无人机超精细模型下载与离线配置指南

本项目已升级为 **高清超精细航测解译架构（v5）**：默认启用 **`z=18/19` 高清卫星瓦片（0.24–0.49 m/px）**、**LoveDA 三视角翻转 TTA + 距离变换分水岭拆楼**、**YOLO11l/x-OBB 细粒度 896 SAHI 旋转框检测**，并支持一键开启 **Ultralytics SAM 2.1 像素级建筑屋顶边缘精修**。

## 一、模型栈全景与算力选型

| 模型角色 | 模型 ID / 权重文件名 | 约占体积 | 适用场景与特点 | 推荐算力 |
| :--- | :--- | :--- | :--- | :--- |
| **航拍语义分割（必选）** | `wu-pr-gw/segformer-b2-finetuned-with-LoveDA` | ~110 MB | **LoveDA 0.3 m/px 中国城市航拍**：三视角 TTA + Hanning 中心加权滑窗 + 分水岭拆楼 + 连续道路轮廓 | CPU / 任意 GPU |
| **高空旋转框识别（轻量）** | `yolo11s-obb.pt` / `yolo11m-obb.pt` | ~20–42 MB | **DOTA 航空旋转框**：快速演示或纯 CPU 环境使用 | CPU / 4GB+ GPU |
| **高空旋转框识别（高精度默认）** | `yolo11l-obb.pt` | ~52 MB | **高精度推荐**：配合 512→896 细粒度 SAHI，兼顾速度与密集小车/桥梁/球场召回 | 6GB+ GPU（CPU 可跑） |
| **高空旋转框识别（旗舰超精）** | `yolo11x-obb.pt` | ~115 MB | **旗舰检测精度**：复杂高楼阴影与极小目标召回率最强 | 8GB+ GPU |
| **低空无人机实拍（按需）** | `RISEF/yolov11s-visdrone` (`best.pt`) | ~19 MB | **VisDrone2019 低空视角**：上传 50–150 m 实拍无人机正射图时选用 | CPU / 任意 GPU |
| **像素级屋顶边缘精修（可选）** | `sam2.1_s.pt` / `sam2.1_b.pt` / `sam2.1_l.pt` | ~77 / 162 / 449 MB | **Ultralytics 原生 SAM 2.1**：根据候选建筑框重新抠出像素级锐利屋顶轮廓（带 IoU 防漂移校验） | 推荐 8GB+ GPU（`l` 推荐 12GB+） |

## 二、安装依赖（确保升级 `ultralytics` 至支持 SAM 2.1 的最新版本）

```bash
pip install -U torch torchvision transformers ultralytics huggingface_hub pillow numpy opencv-python requests fastapi uvicorn python-multipart
```

## 三、启动全栈服务与三档精度推荐命令

### 1. 默认高精度全栈启动（推荐：`z=18` + `LoveDA TTA 分水岭` + `YOLO11l-OBB`）
启动后浏览器直接访问 `http://127.0.0.1:8008/`，顶部可切换 `z=17 / z=18 / z=19`，点击 **「🛠 工程台」** 可随时切换 `YOLO11s/m/l/x-OBB` 与勾选 **「✨ 开启 SAM 2.1 像素级建筑屋顶精修」**：

```bash
python3 hf_aerogeosem_pipeline.py --serve --port 8008 --hf-mirror
```

### 2. 启动时一次性预热全部超精细权重（含 SAM 2.1 Base）
```bash
python3 hf_aerogeosem_pipeline.py --serve --port 8008 --hf-mirror --preload all --yolo-size l --sam-refine --sam-model sam2.1_b.pt
```

### 3. 纯命令行离线生成 `z=19` 旗舰超精细数据包（用于一键部署 `github.io`）
```bash
# 旗舰配置：z=19 超清底图 (0.24 m/px) + LoveDA(TTA+分水岭) + YOLO11x-OBB + SAM 2.1 Base 屋顶精修
python3 hf_aerogeosem_pipeline.py \
  --preset cbd \
  --zoom 19 \
  --models all \
  --yolo-size x \
  --sam-refine \
  --sam-model sam2.1_b.pt \
  --hf-mirror \
  --output zhengdong_hf_pack.json
```

> 生成的 `zhengdong_hf_pack.json` 与 `index.html` 放入同一仓库目录推送即可直接部署到 `github.io`，访问者无需任何显卡或后端即可体验旗舰超精细分割效果。

## 四、提前手动下载权重（适合断点续传或内网迁移）

### Linux / macOS
```bash
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p ./data/models

# 1. LoveDA 航拍语义分割模型
huggingface-cli download wu-pr-gw/segformer-b2-finetuned-with-LoveDA

# 2. YOLO11l-OBB / YOLO11x-OBB 航拍旋转框权重（按需选下载）
python3 -c "from ultralytics import YOLO; YOLO('./data/models/yolo11l-obb.pt'); YOLO('./data/models/yolo11x-obb.pt')"

# 3. SAM 2.1 Base 像素级精修权重
python3 -c "from ultralytics import SAM; SAM('./data/models/sam2.1_b.pt')"

# 4. (可选) VisDrone 低空无人机密集识别权重
huggingface-cli download RISEF/yolov11s-visdrone best.pt --local-dir ./data/models/visdrone_yolo
```

### Windows (PowerShell)
```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"
New-Item -ItemType Directory -Force -Path .\data\models | Out-Null

huggingface-cli download wu-pr-gw/segformer-b2-finetuned-with-LoveDA
python -c "from ultralytics import YOLO; YOLO('./data/models/yolo11l-obb.pt')"
python -c "from ultralytics import SAM; SAM('./data/models/sam2.1_b.pt')"
huggingface-cli download RISEF/yolov11s-visdrone best.pt --local-dir .\data\models\visdrone_yolo
```

## 五、纯离线内网部署步骤

1. 在有网机器执行上方「第四节」命令，将以下两份目录整体拷贝至离线机器：
   * Hugging Face 缓存目录（默认 `~/.cache/huggingface` 或自定义 `HF_HOME`）；
   * 项目目录下的 `./data/models/`（包含 `yolo11l-obb.pt`、`sam2.1_b.pt` 等权重）。
2. 在离线机器启用 `HF_HUB_OFFLINE=1` 启动服务：

```bash
export HF_HUB_OFFLINE=1
python3 hf_aerogeosem_pipeline.py --serve --port 8008
```