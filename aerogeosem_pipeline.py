#!/usr/bin/env python3
"""
AeroGeoSem Full-Stack Backend — 郑州市郑东新区无人机专用模型(LoveDA + YOLO11)航测全栈服务
==========================================================================================
全栈工程特性：
  1. 一体化服务：启动 --serve 后自动托管同目录 index.html，浏览器直接访问 http://127.0.0.1:8008/
     即可使用全部前后端功能，零跨域/file:// 限制；
  2. 无人机与航拍专用视觉模型栈（总权重仅 ~150 MB，告别地面街景域偏移）：
     - 航拍语义分割：Hugging Face `wu-pr-gw/segformer-b2-finetuned-with-LoveDA`
       专为中国城市高分遥感/航拍影像微调，直接分割建筑、道路、水体、林地、农田、广场；
     - 高空/正射旋转框识别：Ultralytics `yolo11s-obb.pt` (DOTA-v1.0)
       结合 SAHI 切片与多尺度推理，直接输出 4 角点旋转多边形（车辆、桥梁、环岛、球场、泳池等）；
     - 低空无人机实拍识别：Hugging Face `RISEF/yolov11s-visdrone` (VisDrone2019)
       专为 50–150m 低空实拍航片中的密集小汽车、货车、公交、非机动车与行人优化；
  3. 异步任务队列 + 实时进度查询 + 双层磁盘缓存（./data/tile_cache/ 与 ./data/packs/）；
  4. 真实航片上传 & GitHub Pages 一键打包导出 (./dist/)。

依赖安装：
  pip install torch torchvision transformers ultralytics huggingface_hub pillow numpy opencv-python requests fastapi uvicorn python-multipart

启动方式：
  # 方式 1：启动完整前后端服务（推荐，自动启用国内 HF 镜像）
  python3 hf_aerogeosem_pipeline.py --serve --port 8008 --hf-mirror

  # 方式 2：纯命令行离线生成郑东新区数据包
  python3 hf_aerogeosem_pipeline.py --preset cbd --hf-mirror --output zhengdong_hf_pack.json
"""

import argparse
import base64
import io
import json
import math
import os
import shutil
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# 必须在导入 transformers / huggingface_hub 之前设置镜像环境变量
if "--hf-mirror" in sys.argv:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import cv2
import numpy as np
import requests
from PIL import Image

try:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import (
        AutoImageProcessor,
        SegformerForSemanticSegmentation,
        SegformerImageProcessor,
    )
    from ultralytics import YOLO
    try:
        from ultralytics import SAM
    except ImportError:
        SAM = None
except ImportError as exc:
    print(
        f"[错误] 缺少深度学习或 YOLO 依赖: {exc}\n"
        "请先安装依赖:\n"
        "  pip install torch torchvision transformers ultralytics huggingface_hub pillow numpy opencv-python requests fastapi uvicorn python-multipart"
    )
    sys.exit(1)

# 模块顶层导入 FastAPI 与 Pydantic 模型，确保路由注解与请求体校验正常解析（避免 422）
try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import FileResponse, HTMLResponse, Response
    from pydantic import BaseModel
    import uvicorn

    HAS_FASTAPI = True

    class InferReq(BaseModel):
        lat: float = 34.7735
        lon: float = 113.7220
        zoom: int = 18
        zone_name: str = "郑东新区测区"
        mode: str = "all"
        use_osm: bool = True
        yolo_size: str = "l"
        use_tta: bool = True
        use_sam_refine: bool = False
        sam_model: str = "sam2.1_b.pt"

    class ExportReq(BaseModel):
        pack_id: Optional[str] = None

except ImportError as _fastapi_exc:
    HAS_FASTAPI = False
    _FASTAPI_IMPORT_ERR = _fastapi_exc

# ==============================================================================
# 1. 工程路径与全局常量配置
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
TILE_CACHE_DIR = DATA_DIR / "tile_cache"
MODELS_DIR = DATA_DIR / "models"
PACKS_DIR = DATA_DIR / "packs"
UPLOADS_DIR = DATA_DIR / "uploads"
DIST_DIR = BASE_DIR / "dist"
MANIFEST_FILE = PACKS_DIR / "manifest.json"

for _d in (DATA_DIR, TILE_CACHE_DIR, MODELS_DIR, PACKS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CANVAS_SIZE = 1280  # 5x5 瓦片 * 256px
GRID_RES = 320      # 320x320 DSM 高程与地形网格

PRESETS: Dict[str, Dict[str, Any]] = {
    "cbd":          {"name": "郑东新区 CBD 如意湖核心区", "lat": 34.7735, "lon": 113.7220, "zoom": 18},
    "east_station": {"name": "郑东新区 郑州东站枢纽区",   "lat": 34.7590, "lon": 113.7785, "zoom": 18},
    "longzihu":     {"name": "郑东新区 龙子湖智慧岛",     "lat": 34.7965, "lon": 113.8025, "zoom": 18},
}

# YOLO11-OBB 规格映射（支持前端工程台动态切换，无需重启后端）
YOLO_OBB_SIZE_MAP: Dict[str, str] = {
    "s": "yolo11s-obb.pt",
    "m": "yolo11m-obb.pt",
    "l": "yolo11l-obb.pt",
    "x": "yolo11x-obb.pt",
}

# LoveDA (7 类遥感/航拍地物) 兜底类别索引（运行时优先动态读取模型 config.id2label）
LOVEDA_FALLBACK_IDS: Dict[str, List[int]] = {
    "building":   [2],       # Building
    "road":       [3],       # Road
    "water":      [4],       # Water
    "parking":    [5],       # Barren (硬质空地/广场)
    "vegetation": [6, 7],    # Forest, Agricultural
}

# DOTA-v1.0 (YOLO11-OBB 15 类航空旋转框) -> AeroGeoSem 地物类别、中文名与估算高度
DOTA_OBB_MAP: Dict[str, Tuple[str, str, float]] = {
    "small vehicle":      ("vehicle",  "航拍小汽车(OBB)",  1.7),
    "large vehicle":      ("vehicle",  "大型货车/客车(OBB)", 3.2),
    "plane":              ("vehicle",  "航空器(OBB)",       8.0),
    "helicopter":         ("vehicle",  "直升机(OBB)",       4.5),
    "ship":               ("vehicle",  "水域船舶(OBB)",     3.5),
    "bridge":             ("road",     "城市桥梁(OBB)",     5.5),
    "roundabout":         ("road",     "道路环岛(OBB)",     0.2),
    "storage tank":       ("building", "工业储罐设施(OBB)", 14.0),
    "harbor":             ("building", "码头构筑物(OBB)",   3.0),
    "tennis court":       ("parking",  "网球场地(OBB)",     0.3),
    "basketball court":   ("parking",  "篮球场地(OBB)",     0.3),
    "baseball diamond":   ("parking",  "棒球场地(OBB)",     0.3),
    "ground track field": ("parking",  "田径运动场(OBB)",   0.3),
    "soccer ball field":  ("parking",  "足球场地(OBB)",     0.3),
    "swimming pool":      ("water",    "泳池/景观水池(OBB)", -1.2),
}

# VisDrone2019 (低空无人机 10 类密集小目标) -> AeroGeoSem 地物类别、中文名与估算高度
VISDRONE_MAP: Dict[str, Tuple[str, str, float]] = {
    "car":             ("vehicle", "无人机检测小汽车",  1.6),
    "van":             ("vehicle", "无人机检测面包车",  2.0),
    "truck":           ("vehicle", "无人机检测货车",    3.2),
    "bus":             ("vehicle", "无人机检测公交车",  3.3),
    "motor":           ("vehicle", "无人机检测摩托车",  1.3),
    "bicycle":         ("vehicle", "无人机检测非机动车", 1.2),
    "tricycle":        ("vehicle", "无人机检测三轮车",  1.5),
    "awning-tricycle": ("vehicle", "无人机检测篷三轮",  1.7),
    "pedestrian":      ("vehicle", "无人机检测行人",    1.7),
    "people":          ("vehicle", "无人机检测人群目标", 1.7),
}

ProgressCallback = Callable[[str, int, str], None]


# ==============================================================================
# 2. 亚像素级 Web Mercator 地理引擎（与前端 index.html 数学公式严格一致）
# ==============================================================================
class GeoEngine:
    """精确 Web Mercator 投影与 1280x1280 画布像素坐标互转。"""

    def __init__(self, lat: float, lon: float, zoom: int = 17, grid_size: int = 5) -> None:
        self.req_lat = float(lat)
        self.req_lon = float(lon)
        self.zoom = int(zoom)
        self.grid_size = int(grid_size)
        self.half_grid = self.grid_size // 2

        self.center_tx = int(math.floor(self.lon_to_world_px(lon, self.zoom) / 256.0))
        self.center_ty = int(math.floor(self.lat_to_world_px(lat, self.zoom) / 256.0))
        self.min_tx = self.center_tx - self.half_grid
        self.min_ty = self.center_ty - self.half_grid
        self.origin_px_x = self.min_tx * 256.0
        self.origin_px_y = self.min_ty * 256.0

        self.west_lon = self.world_px_to_lon(self.origin_px_x, self.zoom)
        self.east_lon = self.world_px_to_lon(self.origin_px_x + CANVAS_SIZE, self.zoom)
        self.north_lat = self.world_px_to_lat(self.origin_px_y, self.zoom)
        self.south_lat = self.world_px_to_lat(self.origin_px_y + CANVAS_SIZE, self.zoom)

        self.origin_lat = (self.north_lat + self.south_lat) * 0.5
        self.origin_lon = (self.west_lon + self.east_lon) * 0.5

        rad = math.radians(self.origin_lat)
        self.meters_per_px = (156543.03392 * math.cos(rad)) / (2 ** self.zoom)
        self.span_meters = self.meters_per_px * CANVAS_SIZE

    @staticmethod
    def lon_to_world_px(lon: float, z: int) -> float:
        return ((lon + 180.0) / 360.0) * 256.0 * (2 ** z)

    @staticmethod
    def lat_to_world_px(lat: float, z: int) -> float:
        clamped = max(-85.05112878, min(85.05112878, lat))
        s = math.sin(math.radians(clamped))
        y = 0.5 - math.log((1.0 + s) / (1.0 - s)) / (4.0 * math.pi)
        return y * 256.0 * (2 ** z)

    @staticmethod
    def world_px_to_lon(px: float, z: int) -> float:
        return (px / (256.0 * (2 ** z))) * 360.0 - 180.0

    @staticmethod
    def world_px_to_lat(py: float, z: int) -> float:
        n = math.pi - (2.0 * math.pi * py) / (256.0 * (2 ** z))
        return math.degrees(math.atan(0.5 * (math.exp(n) - math.exp(-n))))

    def wgs84_to_px(self, lat: float, lon: float) -> Tuple[float, float]:
        return (
            self.lon_to_world_px(lon, self.zoom) - self.origin_px_x,
            self.lat_to_world_px(lat, self.zoom) - self.origin_px_y,
        )

    def px_to_wgs84(self, px: float, py: float) -> Tuple[float, float]:
        lat = self.world_px_to_lat(self.origin_px_y + py, self.zoom)
        lon = self.world_px_to_lon(self.origin_px_x + px, self.zoom)
        return lat, lon

    def polygon_area_m2(self, poly: List[Dict[str, float]]) -> float:
        if len(poly) < 3:
            return 0.0
        pts = np.array([[p["x"], p["y"]] for p in poly], dtype=np.float64)
        x, y = pts[:, 0], pts[:, 1]
        area_px = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
        return area_px * (self.meters_per_px ** 2)


# ==============================================================================
# 3. 带磁盘缓存的地理底图、AWS DEM 与服务端 OSM 数据拉取器
# ==============================================================================
class GeoDataFetcher:
    """支持本地磁盘缓存的 Esri 卫星瓦片、AWS Terrarium DEM 与 OSM Overpass 拉取器。"""

    def __init__(self, proxy: Optional[str] = None, tile_url: Optional[str] = None) -> None:
        self.proxy = proxy
        self.tile_url = tile_url or (
            "https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}"
        )

    def _new_session(self) -> requests.Session:
        sess = requests.Session()
        sess.headers.update({"User-Agent": "AeroGeoSem-FullStack/3.0"})
        if self.proxy:
            sess.proxies = {"http": self.proxy, "https": self.proxy}
        return sess

    def fetch_orthophoto(
        self, geo: GeoEngine, local_image: Optional[str] = None, cb: Optional[ProgressCallback] = None
    ) -> Image.Image:
        """获取 1280x1280 正射底图（支持本地航拍实图或带缓存的 Esri 卫星瓦片）。"""
        if local_image:
            if cb:
                cb("esri", 50, f"加载本地正射航片: {Path(local_image).name}")
            img = Image.open(local_image).convert("RGB")
            resized = img.resize((CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.LANCZOS)
            if cb:
                cb("esri", 100, "本地正射影像加载完成")
            return resized

        total = geo.grid_size * geo.grid_size
        canvas = Image.new("RGB", (CANVAS_SIZE, CANVAS_SIZE), (20, 30, 46))
        loaded = 0
        done = 0

        def _fetch_tile(dx: int, dy: int) -> Tuple[int, int, Optional[Image.Image]]:
            tx, ty = geo.min_tx + dx, geo.min_ty + dy
            cache_file = TILE_CACHE_DIR / f"esri_{geo.zoom}_{tx}_{ty}.jpg"
            if cache_file.exists():
                try:
                    return dx, dy, Image.open(cache_file).convert("RGB")
                except Exception:
                    cache_file.unlink(missing_ok=True)

            url = self.tile_url.format(z=geo.zoom, y=ty, x=tx)
            sess = self._new_session()
            try:
                resp = sess.get(url, timeout=12)
                if resp.status_code == 200 and len(resp.content) > 500:
                    cache_file.write_bytes(resp.content)
                    return dx, dy, Image.open(io.BytesIO(resp.content)).convert("RGB")
            except Exception:
                pass
            return dx, dy, None

        if cb:
            cb("esri", 5, f"拉取 {geo.grid_size}×{geo.grid_size} 高清卫星正射瓦片 (含本地缓存)...")

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [
                pool.submit(_fetch_tile, dx, dy)
                for dy in range(geo.grid_size)
                for dx in range(geo.grid_size)
            ]
            for fut in as_completed(futs):
                dx, dy, tile = fut.result()
                done += 1
                if tile is not None:
                    canvas.paste(tile.resize((256, 256)), (dx * 256, dy * 256))
                    loaded += 1
                if cb:
                    cb("esri", int((done / total) * 100), f"卫星瓦片拼接中 ({done}/{total})")

        if loaded == 0:
            raise RuntimeError(
                "卫星瓦片全部下载失败！请检查网络连通性，或通过 --proxy 指定代理，"
                "或在前端『上传航片』中直接传入本地正射图。"
            )
        return canvas

    def fetch_terrarium_dem(
        self, geo: GeoEngine, cb: Optional[ProgressCallback] = None
    ) -> Tuple[np.ndarray, float, bool]:
        """拉取 AWS Terrarium DEM (z=14) 并插值到 320x320 裸地高程数组。"""
        dem_z = 14
        min_px = geo.lon_to_world_px(geo.west_lon, dem_z)
        max_px = geo.lon_to_world_px(geo.east_lon, dem_z)
        min_py = geo.lat_to_world_px(geo.north_lat, dem_z)
        max_py = geo.lat_to_world_px(geo.south_lat, dem_z)

        tx0, tx1 = int(math.floor(min_px / 256.0)), int(math.floor(max_px / 256.0))
        ty0, ty1 = int(math.floor(min_py / 256.0)), int(math.floor(max_py / 256.0))
        tiles_w = (tx1 - tx0 + 1) * 256
        tiles_h = (ty1 - ty0 + 1) * 256
        dem_img = Image.new("RGB", (tiles_w, tiles_h))

        total = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        loaded = 0
        done = 0
        sess = self._new_session()

        if cb:
            cb("dem", 10, "正在获取 AWS Terrarium 真实地形高程 DEM...")

        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                cache_file = TILE_CACHE_DIR / f"dem_{dem_z}_{tx}_{ty}.png"
                tile: Optional[Image.Image] = None
                if cache_file.exists():
                    try:
                        tile = Image.open(cache_file).convert("RGB")
                    except Exception:
                        cache_file.unlink(missing_ok=True)
                if tile is None:
                    url = f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{dem_z}/{tx}/{ty}.png"
                    try:
                        resp = sess.get(url, timeout=10)
                        if resp.status_code == 200 and len(resp.content) > 200:
                            cache_file.write_bytes(resp.content)
                            tile = Image.open(io.BytesIO(resp.content)).convert("RGB")
                    except Exception:
                        pass
                if tile is not None:
                    dem_img.paste(tile, ((tx - tx0) * 256, (ty - ty0) * 256))
                    loaded += 1
                done += 1
                if cb:
                    cb("dem", int((done / max(1, total)) * 90), f"解析高程瓦片 ({done}/{total})")

        if loaded > 0:
            arr = np.asarray(dem_img, dtype=np.float32)
            elev_map = (arr[:, :, 0] * 256.0 + arr[:, :, 1] + arr[:, :, 2] / 256.0) - 32768.0
            bare_earth = np.zeros((GRID_RES, GRID_RES), dtype=np.float32)

            for gy in range(GRID_RES):
                py_c = (gy + 0.5) * (CANVAS_SIZE / GRID_RES)
                lat = geo.world_px_to_lat(geo.origin_px_y + py_c, geo.zoom)
                iy = int(np.clip(geo.lat_to_world_px(lat, dem_z) - ty0 * 256.0, 0, tiles_h - 1))
                for gx in range(GRID_RES):
                    px_c = (gx + 0.5) * (CANVAS_SIZE / GRID_RES)
                    lon = geo.world_px_to_lon(geo.origin_px_x + px_c, geo.zoom)
                    ix = int(np.clip(geo.lon_to_world_px(lon, dem_z) - tx0 * 256.0, 0, tiles_w - 1))
                    val = float(elev_map[iy, ix])
                    bare_earth[gy, gx] = val if (-100.0 < val < 6000.0) else 92.0

            base_elev = float(np.mean(bare_earth))
            if cb:
                cb("dem", 100, f"AWS DEM 就绪 (基准海拔 {base_elev:.1f}m)")
            return bare_earth, base_elev, True

        yy, xx = np.mgrid[0:GRID_RES, 0:GRID_RES].astype(np.float32) / GRID_RES
        bare_earth = 92.0 + np.sin(xx * 3.1) * 1.1 + np.cos(yy * 2.7) * 0.9
        if cb:
            cb("dem", 100, "使用郑东新区平原基准高程 (92.0m)")
        return bare_earth.astype(np.float32), 92.0, False

    def fetch_osm_elements(self, geo: GeoEngine) -> List[Dict[str, Any]]:
        """服务端拉取 OSM 建筑/路网/水体/绿地（带本地磁盘缓存，无浏览器 CORS 问题）。"""
        key = f"osm_{geo.zoom}_{geo.center_tx}_{geo.center_ty}.json"
        cache_file = TILE_CACHE_DIR / key
        if cache_file.exists():
            try:
                data = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    return data
            except Exception:
                cache_file.unlink(missing_ok=True)

        s, w = f"{geo.south_lat:.6f}", f"{geo.west_lon:.6f}"
        n, e = f"{geo.north_lat:.6f}", f"{geo.east_lon:.6f}"
        q = (
            f"[out:json][timeout:12];("
            f'way["building"]({s},{w},{n},{e});'
            f'way["natural"="water"]({s},{w},{n},{e});'
            f'way["water"]({s},{w},{n},{e});'
            f'way["highway"~"motorway|trunk|primary|secondary|tertiary|unclassified|residential|living_street|service|trunk_link|primary_link|secondary_link"]({s},{w},{n},{e});'
            f'way["leisure"~"park|garden|pitch"]({s},{w},{n},{e});'
            f'way["landuse"~"grass|forest|meadow"]({s},{w},{n},{e});'
            f'way["amenity"="parking"]({s},{w},{n},{e});'
            f");out geom;"
        )
        mirrors = [
            "https://overpass-api.de/api/interpreter",
            "https://overpass.kumi.systems/api/interpreter",
        ]
        sess = self._new_session()
        for url in mirrors:
            try:
                resp = sess.post(url, data={"data": q}, timeout=12)
                if resp.status_code == 200:
                    payload = resp.json()
                    elems = payload.get("elements", [])
                    if isinstance(elems, list) and len(elems) > 0:
                        cache_file.write_text(json.dumps(elems, ensure_ascii=False), encoding="utf-8")
                        return elems
            except Exception:
                continue
        return []


# ==============================================================================
# 4. OSM 道路裁剪分段与屋顶 Sobel 视觉吸附辅助工具
# ==============================================================================
def _clip_and_segment_polyline(pts: List[Tuple[float, float]], max_seg_len: float = 120.0) -> List[List[Tuple[float, float]]]:
    """Liang-Barsky 线段裁剪至 [4, 1276] 画布内并分段切片，确保长城市道路逐段完整识别。"""
    min_b, max_b = 4.0, CANVAS_SIZE - 4.0

    def clip_seg(p0: Tuple[float, float], p1: Tuple[float, float]) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        t0, t1 = 0.0, 1.0
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        for p, q in [(-dx, p0[0] - min_b), (dx, max_b - p0[0]), (-dy, p0[1] - min_b), (dy, max_b - p0[1])]:
            if abs(p) < 1e-8:
                if q < 0:
                    return None
            else:
                r = q / p
                if p < 0:
                    if r > t1:
                        return None
                    if r > t0:
                        t0 = r
                else:
                    if r < t0:
                        return None
                    if r < t1:
                        t1 = r
        return ((p0[0] + t0 * dx, p0[1] + t0 * dy), (p0[0] + t1 * dx, p0[1] + t1 * dy))

    runs: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    for i in range(len(pts) - 1):
        c = clip_seg(pts[i], pts[i + 1])
        if c is None:
            if len(cur) >= 2:
                runs.append(cur)
            cur = []
            continue
        if not cur:
            cur = [c[0], c[1]]
        else:
            if math.hypot(cur[-1][0] - c[0][0], cur[-1][1] - c[0][1]) < 1.5:
                cur.append(c[1])
            else:
                if len(cur) >= 2:
                    runs.append(cur)
                cur = [c[0], c[1]]
    if len(cur) >= 2:
        runs.append(cur)

    segs: List[List[Tuple[float, float]]] = []
    for run in runs:
        acc = [run[0]]
        acc_len = 0.0
        for i in range(1, len(run)):
            prev = acc[-1]
            target = run[i]
            seg_len = math.hypot(target[0] - prev[0], target[1] - prev[1])
            while acc_len + seg_len >= max_seg_len and seg_len > 1e-3:
                k = (max_seg_len - acc_len) / seg_len
                mid = (prev[0] + (target[0] - prev[0]) * k, prev[1] + (target[1] - prev[1]) * k)
                acc.append(mid)
                segs.append(acc)
                acc = [mid]
                acc_len = 0.0
                prev = mid
                seg_len = math.hypot(target[0] - prev[0], target[1] - prev[1])
            if seg_len > 1e-3:
                acc.append(target)
                acc_len += seg_len
        if len(acc) >= 2 and acc_len >= 16.0:
            segs.append(acc)
    return segs


def _polyline_to_polygon(pts: List[Tuple[float, float]], half_w: float) -> List[Dict[str, float]]:
    left, right = [], []
    n = len(pts)
    for i in range(n):
        p0 = pts[max(0, i - 1)]
        p1 = pts[min(n - 1, i + 1)]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / length * half_w, dx / length * half_w
        left.append({"x": round(pts[i][0] + nx, 1), "y": round(pts[i][1] + ny, 1)})
        right.insert(0, {"x": round(pts[i][0] - nx, 1), "y": round(pts[i][1] - ny, 1)})
    return left + right


def _snap_poly_to_sobel(poly: List[Dict[str, float]], grad_mag: np.ndarray) -> List[Dict[str, float]]:
    """对 OSM 建筑多边形在 ±6px 窗口内做 Sobel 屋顶梯度边缘吸附，消除卫星投影偏移。"""
    H, W = grad_mag.shape
    samples: List[Tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        samples.append((a["x"], a["y"]))
        samples.append(((a["x"] + b["x"]) * 0.5, (a["y"] + b["y"]) * 0.5))

    best_dx, best_dy, best_score = 0, 0, -1.0
    for dy in range(-6, 7, 2):
        for dx in range(-6, 7, 2):
            score = 0.0
            for sx, sy in samples:
                ix = int(round(sx + dx))
                iy = int(round(sy + dy))
                if 0 <= ix < W and 0 <= iy < H:
                    score += float(grad_mag[iy, ix])
            if dx == 0 and dy == 0:
                score *= 1.05
            if score > best_score:
                best_score, best_dx, best_dy = score, dx, dy

    if best_dx == 0 and best_dy == 0:
        return poly
    return [{"x": round(p["x"] + best_dx, 1), "y": round(p["y"] + best_dy, 1)} for p in poly]


# ==============================================================================
# 5. 无人机/航拍专用感知引擎（LoveDA SegFormer + YOLO11-OBB + YOLO11-VisDrone）
# ==============================================================================
class AerialPerceptionEngine:
    """
    专为无人机与高空正射影像设计的超精细感知引擎：
      1. 航拍语义分割：wu-pr-gw/segformer-b2-finetuned-with-LoveDA（中心加权滑窗 + TTA + 分水岭拆楼）；
      2. 高空旋转框识别：Ultralytics yolo11s/m/l/x-obb.pt（DOTA 航空旋转框，多尺度细粒度 SAHI）；
      3. 低空实拍识别：RISEF/yolov11s-visdrone（VisDrone2019 低空无人机密集小目标）；
      4. 像素级边缘精修（可选）：Ultralytics SAM 2.1（sam2.1_b.pt）对建筑屋顶做像素级锐利轮廓重提取。
    """

    def __init__(
        self,
        seg_model_id: str = "wu-pr-gw/segformer-b2-finetuned-with-LoveDA",
        yolo_obb_weights: str = "yolo11l-obb.pt",
        yolo_visdrone_repo: str = "RISEF/yolov11s-visdrone",
        yolo_visdrone_file: str = "best.pt",
        sam_weights: str = "sam2.1_b.pt",
        device: Optional[str] = None,
    ) -> None:
        self.seg_model_id = seg_model_id
        self.yolo_obb_weights = yolo_obb_weights
        self.yolo_visdrone_repo = yolo_visdrone_repo
        self.yolo_visdrone_file = yolo_visdrone_file
        self.sam_weights = sam_weights

        if device:
            self.device = device
        elif torch.cuda.is_available():
            self.device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        self._lock = threading.Lock()
        self.seg_processor = None
        self.seg_model = None
        self.seg_class_map: Dict[str, List[int]] = dict(LOVEDA_FALLBACK_IDS)

        self.yolo_obb_cache: Dict[str, YOLO] = {}
        self.yolo_visdrone_model: Optional[YOLO] = None
        self.sam_cache: Dict[str, Any] = {}

    @staticmethod
    def normalize_mode(mode: str) -> str:
        """统一模式名称并兼容旧前端参数。"""
        alias = {
            "fast": "loveda",
            "segformer": "loveda",
            "dino_sam": "yolo_obb",
        }
        return alias.get(mode, mode)

    def resolve_yolo_obb_weight(self, yolo_size: Optional[str] = None) -> str:
        """根据前端传入规格 (s/m/l/x) 或命令行自定义路径确定 YOLO11-OBB 权重文件。"""
        if yolo_size and yolo_size.lower() in YOLO_OBB_SIZE_MAP:
            # 若用户通过 --yolo-obb 显式传入了本地自定义 .pt 文件且未切换规格，优先保留本地路径
            custom_p = Path(self.yolo_obb_weights)
            if custom_p.is_file() and custom_p.name not in YOLO_OBB_SIZE_MAP.values():
                return str(custom_p)
            return YOLO_OBB_SIZE_MAP[yolo_size.lower()]
        return self.yolo_obb_weights

    def loaded_models_summary(self) -> List[str]:
        out = []
        if self.seg_model is not None:
            out.append("SegFormer-LoveDA")
        for w_name in self.yolo_obb_cache:
            out.append(Path(w_name).stem)
        if self.yolo_visdrone_model is not None:
            out.append("YOLOv11s-VisDrone")
        for s_name in self.sam_cache:
            out.append(Path(s_name).stem)
        return out

    @staticmethod
    def _build_seg_class_map(id2label: Dict[Any, str]) -> Dict[str, List[int]]:
        """根据模型 config.id2label 动态构建航拍类别索引映射，兼容 LoveDA / UAVid 等数据集。"""
        if not id2label:
            return dict(LOVEDA_FALLBACK_IDS)

        cmap: Dict[str, List[int]] = {
            "building": [], "road": [], "water": [], "parking": [], "vegetation": []
        }
        for raw_k, raw_v in id2label.items():
            try:
                cid = int(raw_k)
            except Exception:
                continue
            lbl = str(raw_v).lower().strip()
            if any(k in lbl for k in ("building", "roof", "house")):
                cmap["building"].append(cid)
            elif any(k in lbl for k in ("road", "street", "highway", "bridge")):
                cmap["road"].append(cid)
            elif any(k in lbl for k in ("water", "river", "lake", "pond")):
                cmap["water"].append(cid)
            elif any(k in lbl for k in ("barren", "square", "parking", "bare", "impervious")):
                cmap["parking"].append(cid)
            elif any(k in lbl for k in ("forest", "tree", "veg", "grass", "agricult", "farmland", "plant")):
                cmap["vegetation"].append(cid)

        # 若动态匹配未能解析出核心建筑/道路类别，则安全回退到 LoveDA 默认索引
        if not cmap["building"] and not cmap["road"]:
            return dict(LOVEDA_FALLBACK_IDS)
        return cmap

    def ensure_models(
        self,
        mode: str,
        yolo_size: Optional[str] = None,
        use_sam_refine: bool = False,
        sam_model: Optional[str] = None,
        cb: Optional[ProgressCallback] = None,
    ) -> None:
        """线程安全按需懒加载无人机专用权重（支持按规格动态加载 YOLO11l/x-OBB 与 SAM 2.1）。"""
        mode = self.normalize_mode(mode)
        target_obb = self.resolve_yolo_obb_weight(yolo_size)
        target_sam = sam_model or self.sam_weights

        with self._lock:
            if mode in ("all", "visdrone", "loveda") and self.seg_model is None:
                if cb:
                    cb("osm", 12, f"加载航拍语义分割模型 ({self.seg_model_id})...")
                try:
                    self.seg_processor = AutoImageProcessor.from_pretrained(self.seg_model_id)
                except Exception:
                    self.seg_processor = SegformerImageProcessor(
                        do_resize=True, size={"height": 512, "width": 512}, do_normalize=True
                    )
                self.seg_model = SegformerForSemanticSegmentation.from_pretrained(self.seg_model_id).to(self.device).eval()
                self.seg_class_map = self._build_seg_class_map(getattr(self.seg_model.config, "id2label", {}))

            if mode in ("all", "yolo_obb") and target_obb not in self.yolo_obb_cache:
                if cb:
                    cb("osm", 20, f"加载高精度航拍旋转框模型 ({target_obb})...")
                weight_path = Path(target_obb)
                if not weight_path.is_absolute() and not weight_path.exists():
                    weight_path = MODELS_DIR / target_obb
                self.yolo_obb_cache[target_obb] = YOLO(str(weight_path))

            if mode in ("visdrone", "yolo_visdrone") and self.yolo_visdrone_model is None:
                if cb:
                    cb("osm", 20, f"加载低空无人机检测模型 ({self.yolo_visdrone_repo})...")
                local_pt = Path(self.yolo_visdrone_repo)
                if local_pt.is_file():
                    weight_file = str(local_pt)
                else:
                    weight_file = hf_hub_download(
                        repo_id=self.yolo_visdrone_repo,
                        filename=self.yolo_visdrone_file,
                        local_dir=str(MODELS_DIR / "visdrone_yolo"),
                    )
                self.yolo_visdrone_model = YOLO(weight_file)

            if use_sam_refine and target_sam not in self.sam_cache:
                if SAM is None:
                    raise RuntimeError("当前 ultralytics 版本不支持 SAM 2.1，请执行 pip install -U ultralytics")
                if cb:
                    cb("osm", 24, f"加载 SAM 2.1 像素级边缘精修模型 ({target_sam})...")
                sam_path = Path(target_sam)
                if not sam_path.is_absolute() and not sam_path.exists():
                    sam_path = MODELS_DIR / target_sam
                self.sam_cache[target_sam] = SAM(str(sam_path))

    @staticmethod
    def _make_blend_window(h: int, w: int) -> np.ndarray:
        """生成二维余弦中心加权融合窗，彻底消除滑窗拼接边缘接缝与鬼影。"""
        wy = np.hanning(h + 2)[1:-1].astype(np.float32)
        wx = np.hanning(w + 2)[1:-1].astype(np.float32)
        win = np.outer(wy, wx)
        return np.maximum(win, 0.08)

    @torch.inference_mode()
    def _predict_seg_probs(self, patch: Image.Image, target_hw: Tuple[int, int], use_tta: bool = True) -> np.ndarray:
        """单块推理（开启三视角翻转 TTA：原图 + 水平翻转 + 垂直翻转，显著锐化建筑与道路边缘）。"""
        assert self.seg_processor is not None and self.seg_model is not None

        def _forward(img_pil: Image.Image) -> torch.Tensor:
            inputs = self.seg_processor(images=img_pil, return_tensors="pt").to(self.device)
            logits = self.seg_model(**inputs).logits
            logits = torch.nn.functional.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
            return torch.softmax(logits, dim=1)[0]

        probs = _forward(patch)
        if use_tta:
            p_h = torch.flip(_forward(patch.transpose(Image.Transpose.FLIP_LEFT_RIGHT)), dims=[2])
            p_v = torch.flip(_forward(patch.transpose(Image.Transpose.FLIP_TOP_BOTTOM)), dims=[1])
            probs = (probs + p_h + p_v) / 3.0

        return probs.detach().cpu().numpy()

    @torch.inference_mode()
    def run_loveda_segformer_tiled(
        self, image: Image.Image, use_tta: bool = True, cb: Optional[ProgressCallback] = None
    ) -> Dict[str, np.ndarray]:
        """
        超精细 LoveDA 航拍语义分割：
          - 彻底移除高权重低分辨率全图稀释（仅保留 0.12 宏观水体/绿地先验）；
          - 采用高重叠 512x512 (stride=320) 滑窗 + 二维 Hanning 中心加权无缝融合 + TTA 增强。
        """
        assert self.seg_processor is not None and self.seg_model is not None
        W, H = image.size
        cats = ("building", "road", "water", "vegetation", "parking")
        prob_accum = {k: np.zeros((H, W), dtype=np.float32) for k in cats}
        weight_accum = np.zeros((H, W), dtype=np.float32)

        # 高重叠密集滑窗（默认 1280x1280 下为 4x4=16 块 + 1 块极轻权重宏观上下文）
        tile_sz, stride = 512, 320
        xs = list(range(0, max(1, W - tile_sz + 1), stride))
        if xs[-1] + tile_sz < W:
            xs.append(max(0, W - tile_sz))
        ys = list(range(0, max(1, H - tile_sz + 1), stride))
        if ys[-1] + tile_sz < H:
            ys.append(max(0, H - tile_sz))

        crops: List[Tuple[int, int, int, int, bool]] = [(0, 0, W, H, True)]
        for y0 in ys:
            for x0 in xs:
                crops.append((x0, y0, min(W, x0 + tile_sz), min(H, y0 + tile_sz), False))

        win_cache: Dict[Tuple[int, int], np.ndarray] = {}
        for idx, (x0, y0, x1, y1, is_global) in enumerate(crops, 1):
            ph, pw = y1 - y0, x1 - x0
            patch = image.crop((x0, y0, x1, y1))
            probs = self._predict_seg_probs(patch, (ph, pw), use_tta=(use_tta and not is_global))

            if is_global:
                # 极轻权重宏观先验，不拉糊精细建筑边界
                w_map = np.full((ph, pw), 0.12, dtype=np.float32)
            else:
                if (ph, pw) not in win_cache:
                    win_cache[(ph, pw)] = self._make_blend_window(ph, pw)
                w_map = win_cache[(ph, pw)]

            for cat in cats:
                valid_ids = [cid for cid in self.seg_class_map.get(cat, []) if cid < probs.shape[0]]
                if valid_ids:
                    # 建筑与道路完全不接受低分全图稀释，确保边缘锐利
                    if is_global and cat in ("building", "road"):
                        continue
                    prob_accum[cat][y0:y1, x0:x1] += probs[valid_ids].sum(axis=0) * w_map

            if not is_global:
                weight_accum[y0:y1, x0:x1] += w_map
            else:
                weight_accum[y0:y1, x0:x1] += 0.0  # 仅局部滑窗计入总权重，避免边界偏暗

            if cb and (idx % 2 == 0 or idx == len(crops)):
                tta_tag = "+TTA" if use_tta else ""
                cb("osm", 58 + int((idx / len(crops)) * 22), f"LoveDA 超精细滑窗分割{tta_tag} ({idx}/{len(crops)})")

        weight_accum = np.maximum(weight_accum, 1e-6)
        for cat in prob_accum:
            denom = weight_accum + (0.12 if cat not in ("building", "road") else 0.0)
            prob_accum[cat] /= denom
        return prob_accum

    @staticmethod
    def _nms_detections(items: List[Dict[str, Any]], iou_thresh: float = 0.45) -> List[Dict[str, Any]]:
        """跨 SAHI 切片的同类目标去重（AABB IoU NMS）。"""
        kept: List[Dict[str, Any]] = []
        by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for it in items:
            by_cat.setdefault(it["category"], []).append(it)

        for _, group in by_cat.items():
            group.sort(key=lambda x: x["score"], reverse=True)
            selected: List[Dict[str, Any]] = []
            for cand in group:
                bx0, by0, bx1, by1 = cand["aabb"]
                area_b = max(1.0, (bx1 - bx0) * (by1 - by0))
                dup = False
                for prev in selected:
                    px0, py0, px1, py1 = prev["aabb"]
                    inter = max(0.0, min(bx1, px1) - max(bx0, px0)) * max(0.0, min(by1, py1) - max(by0, py0))
                    area_p = max(1.0, (px1 - px0) * (py1 - py0))
                    if inter / (area_b + area_p - inter + 1e-6) > iou_thresh:
                        dup = True
                        break
                if not dup:
                    selected.append(cand)
            kept.extend(selected)
        return kept

    def run_sahi_yolo_obb(
        self,
        rgb_np: np.ndarray,
        yolo_size: Optional[str] = None,
        conf_thresh: float = 0.18,
        cb: Optional[ProgressCallback] = None,
    ) -> List[Dict[str, Any]]:
        """高精细多尺度 SAHI 运行 YOLO11-OBB（支持 s/m/l/x，512 细粒度切片放大至 896 推理，专抓密集小车与设施）。"""
        target_obb = self.resolve_yolo_obb_weight(yolo_size)
        model = self.yolo_obb_cache[target_obb]
        model_tag = Path(target_obb).stem.upper()
        H, W = rgb_np.shape[:2]
        bgr_full = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

        # 1 张全图 (1280 抓大型桥梁/环岛/运动场) + 密集 512x512 切片放大至 896 抓微型小车与储罐
        crops: List[Tuple[int, int, int, int, int]] = [(0, 0, W, H, 1280)]
        tile_sz, stride = 512, 384
        xs = list(range(0, max(1, W - tile_sz + 1), stride))
        if xs[-1] + tile_sz < W:
            xs.append(max(0, W - tile_sz))
        ys = list(range(0, max(1, H - tile_sz + 1), stride))
        if ys[-1] + tile_sz < H:
            ys.append(max(0, H - tile_sz))
        for y0 in ys:
            for x0 in xs:
                crops.append((x0, y0, min(W, x0 + tile_sz), min(H, y0 + tile_sz), 896))

        raw_dets: List[Dict[str, Any]] = []
        for idx, (x0, y0, x1, y1, imgsz) in enumerate(crops, 1):
            patch = bgr_full[y0:y1, x0:x1]
            res = model.predict(
                source=patch, imgsz=imgsz, conf=conf_thresh, iou=0.45, device=self.device, verbose=False
            )[0]
            names = res.names or {}

            if res.obb is not None and len(res.obb) > 0:
                polys_xy = res.obb.xyxyxyxy.detach().cpu().numpy()
                confs = res.obb.conf.detach().cpu().numpy()
                clss = res.obb.cls.detach().cpu().numpy().astype(int)

                for poly_pts, score, cls_id in zip(polys_xy, confs, clss):
                    raw_lbl = str(names.get(int(cls_id), "")).lower().replace("-", " ").replace("_", " ").strip()
                    mapped = DOTA_OBB_MAP.get(raw_lbl)
                    if not mapped:
                        continue
                    cat, cn_name, rel_h = mapped
                    g_pts = [
                        {"x": round(float(np.clip(pt[0] + x0, 0, W - 1)), 1),
                         "y": round(float(np.clip(pt[1] + y0, 0, H - 1)), 1)}
                        for pt in poly_pts
                    ]
                    xs_p = [p["x"] for p in g_pts]
                    ys_p = [p["y"] for p in g_pts]
                    bw, bh = max(xs_p) - min(xs_p), max(ys_p) - min(ys_p)
                    if bw < 3.0 or bh < 3.0:
                        continue
                    raw_dets.append({
                        "category": cat,
                        "name": cn_name,
                        "relHeight": rel_h,
                        "score": float(score),
                        "polygon": g_pts,
                        "aabb": [min(xs_p), min(ys_p), max(xs_p), max(ys_p)],
                        "source": f"{model_tag}(DOTA)",
                    })

            if cb and (idx % 2 == 0 or idx == len(crops)):
                cb("osm", 26 + int((idx / len(crops)) * 30), f"{model_tag} 细粒度旋转框识别 ({idx}/{len(crops)})")

        return self._nms_detections(raw_dets, iou_thresh=0.42)

    def run_sahi_yolo_visdrone(
        self,
        rgb_np: np.ndarray,
        conf_thresh: float = 0.22,
        cb: Optional[ProgressCallback] = None,
    ) -> List[Dict[str, Any]]:
        """高精细 SAHI 运行 YOLOv11s-VisDrone（512x512 切片放大至 896 推理，专抓低空密集小汽车与行人）。"""
        assert self.yolo_visdrone_model is not None
        H, W = rgb_np.shape[:2]
        bgr_full = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

        tile_sz, stride = 512, 384
        xs = list(range(0, max(1, W - tile_sz + 1), stride))
        if xs[-1] + tile_sz < W:
            xs.append(max(0, W - tile_sz))
        ys = list(range(0, max(1, H - tile_sz + 1), stride))
        if ys[-1] + tile_sz < H:
            ys.append(max(0, H - tile_sz))

        crops: List[Tuple[int, int, int, int]] = [
            (x0, y0, min(W, x0 + tile_sz), min(H, y0 + tile_sz))
            for y0 in ys for x0 in xs
        ]

        raw_dets: List[Dict[str, Any]] = []
        for idx, (x0, y0, x1, y1) in enumerate(crops, 1):
            patch = bgr_full[y0:y1, x0:x1]
            res = self.yolo_visdrone_model.predict(
                source=patch, imgsz=896, conf=conf_thresh, iou=0.45, device=self.device, verbose=False
            )[0]
            names = res.names or {}

            if res.boxes is not None and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.detach().cpu().numpy()
                confs = res.boxes.conf.detach().cpu().numpy()
                clss = res.boxes.cls.detach().cpu().numpy().astype(int)

                for box, score, cls_id in zip(boxes, confs, clss):
                    raw_lbl = str(names.get(int(cls_id), "")).lower().strip()
                    mapped = VISDRONE_MAP.get(raw_lbl)
                    if not mapped:
                        continue
                    cat, cn_name, rel_h = mapped
                    bx0 = float(np.clip(box[0] + x0, 0, W - 1))
                    by0 = float(np.clip(box[1] + y0, 0, H - 1))
                    bx1 = float(np.clip(box[2] + x0, 0, W - 1))
                    by1 = float(np.clip(box[3] + y0, 0, H - 1))
                    if (bx1 - bx0) < 3 or (by1 - by0) < 3 or (bx1 - bx0) > 130 or (by1 - by0) > 130:
                        continue
                    poly = [
                        {"x": round(bx0, 1), "y": round(by0, 1)},
                        {"x": round(bx1, 1), "y": round(by0, 1)},
                        {"x": round(bx1, 1), "y": round(by1, 1)},
                        {"x": round(bx0, 1), "y": round(by1, 1)},
                    ]
                    raw_dets.append({
                        "category": cat,
                        "name": cn_name,
                        "relHeight": rel_h,
                        "score": float(score),
                        "polygon": poly,
                        "aabb": [bx0, by0, bx1, by1],
                        "source": "YOLO11-VisDrone",
                    })

            if cb and (idx % 2 == 0 or idx == len(crops)):
                cb("osm", 26 + int((idx / len(crops)) * 30), f"YOLOv11-VisDrone 细粒度小目标识别 ({idx}/{len(crops)})")

        return self._nms_detections(raw_dets, iou_thresh=0.42)

    @staticmethod
    def _estimate_building_height(rgb_np: np.ndarray, mask_full: np.ndarray, area_m2: float) -> float:
        ys, xs = np.where(mask_full > 0)
        if len(xs) == 0:
            return 24.0
        cx, min_y = float(np.mean(xs)), int(np.min(ys))
        H, W = rgb_np.shape[:2]
        gray = 0.299 * rgb_np[:, :, 0] + 0.587 * rgb_np[:, :, 1] + 0.114 * rgb_np[:, :, 2]

        shadow_px = 0
        for step in range(2, 46, 2):
            sx = int(np.clip(round(cx - step * 0.45), 0, W - 1))
            sy = int(np.clip(round(min_y - step * 0.85), 0, H - 1))
            if gray[sy, sx] < 62 and mask_full[sy, sx] == 0:
                shadow_px += 2
            elif shadow_px > 4:
                break

        est = 14.0 + shadow_px * 2.6 + math.sqrt(max(100.0, area_m2)) * 0.45
        return float(np.clip(est, 12.0, 240.0))

    @staticmethod
    def _mask_to_polygons(
        mask_bin: np.ndarray, min_area_px: int = 45, eps_ratio: float = 0.005, offset_x: int = 0, offset_y: int = 0
    ) -> List[List[Dict[str, float]]]:
        """高精度多边形矢量化：收紧 Douglas-Peucker 容差，保留建筑真实棱角与弯曲道路形态。"""
        contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        polys: List[List[Dict[str, float]]] = []
        for cnt in contours:
            if cv2.contourArea(cnt) < min_area_px:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, max(0.9, eps_ratio * peri), True)
            if len(approx) < 3:
                continue
            polys.append([{"x": round(float(p[0][0] + offset_x), 1), "y": round(float(p[0][1] + offset_y), 1)} for p in approx])
        return polys

    @staticmethod
    def _split_buildings_watershed(bld_mask: np.ndarray, bld_prob: np.ndarray) -> List[np.ndarray]:
        """
        基于欧氏距离变换 + 局部极大值分水岭算法，将粘连在一起的城市建筑群精准拆分为独立单体屋顶。
        """
        instances: List[np.ndarray] = []
        num_labels, labels_img, comp_stats, _ = cv2.connectedComponentsWithStats(bld_mask)
        for cid in range(1, num_labels):
            area = int(comp_stats[cid, cv2.CC_STAT_AREA])
            if area < 90:
                continue
            x0 = int(comp_stats[cid, cv2.CC_STAT_LEFT])
            y0 = int(comp_stats[cid, cv2.CC_STAT_TOP])
            w = int(comp_stats[cid, cv2.CC_STAT_WIDTH])
            h = int(comp_stats[cid, cv2.CC_STAT_HEIGHT])
            pad = 2
            rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
            rx1, ry1 = min(bld_mask.shape[1], x0 + w + pad), min(bld_mask.shape[0], y0 + h + pad)

            sub_mask = (labels_img[ry0:ry1, rx0:rx1] == cid).astype(np.uint8)
            # 小型单体建筑直接保留，避免过度切分
            if area < 900:
                full_m = np.zeros_like(bld_mask)
                full_m[ry0:ry1, rx0:rx1] = sub_mask
                instances.append(full_m)
                continue

            # 距离变换结合概率峰值寻找独立屋顶中心种子
            dist = cv2.distanceTransform(sub_mask, cv2.DIST_L2, 5)
            dist_smooth = cv2.GaussianBlur(dist * (0.6 + 0.4 * bld_prob[ry0:ry1, rx0:rx1]), (5, 5), 0)
            max_d = float(dist_smooth.max())
            if max_d < 4.0:
                full_m = np.zeros_like(bld_mask)
                full_m[ry0:ry1, rx0:rx1] = sub_mask
                instances.append(full_m)
                continue

            k_peak = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            local_max = (dist_smooth == cv2.dilate(dist_smooth, k_peak)) & (dist_smooth > max(3.2, 0.36 * max_d))
            n_peaks, markers = cv2.connectedComponents(local_max.astype(np.uint8))

            if n_peaks <= 2:
                full_m = np.zeros_like(bld_mask)
                full_m[ry0:ry1, rx0:rx1] = sub_mask
                instances.append(full_m)
                continue

            # 执行分水岭拆分粘连屋顶
            ws_markers = markers.astype(np.int32) + 1
            ws_markers[sub_mask == 0] = 1
            # 未知过渡区置 0
            fg_sure = cv2.dilate(local_max.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
            unknown = (sub_mask > 0) & (fg_sure == 0)
            ws_markers[unknown] = 0

            inv_dist = np.clip(255.0 - (dist_smooth / max(max_d, 1e-5)) * 255.0, 0, 255).astype(np.uint8)
            ws_img = cv2.cvtColor(inv_dist, cv2.COLOR_GRAY2BGR)
            cv2.watershed(ws_img, ws_markers)

            pushed = 0
            for mid in range(2, n_peaks + 1):
                part = ((ws_markers == mid) & (sub_mask > 0)).astype(np.uint8)
                if int(part.sum()) >= 85:
                    full_m = np.zeros_like(bld_mask)
                    full_m[ry0:ry1, rx0:rx1] = part
                    instances.append(full_m)
                    pushed += 1
            if pushed == 0:
                full_m = np.zeros_like(bld_mask)
                full_m[ry0:ry1, rx0:rx1] = sub_mask
                instances.append(full_m)

        return instances

    def _refine_buildings_with_sam2(
        self,
        rgb_np: np.ndarray,
        geo: GeoEngine,
        features: List[Dict[str, Any]],
        sam_model: Optional[str] = None,
        cb: Optional[ProgressCallback] = None,
    ) -> int:
        """
        第三档像素级精修：使用 Ultralytics SAM 2.1 以候选建筑框为 Prompt，
        在原图 1280x1280 上重新抠出像素级锐利屋顶轮廓（带 IoU 与面积防漂移校验，并重算经纬度与面积）。
        """
        target_sam = sam_model or self.sam_weights
        sam = self.sam_cache.get(target_sam)
        if sam is None:
            return 0

        # 优先对所有显著建筑屋顶做 SAM 2.1 像素级对齐精修（按面积降序取前 120 栋以保证时效）
        targets = [f for f in features if f["category"] == "building" and f.get("areaM2", 0) >= 35.0]
        targets.sort(key=lambda x: x.get("areaM2", 0), reverse=True)
        targets = targets[:120]
        if not targets:
            return 0

        H, W = rgb_np.shape[:2]
        bgr_full = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)
        refined_cnt = 0
        batch_size = 16

        for start in range(0, len(targets), batch_size):
            batch = targets[start:start + batch_size]
            bboxes = []
            for f in batch:
                pad = 6.0
                bboxes.append([
                    max(0.0, f["minX"] - pad), max(0.0, f["minY"] - pad),
                    min(float(W - 1), f["maxX"] + pad), min(float(H - 1), f["maxY"] + pad),
                ])

            try:
                res = sam.predict(source=bgr_full, bboxes=bboxes, device=self.device, verbose=False)[0]
            except Exception as exc:
                if cb:
                    cb("osm", 88, f"SAM 2.1 批次跳过 ({exc})")
                continue

            if res.masks is None or res.masks.data is None:
                continue

            masks_np = (res.masks.data.detach().cpu().numpy() > 0.5).astype(np.uint8)
            for idx_b, f in enumerate(batch):
                if idx_b >= masks_np.shape[0]:
                    break
                m = masks_np[idx_b]
                if m.shape[0] != H or m.shape[1] != W:
                    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

                orig_m = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(orig_m, [np.array([[p["x"], p["y"]] for p in f["polygon"]], dtype=np.int32)], 1)
                orig_area = float(orig_m.sum())
                new_area = float(m.sum())
                if orig_area < 36 or new_area < 36:
                    continue
                inter = float(((orig_m > 0) & (m > 0)).sum())
                iou = inter / max(1.0, orig_area + new_area - inter)
                ratio = new_area / orig_area
                if iou < 0.30 or ratio < 0.35 or ratio > 2.2:
                    continue

                polys = self._mask_to_polygons(m, min_area_px=55, eps_ratio=0.0035)
                if not polys:
                    continue
                best_poly = max(
                    polys,
                    key=lambda ps: cv2.contourArea(np.array([[p["x"], p["y"]] for p in ps], dtype=np.float32)),
                )
                xs = [p["x"] for p in best_poly]
                ys = [p["y"] for p in best_poly]
                cx = float(np.clip(sum(xs) / len(xs), 4.0, W - 4.0))
                cy = float(np.clip(sum(ys) / len(ys), 4.0, H - 4.0))
                lat, lon = geo.px_to_wgs84(cx, cy)

                f["polygon"] = best_poly
                f["minX"], f["maxX"] = round(min(xs), 1), round(max(xs), 1)
                f["minY"], f["maxY"] = round(min(ys), 1), round(max(ys), 1)
                f["cx"], f["cy"] = round(cx, 1), round(cy, 1)
                f["lat"], f["lon"] = lat, lon
                f["areaM2"] = round(max(4.0, geo.polygon_area_m2(best_poly)), 1)
                base_src = "OSM" if "OSM" in f.get("source", "") else "LoveDA"
                f["source"] = f"{base_src}+SAM2.1精修"
                f["hfScore"] = round(min(0.99, float(f.get("hfScore", 0.85)) + 0.06), 3)
                refined_cnt += 1

            if cb:
                done_b = min(len(targets), start + batch_size)
                cb("osm", 82 + int((done_b / len(targets)) * 12), f"SAM 2.1 像素级屋顶边缘精修 ({done_b}/{len(targets)})")

        return refined_cnt

    def extract_features(
        self,
        image: Image.Image,
        geo: GeoEngine,
        base_elev: float,
        mode: str = "all",
        osm_elements: Optional[List[Dict[str, Any]]] = None,
        yolo_size: Optional[str] = None,
        use_tta: bool = True,
        use_sam_refine: bool = False,
        sam_model: Optional[str] = None,
        cb: Optional[ProgressCallback] = None,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """执行高清超精细 LoveDA(TTA+分水岭) + YOLO11l/x-OBB + 可选 SAM 2.1 边缘精修。"""
        mode = self.normalize_mode(mode)
        self.ensure_models(mode, yolo_size=yolo_size, use_sam_refine=use_sam_refine, sam_model=sam_model, cb=cb)
        rgb_np = np.asarray(image, dtype=np.uint8)
        gray_np = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
        gx = cv2.Sobel(gray_np, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_np, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(gx, gy)

        H, W = rgb_np.shape[:2]
        features: List[Dict[str, Any]] = []
        stats = {"yolo": 0, "loveda": 0, "osm": 0, "sam": 0}
        occupied_bld = np.zeros((H, W), dtype=np.uint8)
        occupied_road = np.zeros((H, W), dtype=np.uint8)
        occupied_water = np.zeros((H, W), dtype=np.uint8)
        feat_seq = 1

        def _append_feat(cat: str, name: str, poly: List[Dict[str, float]], rel_h: float, score: float, source: str) -> None:
            nonlocal feat_seq
            xs = [p["x"] for p in poly]
            ys = [p["y"] for p in poly]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            if max_x < 4 or min_x > W - 4 or max_y < 4 or min_y > H - 4:
                return
            cx = float(np.clip(sum(xs) / len(xs), 4.0, W - 4.0))
            cy = float(np.clip(sum(ys) / len(ys), 4.0, H - 4.0))
            area_m2 = max(4.0, geo.polygon_area_m2(poly))
            lat, lon = geo.px_to_wgs84(cx, cy)
            prefix = {"building": "BD", "road": "RD", "water": "WT", "vegetation": "VG", "parking": "PK", "vehicle": "VH"}[cat]
            features.append({
                "id": f"UAV_{prefix}_{feat_seq:03d}",
                "category": cat, "name": name, "polygon": poly, "source": source,
                "cx": round(cx, 1), "cy": round(cy, 1),
                "minX": round(min_x, 1), "maxX": round(max_x, 1),
                "minY": round(min_y, 1), "maxY": round(max_y, 1),
                "lat": lat, "lon": lon,
                "areaM2": round(area_m2, 1),
                "relHeight": round(rel_h, 1),
                "meanDSM": round(base_elev + rel_h, 2),
                "hfScore": round(float(np.clip(score, 0.50, 0.99)), 3),
            })
            feat_seq += 1

        # ---------- 阶段 1：服务端 OSM 矢量先验（Sobel 屋顶边缘吸附 + 长道路分段切片） ----------
        if osm_elements:
            if cb:
                cb("osm", 25, f"融合服务端 OSM 地理先验 ({len(osm_elements)} 条要素)...")
            # 随 zoom 自动按实际地面分辨率换算路宽（避免 z=18/19 下道路过窄）
            zoom_scale = max(1.0, 2 ** (geo.zoom - 17))
            road_w_map = {
                "motorway": 13.0, "trunk": 12.0, "primary": 10.5, "secondary": 8.5,
                "tertiary": 6.5, "residential": 5.0, "unclassified": 5.5,
                "living_street": 4.5, "service": 4.0, "trunk_link": 7.0,
                "primary_link": 6.5, "secondary_link": 6.0,
            }
            for el in osm_elements:
                if el.get("type") != "way" or len(el.get("geometry", [])) < 2:
                    continue
                tags = el.get("tags") or {}
                pts_raw = [geo.wgs84_to_px(g["lat"], g["lon"]) for g in el["geometry"]]

                if tags.get("highway") and not tags.get("building"):
                    hw = road_w_map.get(tags["highway"], 6.0) * zoom_scale
                    for seg in _clip_and_segment_polyline(pts_raw, 140.0):
                        poly = _polyline_to_polygon(seg, hw)
                        if len(poly) >= 4:
                            _append_feat("road", tags.get("name") or "城市主次干道", poly, -0.35, 0.91, "OSM+航拍融合")
                            cv2.fillPoly(occupied_road, [np.array([[p["x"], p["y"]] for p in poly], dtype=np.int32)], 1)
                            stats["osm"] += 1
                    continue

                if len(pts_raw) < 3:
                    continue
                poly = [{"x": round(p[0], 1), "y": round(p[1], 1)} for p in pts_raw]

                if tags.get("building"):
                    poly = _snap_poly_to_sobel(poly, grad_mag)
                    try:
                        rel_h = float(tags["height"].split()[0])
                    except Exception:
                        try:
                            rel_h = float(tags["building:levels"]) * 3.5
                        except Exception:
                            rel_h = 20.0 + (el.get("id", 0) % 48)
                    rel_h = float(np.clip(rel_h, 9.0, 260.0))
                    _append_feat("building", tags.get("name") or f"实景建筑 #{stats['osm'] + 1}", poly, rel_h, 0.93, "OSM+航拍融合")
                    cv2.fillPoly(occupied_bld, [np.array([[p["x"], p["y"]] for p in poly], dtype=np.int32)], 1)
                    stats["osm"] += 1
                elif tags.get("natural") == "water" or tags.get("water"):
                    _append_feat("water", tags.get("name") or "城市水体水域", poly, -1.8, 0.94, "OSM+航拍融合")
                    cv2.fillPoly(occupied_water, [np.array([[p["x"], p["y"]] for p in poly], dtype=np.int32)], 1)
                    stats["osm"] += 1
                elif tags.get("leisure") or tags.get("landuse"):
                    _append_feat("vegetation", tags.get("name") or "城市生态绿地", poly, 5.5, 0.89, "OSM+航拍融合")
                    stats["osm"] += 1
                elif tags.get("amenity") == "parking":
                    _append_feat("parking", tags.get("name") or "广场/停车场", poly, 0.3, 0.87, "OSM+航拍融合")
                    stats["osm"] += 1

        # ---------- 阶段 2：YOLO11 无人机目标识别（DOTA 旋转框 OBB 或 VisDrone 低空密集识别） ----------
        yolo_dets: List[Dict[str, Any]] = []
        if mode in ("all", "yolo_obb"):
            yolo_dets = self.run_sahi_yolo_obb(rgb_np, yolo_size=yolo_size, cb=cb)
        elif mode in ("visdrone", "yolo_visdrone"):
            yolo_dets = self.run_sahi_yolo_visdrone(rgb_np, cb=cb)

        for det in yolo_dets:
            _append_feat(
                det["category"],
                f"{det['name']} #{stats['yolo'] + 1}",
                det["polygon"],
                det["relHeight"],
                max(0.70, det["score"] + 0.15),
                det["source"],
            )
            stats["yolo"] += 1

        # ---------- 阶段 3：超精细 LoveDA 航拍语义分割（去除道路方格硬切 + 分水岭建筑拆分 + 精细多边形） ----------
        if mode in ("all", "visdrone", "loveda"):
            probs = self.run_loveda_segformer_tiled(image, use_tta=use_tta, cb=cb)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

            # 1) 连续自然城市道路轮廓（彻底取消 160x160 块状切分，前端自动随无人机像幅丝滑揭幕）
            road_mask = ((probs["road"] > 0.28) & (occupied_road == 0)).astype(np.uint8)
            road_mask = cv2.morphologyEx(cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, k_close), cv2.MORPH_OPEN, k_open)
            for idx_r, poly in enumerate(self._mask_to_polygons(road_mask, min_area_px=150, eps_ratio=0.0045), 1):
                _append_feat("road", f"LoveDA连续道路 #{idx_r}", poly, -0.35, 0.86, "SegFormer-LoveDA")
                stats["loveda"] += 1

            # 2) 精细城市水体提取
            water_mask = ((probs["water"] > 0.34) & (occupied_water == 0)).astype(np.uint8)
            water_mask = cv2.morphologyEx(water_mask, cv2.MORPH_CLOSE, k_close)
            for idx_w, poly in enumerate(self._mask_to_polygons(water_mask, min_area_px=220, eps_ratio=0.005), 1):
                _append_feat("water", f"LoveDA航拍水体 #{idx_w}", poly, -1.8, 0.91, "SegFormer-LoveDA")
                stats["loveda"] += 1

            # 3) 精细生态绿地提取
            veg_mask = (probs["vegetation"] > 0.36).astype(np.uint8)
            veg_mask = cv2.morphologyEx(cv2.morphologyEx(veg_mask, cv2.MORPH_CLOSE, k_close), cv2.MORPH_OPEN, k_open)
            for idx_v, poly in enumerate(self._mask_to_polygons(veg_mask, min_area_px=280, eps_ratio=0.006), 1):
                _append_feat("vegetation", f"LoveDA航拍绿地 #{idx_v}", poly, 5.5, 0.88, "SegFormer-LoveDA")
                stats["loveda"] += 1

            # 4) 广场/硬质空地提取
            pk_mask = ((probs["parking"] > 0.42) & (occupied_bld == 0) & (occupied_road == 0)).astype(np.uint8)
            pk_mask = cv2.morphologyEx(pk_mask, cv2.MORPH_OPEN, k_open)
            for idx_p, poly in enumerate(self._mask_to_polygons(pk_mask, min_area_px=340, eps_ratio=0.007), 1):
                _append_feat("parking", f"LoveDA广场空地 #{idx_p}", poly, 0.3, 0.80, "SegFormer-LoveDA")
                stats["loveda"] += 1

            # 5) 距离变换分水岭拆分粘连建筑屋顶 + 精细多边形提取（eps_ratio=0.0045）
            bld_mask = ((probs["building"] > 0.33) & (occupied_bld == 0)).astype(np.uint8)
            bld_mask = cv2.morphologyEx(cv2.morphologyEx(bld_mask, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)
            bld_instances = self._split_buildings_watershed(bld_mask, probs["building"])
            for idx_b, comp_m in enumerate(bld_instances, 1):
                polys = self._mask_to_polygons(comp_m, min_area_px=85, eps_ratio=0.0045)
                if not polys:
                    continue
                main_poly = max(polys, key=len)
                area_m2 = geo.polygon_area_m2(main_poly)
                rel_h = self._estimate_building_height(rgb_np, comp_m, area_m2)
                mean_p = float(probs["building"][comp_m > 0].mean())
                _append_feat("building", f"LoveDA精细建筑 #{idx_b}", main_poly, rel_h, 0.78 + mean_p * 0.21, "SegFormer-LoveDA")
                stats["loveda"] += 1

        # ---------- 阶段 4（可选）：SAM 2.1 像素级建筑屋顶边缘精修 ----------
        if use_sam_refine:
            stats["sam"] = self._refine_buildings_with_sam2(rgb_np, geo, features, sam_model=sam_model, cb=cb)

        if cb:
            cb("osm", 95, f"超精细解译完成：共 {len(features)} 个真实地物 (SAM精修 {stats['sam']} 栋)，正在合成 DSM...")
        return features, stats


# 保留向后兼容别名
HFAerialPerceptionEngine = AerialPerceptionEngine


# ==============================================================================
# 6. 高对比度多向山体阴影 DSM 与 5m/20m 等高线合成器
# ==============================================================================
def synthesize_dsm_and_contours(
    bare_earth: np.ndarray, base_elev: float, features: List[Dict[str, Any]]
) -> Tuple[np.ndarray, Image.Image, Image.Image, float, float]:
    dsm = bare_earth.copy()
    scale = GRID_RES / float(CANVAS_SIZE)
    order = {"water": 1, "road": 2, "parking": 3, "vegetation": 4, "building": 5, "vehicle": 6}
    sorted_feats = sorted(features, key=lambda f: order.get(f["category"], 0))

    for f in sorted_feats:
        pts = np.array([[p["x"] * scale, p["y"] * scale] for p in f["polygon"]], dtype=np.int32)
        if len(pts) < 3:
            continue
        mask = np.zeros((GRID_RES, GRID_RES), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 1)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            continue
        if f["category"] == "vegetation":
            vals = bare_earth[ys, xs] + f["relHeight"] + np.sin(xs * 0.9) * np.cos(ys * 0.9) * 2.2
        else:
            vals = bare_earth[ys, xs] + f["relHeight"]
        dsm[ys, xs] = vals
        f["meanDSM"] = round(float(np.mean(vals)), 2)

    min_dsm = float(np.min(dsm))
    max_dsm = max(min_dsm + 18.0, float(np.max(dsm)))

    dz_dy, dz_dx = np.gradient(dsm)
    nx, ny, nz = -dz_dx * 0.28, -dz_dy * 0.28, np.ones_like(dsm)
    inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    dot_sun = (nx * -0.58 + ny * -0.58 + nz * 0.57) * inv_n
    slope = np.hypot(dz_dx, dz_dy)
    edge_ao = np.where(slope > 2.2, np.maximum(0.70, 1.0 - slope * 0.015), 1.0)
    shade = np.clip((0.58 + dot_sun * 0.78) * edge_ao, 0.42, 1.32)

    rel = dsm - base_elev
    t = np.zeros_like(rel)
    t = np.where(rel <= -0.5, np.maximum(0.0, 0.12 + (rel + 0.5) * 0.04), t)
    t = np.where((rel > -0.5) & (rel <= 1.2), 0.12 + ((rel + 0.5) / 1.7) * 0.16, t)
    t = np.where((rel > 1.2) & (rel <= 10.0), 0.28 + ((rel - 1.2) / 8.8) * 0.18, t)
    t = np.where((rel > 10.0) & (rel <= 45.0), 0.46 + ((rel - 10.0) / 35.0) * 0.26, t)
    t = np.where((rel > 45.0) & (rel <= 120.0), 0.72 + ((rel - 45.0) / 75.0) * 0.20, t)
    t = np.where(rel > 120.0, np.minimum(1.0, 0.92 + ((rel - 120.0) / 160.0) * 0.08), t)

    stops_t = np.array([0.00, 0.12, 0.28, 0.46, 0.65, 0.82, 0.93, 1.00], dtype=np.float32)
    stops_rgb = np.array([
        [24, 58, 138], [14, 116, 144], [20, 184, 166], [34, 197, 94],
        [234, 179, 8], [249, 115, 22], [239, 68, 68], [255, 255, 255],
    ], dtype=np.float32)

    rgb = np.zeros((GRID_RES, GRID_RES, 3), dtype=np.float32)
    for ch in range(3):
        rgb[:, :, ch] = np.interp(t, stops_t, stops_rgb[:, ch]) * shade
    dsm_img = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB").resize(
        (CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.BILINEAR
    )

    lv5, lv20 = np.floor(rel / 5.0), np.floor(rel / 20.0)
    edge5 = np.zeros((GRID_RES, GRID_RES), dtype=bool)
    edge20 = np.zeros((GRID_RES, GRID_RES), dtype=bool)
    edge5[:, :-1] |= (lv5[:, :-1] != lv5[:, 1:])
    edge5[:-1, :] |= (lv5[:-1, :] != lv5[1:, :])
    edge20[:, :-1] |= (lv20[:, :-1] != lv20[:, 1:])
    edge20[:-1, :] |= (lv20[:-1, :] != lv20[1:, :])

    contour_rgba = np.zeros((GRID_RES, GRID_RES, 4), dtype=np.uint8)
    contour_rgba[edge5] = [255, 240, 220, 115]
    contour_rgba[edge20] = [255, 255, 255, 215]
    contour_img = Image.fromarray(contour_rgba, mode="RGBA").resize(
        (CANVAS_SIZE, CANVAS_SIZE), Image.Resampling.NEAREST
    )
    return dsm, dsm_img, contour_img, min_dsm, max_dsm


def encode_image_data_url(img: Image.Image, fmt: str = "JPEG", quality: int = 88) -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        img.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=True)
        mime = "image/jpeg"
    else:
        img.save(buf, format="PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64,{base64.b64encode(buf.getvalue()).decode('ascii')}"


# ==============================================================================
# 7. 数据包持久化管理与静态部署导出
# ==============================================================================
class PackStore:
    """持久化管理所有推理数据包与元数据索引 (./data/packs/)。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()

    def _load_manifest(self) -> List[Dict[str, Any]]:
        if not MANIFEST_FILE.exists():
            return []
        try:
            return json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []

    def _save_manifest(self, items: List[Dict[str, Any]]) -> None:
        MANIFEST_FILE.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    def list_history(self) -> List[Dict[str, Any]]:
        with self._lock:
            items = self._load_manifest()
            valid = [it for it in items if (PACKS_DIR / f"{it['packId']}.json").exists()]
            if len(valid) != len(items):
                self._save_manifest(valid)
            return valid

    def save_pack(self, pack: Dict[str, Any]) -> Dict[str, Any]:
        pack_id = pack.get("packId") or f"pack_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        pack["packId"] = pack_id
        json_path = PACKS_DIR / f"{pack_id}.json"
        gj_path = PACKS_DIR / f"{pack_id}.geojson"

        json_path.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
        save_geojson_sidecar(pack, gj_path)
        size_mb = round(json_path.stat().st_size / (1024 * 1024), 2)

        meta = {
            "packId": pack_id,
            "zoneName": pack["zoneName"],
            "generatedAt": pack["generatedAt"],
            "elapsedSec": pack["elapsedSec"],
            "lat": pack["geo"]["lat"],
            "lon": pack["geo"]["lon"],
            "featureCount": len(pack["features"]),
            "summary": pack["models"]["summary"],
            "sizeMB": size_mb,
        }
        with self._lock:
            items = [it for it in self._load_manifest() if it["packId"] != pack_id]
            items.insert(0, meta)
            self._save_manifest(items[:30])
        return meta

    def load_pack(self, pack_id: str) -> Optional[Dict[str, Any]]:
        p = PACKS_DIR / f"{pack_id}.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def export_static_dist(self, pack_id: Optional[str] = None) -> Dict[str, Any]:
        """一键构建 ./dist/ 目录，包含 index.html + zhengdong_hf_pack.json，可直接推送 github.io。"""
        items = self.list_history()
        target_id = pack_id or (items[0]["packId"] if items else None)
        if not target_id:
            raise ValueError("尚无已推理的数据包，请先至少运行一次大模型推理！")

        src_pack = PACKS_DIR / f"{target_id}.json"
        src_html = BASE_DIR / "index.html"
        if not src_pack.exists():
            raise FileNotFoundError(f"找不到数据包: {target_id}")
        if not src_html.exists():
            raise FileNotFoundError("根目录缺少 index.html")

        DIST_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_html, DIST_DIR / "index.html")
        shutil.copy2(src_pack, DIST_DIR / "zhengdong_hf_pack.json")
        src_gj = PACKS_DIR / f"{target_id}.geojson"
        if src_gj.exists():
            shutil.copy2(src_gj, DIST_DIR / "zhengdong_hf_pack.geojson")

        return {
            "distDir": str(DIST_DIR.resolve()),
            "packId": target_id,
            "files": ["index.html", "zhengdong_hf_pack.json", "zhengdong_hf_pack.geojson"],
        }


def save_geojson_sidecar(pack: Dict[str, Any], out_geojson: Path) -> None:
    geo_info = pack["geo"]
    geo = GeoEngine(geo_info["lat"], geo_info["lon"], zoom=geo_info["zoom"], grid_size=geo_info["gridSize"])
    gj_feats = []
    for f in pack["features"]:
        ring = []
        for p in f["polygon"]:
            lat, lon = geo.px_to_wgs84(p["x"], p["y"])
            ring.append([round(lon, 6), round(lat, 6)])
        if ring:
            ring.append(ring[0])
        gj_feats.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "id": f["id"], "category": f["category"], "name": f["name"],
                "area_m2": f["areaM2"], "height_m": f["relHeight"],
                "dsm_m": f["meanDSM"], "confidence": f["hfScore"], "source": f["source"],
            },
        })
    out_geojson.write_text(
        json.dumps({"type": "FeatureCollection", "features": gj_feats}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_hf_pack(
    engine: AerialPerceptionEngine,
    fetcher: GeoDataFetcher,
    lat: float,
    lon: float,
    zone_name: str,
    zoom: int = 18,
    mode: str = "all",
    use_osm: bool = True,
    yolo_size: Optional[str] = "l",
    use_tta: bool = True,
    use_sam_refine: bool = False,
    sam_model: Optional[str] = None,
    local_image: Optional[str] = None,
    cb: Optional[ProgressCallback] = None,
) -> Dict[str, Any]:
    """端到端构建完整超精细数据包。"""
    t0 = time.time()
    norm_mode = engine.normalize_mode(mode)
    zoom = int(max(17, min(19, zoom)))
    geo = GeoEngine(lat, lon, zoom=zoom, grid_size=5)
    ortho_img = fetcher.fetch_orthophoto(geo, local_image=local_image, cb=cb)
    bare_earth, base_elev, dem_loaded = fetcher.fetch_terrarium_dem(geo, cb=cb)

    osm_elements: List[Dict[str, Any]] = []
    if use_osm and not local_image:
        if cb:
            cb("osm", 5, "查询服务端 OSM 真实路网与建筑先验...")
        osm_elements = fetcher.fetch_osm_elements(geo)

    features, stats = engine.extract_features(
        ortho_img, geo, base_elev,
        mode=norm_mode, osm_elements=osm_elements,
        yolo_size=yolo_size, use_tta=use_tta,
        use_sam_refine=use_sam_refine, sam_model=sam_model,
        cb=cb,
    )
    dsm_grid, dsm_img, contour_img, min_dsm, max_dsm = synthesize_dsm_and_contours(bare_earth, base_elev, features)
    if cb:
        cb("osm", 100, "DSM 合成与数据包打包完成")

    obb_name = Path(engine.resolve_yolo_obb_weight(yolo_size)).stem.upper()
    yolo_tag = "YOLO11-VisDrone" if "visdrone" in norm_mode else obb_name
    sam_suffix = f" / SAM2.1精修:{stats['sam']}" if stats["sam"] > 0 else ""
    summary = f"超精细航拍解译 z={zoom} (OSM:{stats['osm']} / {yolo_tag}:{stats['yolo']} / LoveDA:{stats['loveda']}{sam_suffix})"
    short_tag = f"z{zoom} {yolo_tag}" + ("+SAM2" if stats["sam"] > 0 else "+LoveDA")
    return {
        "schema": "AeroGeoSem-UAV-Pack-v5",
        "generatedAt": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsedSec": round(time.time() - t0, 2),
        "zoneName": zone_name,
        "models": {
            "mode": norm_mode,
            "yoloSize": yolo_size,
            "useOsm": use_osm,
            "useTta": use_tta,
            "useSamRefine": use_sam_refine,
            "osmCount": stats["osm"],
            "yoloCount": stats["yolo"],
            "lovedaCount": stats["loveda"],
            "samCount": stats["sam"],
            "dinoSamCount": stats["yolo"],
            "segformerCount": stats["loveda"],
            "shortTag": short_tag,
            "summary": summary,
        },
        "geo": {
            "lat": lat, "lon": lon, "zoom": zoom, "gridSize": 5,
            "westLon": geo.west_lon, "eastLon": geo.east_lon,
            "northLat": geo.north_lat, "southLat": geo.south_lat,
            "metersPerPx": geo.meters_per_px, "spanMeters": geo.span_meters,
        },
        "dsmMeta": {
            "baseElevation": round(base_elev, 2),
            "minDSM": round(min_dsm, 2),
            "maxDSM": round(max_dsm, 2),
            "demLoaded": dem_loaded,
            "gridRes": GRID_RES,
        },
        "images": {
            "orthoDataUrl": encode_image_data_url(ortho_img, "JPEG", quality=88),
            "dsmDataUrl": encode_image_data_url(dsm_img, "PNG"),
            "contourDataUrl": encode_image_data_url(contour_img, "PNG"),
        },
        "dsmGrid": [round(float(v), 1) for v in dsm_grid.reshape(-1)],
        "features": features,
    }


# ==============================================================================
# 8. 异步后台任务调度器 (支持前端实时进度轮询)
# ==============================================================================
class JobManager:
    def __init__(self, engine: AerialPerceptionEngine, fetcher: GeoDataFetcher, store: PackStore) -> None:
        self.engine = engine
        self.fetcher = fetcher
        self.store = store
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=1)  # 串行调度 GPU/CPU 大模型避免 OOM

    def submit_job(
        self, lat: float, lon: float, zone_name: str, zoom: int = 18,
        mode: str = "all", use_osm: bool = True,
        yolo_size: Optional[str] = "l", use_tta: bool = True,
        use_sam_refine: bool = False, sam_model: Optional[str] = None,
        local_image: Optional[str] = None
    ) -> str:
        job_id = uuid.uuid4().hex[:12]
        with self._lock:
            self._jobs[job_id] = {
                "jobId": job_id,
                "status": "queued",
                "progress": {"esri": 0, "dem": 0, "osm": 0},
                "message": "任务已提交，等待计算引擎调度...",
                "packId": None,
                "error": None,
                "startedAt": time.time(),
            }

        def _worker() -> None:
            self._update(job_id, status="running", message="正在初始化超精细航测推理任务...")

            def _cb(stage: str, pct: int, msg: str) -> None:
                with self._lock:
                    j = self._jobs[job_id]
                    j["progress"][stage] = max(0, min(100, int(pct)))
                    j["message"] = msg

            try:
                pack = build_hf_pack(
                    self.engine, self.fetcher,
                    lat=lat, lon=lon, zone_name=zone_name, zoom=zoom,
                    mode=mode, use_osm=use_osm,
                    yolo_size=yolo_size, use_tta=use_tta,
                    use_sam_refine=use_sam_refine, sam_model=sam_model,
                    local_image=local_image, cb=_cb,
                )
                meta = self.store.save_pack(pack)
                self._update(
                    job_id,
                    status="completed",
                    packId=meta["packId"],
                    message=f"推理完成 ({pack['elapsedSec']}s)，识别 {meta['featureCount']} 个真实地物",
                )
            except Exception as exc:
                self._update(job_id, status="failed", error=str(exc), message=f"推理失败: {exc}")

        self._pool.submit(_worker)
        return job_id

    def _update(self, job_id: str, **kwargs: Any) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(kwargs)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(job_id)
            if not j:
                return None
            out = dict(j)
            out["progress"] = dict(j["progress"])
            out["elapsedSec"] = round(time.time() - j["startedAt"], 1)
            return out


# ==============================================================================
# 9. 全栈 FastAPI 服务（托管前端静态页 + 推理 API + 上传 + 历史 + 打包导出）
# ==============================================================================
def start_fullstack_server(
    engine: AerialPerceptionEngine,
    fetcher: GeoDataFetcher,
    host: str,
    port: int,
    preload_mode: Optional[str] = None,
    preload_yolo_size: Optional[str] = None,
    preload_sam: bool = False,
) -> None:
    if not HAS_FASTAPI:
        print(f"[错误] 启动全栈服务需要安装 fastapi / uvicorn / python-multipart: {_FASTAPI_IMPORT_ERR}")
        sys.exit(1)

    if preload_mode:
        print(f"[预热] 正在预加载无人机超精细模型 (mode={preload_mode}, yolo={preload_yolo_size}, sam={preload_sam})...")
        engine.ensure_models(preload_mode, yolo_size=preload_yolo_size, use_sam_refine=preload_sam)

    store = PackStore()
    jobs = JobManager(engine, fetcher, store)

    app = FastAPI(title="AeroGeoSem UAV Full-Stack Ultra-Precision Platform", version="5.0.0")
    

    @app.get("/", response_class=HTMLResponse)
    def serve_frontend() -> Any:
        index_path = BASE_DIR / "index.html"
        if not index_path.exists():
            return HTMLResponse("<h3>未找到 index.html，请确认前后端文件位于同一工程目录。</h3>", status_code=404)
        return FileResponse(index_path)

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "version": "4.0.0",
            "device": engine.device,
            "hfEndpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
            "loadedModels": engine.loaded_models_summary(),
            "historyCount": len(store.list_history()),
        }

    @app.get("/api/history")
    def list_history() -> Dict[str, Any]:
        return {"items": store.list_history()}

    @app.get("/api/packs/{pack_id}")
    def get_pack(pack_id: str) -> Dict[str, Any]:
        pack = store.load_pack(pack_id)
        if pack is None:
            raise HTTPException(status_code=404, detail="数据包不存在")
        return pack

    @app.post("/api/jobs/infer")
    def submit_infer(req: InferReq) -> Dict[str, Any]:
        valid_modes = ("all", "visdrone", "loveda", "yolo_obb", "yolo_visdrone", "fast", "segformer", "dino_sam")
        if req.mode not in valid_modes:
            raise HTTPException(status_code=400, detail=f"无效的推理模式: {req.mode}")
        job_id = jobs.submit_job(
            lat=req.lat, lon=req.lon, zone_name=req.zone_name,
            zoom=req.zoom, mode=req.mode, use_osm=req.use_osm,
            yolo_size=req.yolo_size, use_tta=req.use_tta,
            use_sam_refine=req.use_sam_refine, sam_model=req.sam_model,
        )
        return {"jobId": job_id}

    @app.post("/api/jobs/upload")
    async def submit_upload(
        file: UploadFile = File(...),
        lat: float = Form(34.7735),
        lon: float = Form(113.7220),
        zone_name: str = Form("实拍无人机正射航片"),
        mode: str = Form("all"),
        yolo_size: str = Form("l"),
        use_tta: bool = Form(True),
        use_sam_refine: bool = Form(False),
        sam_model: str = Form("sam2.1_b.pt"),
    ) -> Dict[str, Any]:
        ext = Path(file.filename or "ortho.jpg").suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"):
            raise HTTPException(status_code=400, detail="仅支持 JPG / PNG / TIF / WEBP 正射影像")
        saved = UPLOADS_DIR / f"uav_{int(time.time())}_{uuid.uuid4().hex[:6]}{ext}"
        content = await file.read()
        saved.write_bytes(content)

        job_id = jobs.submit_job(
            lat=lat, lon=lon, zone_name=zone_name, zoom=18,
            mode=mode, use_osm=False,
            yolo_size=yolo_size, use_tta=use_tta,
            use_sam_refine=use_sam_refine, sam_model=sam_model,
            local_image=str(saved),
        )
        return {"jobId": job_id, "savedFile": saved.name}

    @app.get("/api/jobs/{job_id}")
    def query_job(job_id: str) -> Dict[str, Any]:
        info = jobs.get_job(job_id)
        if info is None:
            raise HTTPException(status_code=404, detail="任务不存在")
        return info

    @app.post("/api/export-static")
    def export_static(req: ExportReq) -> Dict[str, Any]:
        try:
            return store.export_static_dist(req.pack_id)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    print("=" * 72)
    print(f"  AeroGeoSem 全栈航测平台已启动！")
    print(f"  浏览器直接打开: http://{host}:{port}/")
    print(f"  计算设备: {engine.device.upper()} | 镜像源: {os.environ.get('HF_ENDPOINT', 'huggingface.co')}")
    print(f"  数据缓存目录: {DATA_DIR}")
    print("=" * 72)
    uvicorn.run(app, host=host, port=port, log_level="info")


# ==============================================================================
# 10. CLI 命令行入口
# ==============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AeroGeoSem UAV Full-Stack Ultra-Precision (LoveDA + YOLO11l/x-OBB + SAM 2.1)")
    p.add_argument("--serve", action="store_true", help="启动全栈 FastAPI 服务 (托管 index.html + 异步推理 API)")
    p.add_argument("--host", type=str, default="127.0.0.1", help="服务监听地址")
    p.add_argument("--port", type=int, default=8008, help="服务监听端口")
    p.add_argument("--preload", choices=["all", "visdrone", "loveda", "yolo_obb", "yolo_visdrone"], default=None, help="启动时预加载权重")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="cbd", help="郑东新区预设测区")
    p.add_argument("--lat", type=float, default=None, help="自定义 WGS84 纬度")
    p.add_argument("--lon", type=float, default=None, help="自定义 WGS84 经度")
    p.add_argument("--name", type=str, default=None, help="测区名称")
    p.add_argument("--zoom", type=int, choices=[17, 18, 19], default=18, help="卫星瓦片缩放级别 (17=1.0m, 18=0.49m推荐, 19=0.24m超清)")
    p.add_argument("--image", type=str, default=None, help="本地真实无人机正射图路径")
    p.add_argument("--models", choices=["all", "visdrone", "loveda", "yolo_obb", "yolo_visdrone"], default="all", help="无人机专用模型组合")
    p.add_argument("--seg-model", type=str, default="wu-pr-gw/segformer-b2-finetuned-with-LoveDA", help="航拍语义分割模型 ID 或本地目录")
    p.add_argument("--yolo-obb", type=str, default="yolo11l-obb.pt", help="YOLO11-OBB 航拍旋转框权重路径或型号 (s/m/l/x)")
    p.add_argument("--yolo-size", choices=["s", "m", "l", "x"], default="l", help="YOLO11-OBB 规格档位 (l=高精度, x=旗舰超精)")
    p.add_argument("--yolo-visdrone", type=str, default="RISEF/yolov11s-visdrone", help="VisDrone 低空无人机 YOLO 仓库 ID 或本地 .pt 文件")
    p.add_argument("--no-tta", action="store_true", help="关闭 LoveDA 水平翻转 TTA 多视角融合")
    p.add_argument("--sam-refine", action="store_true", help="开启 Ultralytics SAM 2.1 像素级建筑屋顶边缘精修 (推荐 GPU)")
    p.add_argument("--sam-model", type=str, default="sam2.1_b.pt", help="SAM 2.1 精修权重 (sam2.1_s.pt / sam2.1_b.pt / sam2.1_l.pt)")
    p.add_argument("--no-osm", action="store_true", help="禁用服务端 OSM 矢量融合")
    p.add_argument("--device", type=str, default=None, help="强制指定 cuda / mps / cpu")
    p.add_argument("--proxy", type=str, default=None, help="HTTP 代理地址")
    p.add_argument("--tile-url", type=str, default=None, help="自定义 XYZ 卫星瓦片模板")
    p.add_argument("--hf-mirror", action="store_true", help="启用国内镜像 https://hf-mirror.com")
    p.add_argument("--output", type=str, default="zhengdong_hf_pack.json", help="离线模式输出路径")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    fetcher = GeoDataFetcher(proxy=args.proxy, tile_url=args.tile_url)
    engine = AerialPerceptionEngine(
        seg_model_id=args.seg_model,
        yolo_obb_weights=args.yolo_obb,
        yolo_visdrone_repo=args.yolo_visdrone,
        sam_weights=args.sam_model,
        device=args.device,
    )

    if args.serve:
        start_fullstack_server(
            engine, fetcher, args.host, args.port,
            preload_mode=args.preload,
            preload_yolo_size=args.yolo_size,
            preload_sam=args.sam_refine,
        )
        return

    preset = PRESETS[args.preset]
    lat = args.lat if args.lat is not None else preset["lat"]
    lon = args.lon if args.lon is not None else preset["lon"]
    name = args.name or preset["name"]

    def _cli_cb(stage: str, pct: int, msg: str) -> None:
        print(f"[{stage.upper():4s} {pct:3d}%] {msg}")

    pack = build_hf_pack(
        engine, fetcher, lat, lon, name,
        zoom=args.zoom, mode=args.models, use_osm=not args.no_osm,
        yolo_size=args.yolo_size, use_tta=not args.no_tta,
        use_sam_refine=args.sam_refine, sam_model=args.sam_model,
        local_image=args.image, cb=_cli_cb,
    )
    store = PackStore()
    store.save_pack(pack)

    out_path = Path(args.output)
    out_path.write_text(json.dumps(pack, ensure_ascii=False), encoding="utf-8")
    save_geojson_sidecar(pack, out_path.with_suffix(".geojson"))
    print(f"[完成] 输出数据包: {out_path.resolve()} ({out_path.stat().st_size / 1048576:.2f} MB)")


if __name__ == "__main__":
    main()