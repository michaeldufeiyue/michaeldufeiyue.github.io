# FAST-LIO2 SLAM Motion Viewer

This folder contains an offline browser replay UI for FAST-LIO2 results. The browser renders:
- accumulated point-cloud scans as they are replayed,
- the full odometry trajectory,
- a sensor/body marker with its quaternion orientation,
- XYZ position and Roll/Pitch/Yaw telemetry,
- play/pause/stop, frame stepping, timeline seeking and playback speed.

## A. Try the viewer immediately

No ROS installation is needed to test the website. Deploy this repository to GitHub Pages and open:

`https://YOUR-USERNAME.github.io/slam-viewer/`

The viewer starts with a **synthetic demo dataset**. This is only UI test data, not a real sensor measurement.

For local testing from the repository root:

```bash
python3 -m http.server 8000
```

Open `http://localhost:8000/slam-viewer/`.

## B. Make sure the bag contains FAST-LIO2 outputs

There are two different bag types:

1. **Result bag** — already contains `/Odometry` and `/cloud_registered` (or equivalent). Run the exporter directly.
2. **Raw sensor bag** — contains only LiDAR and IMU input topics. First replay it through FAST-LIO2 and record the FAST-LIO2 outputs into a second bag.

FAST-LIO2's exact LiDAR and IMU input topic names depend on the selected sensor/configuration. The FAST-LIO2 configuration identifies `lid_topic` and `imu_topic`; the result topics commonly used by this viewer are `/Odometry` and `/cloud_registered`. Check the actual bag before running:

```bash
rosbag info input.bag
```

If this bag only has raw sensor topics, start FAST-LIO2 using the launch/configuration matching the sensor, then play and record:

Terminal 1 — run FAST-LIO2 (example only; choose the launch file matching your LiDAR):

```bash
source /opt/ros/noetic/setup.bash
source ~/catkin_ws/devel/setup.bash
roslaunch fast_lio mapping_avia.launch
```

Terminal 2 — play the raw bag:

```bash
source /opt/ros/noetic/setup.bash
rosbag play input.bag --clock
```

Terminal 3 — record the produced odometry and registered cloud (start recording after FAST-LIO2 is running):

```bash
source /opt/ros/noetic/setup.bash
rosbag record -O fastlio_result.bag /Odometry /cloud_registered
```

When replay has completed, stop the recorder with Ctrl-C. If your FAST-LIO2 build publishes a different odometry or registered-cloud topic, substitute the actual topic names from `rostopic list` and `rosbag info`.

For some Livox configurations, FAST-LIO2 expects the Livox custom message with per-point timestamps; the original project documentation notes the sensor/driver configuration requirements. Check the configuration and data format before remapping or recording.

## C. Convert the result bag

Run inside Ubuntu with ROS1 Noetic and the relevant message packages sourced:

```bash
cd /path/to/your/researcher-github-pages
source /opt/ros/noetic/setup.bash
# If your FAST-LIO2 workspace provides packages or overlays:
source ~/catkin_ws/devel/setup.bash

python3 tools/ros1_bag_to_web.py \
  --bag /path/to/fastlio_result.bag \
  --out slam-viewer/data/session \
  --odom-topic /Odometry \
  --cloud-topic /cloud_registered \
  --cloud-frame world \
  --every-n-frames 1 \
  --point-stride 3 \
  --max-points 10000
```

Options:
- `--odom-topic`: nav_msgs/Odometry topic (commonly `/Odometry`).
- `--cloud-topic`: sensor_msgs/PointCloud2 topic (commonly `/cloud_registered`).
- `--cloud-frame auto|world|body`:
  - `world`: points are already in the FAST-LIO2 odom/map frame. This is the usual choice for `/cloud_registered`.
  - `body`: points are expressed in the sensor/body frame; the script transforms each scan into the odom/map frame using the interpolated odometry pose. Use this for a body-frame scan topic such as `/cloud_registered_body` only after verifying its semantics in your FAST-LIO2 build.
  - `auto`: treats topic names ending in `_body` as body-frame and other names as world-frame.
- `--every-n-frames`: export one cloud message every N messages.
- `--point-stride`: keep one point out of every N points in each scan.
- `--max-points`: maximum exported points per scan; set `0` for no cap.
- `--max-frames`: optional cap on number of exported frames.
- `--trajectory-step`: keep one odometry pose every N samples in trajectory.csv.

Start with `--point-stride 3` and `--max-points 5000` for a first test. Increase density gradually. The exporter writes:
- `manifest.json` — dataset metadata and per-frame pose/time/index.
- `trajectory.csv` — timestamp, XYZ and quaternion.
- `frames/frame_XXXXXX.bin` — little-endian float32 tuples `(x,y,z,intensity)`.

The exporter uses nearest-bracket interpolation for position and quaternion SLERP for attitude, then transforms body-frame points into the odometry frame when requested. It does not run FAST-LIO2 itself; it exports already computed FAST-LIO2 outputs.

## D. Publish the real dataset on GitHub Pages

After conversion, copy the generated files into the repository at:

```text
slam-viewer/
└── data/
    └── session/
        ├── manifest.json
        ├── trajectory.csv
        └── frames/
            ├── frame_000000.bin
            ├── frame_000001.bin
            └── ...
```

Commit and push these files to your GitHub repository. In the SLAM viewer, select **我的 FAST-LIO2 数据** / **My FAST-LIO2 data** and click **加载数据集** / **Load dataset**.

Do not upload the original `.bag` file to the Pages website. Upload only the downsampled web export. For large datasets, host the binary frame files on a static object store/CDN and adjust the `file` paths in `manifest.json` (CORS must allow your site).

## E. Coordinate and interpretation notes

- The viewer preserves the FAST-LIO2 local odom/map coordinates. The displayed XYZ values are **not automatically longitude/latitude/ellipsoidal height**.
- In `world` cloud mode, point coordinates are used as-is. Confirm that the cloud's `header.frame_id` and the odometry pose are in the same world/map coordinate system before export.
- In `body` cloud mode, each point is rotated and translated by the interpolated odometry pose. Confirm that the cloud is truly body-frame and that the pose refers to the matching body frame.
- Quaternion storage is ROS order `(qx,qy,qz,qw)`. The browser computes displayed ZYX-style roll, pitch and yaw from the quaternion. Angle conventions depend on the underlying frame convention.
- The browser shows an accumulated downsampled point map and the current scan. It is intended for research communication, not precision metrology or quantitative point-cloud inspection.

## F. Troubleshooting

**No Odometry topic found**
- Run `rosbag info your.bag` and pass the correct `--odom-topic`.
- The exporter currently expects `nav_msgs/Odometry`. A bag containing only `nav_msgs/Path` needs a separate path converter.

**No PointCloud2 topic found**
- Pass a topic whose type is `sensor_msgs/PointCloud2`.
- This exporter currently expects PointCloud2 fields `x`, `y`, `z` and optionally `intensity` / `reflectivity` / `reflectance`. A Livox `CustomMsg` raw input topic is not the converted registered scan output.

**The cloud and trajectory do not align**
- Check the cloud `header.frame_id`, odometry `header.frame_id`, topic selection and `--cloud-frame`.
- Use `world` for already registered global clouds; use `body` only for local/body-frame scans.
- Ensure the bag contains consistent timestamps. The script interpolates the odometry pose at each cloud timestamp.

**The viewer says it cannot load frames**
- Ensure `manifest.json`, `trajectory.csv` and the `frames/` directory were uploaded and their paths/case match.
- Test with a local HTTP server; do not open the HTML file directly as `file://`.
- Browser developer tools → Network can show missing `.bin` files or CDN errors.

## G. References

- FAST-LIO / FAST-LIO2 upstream repository: https://github.com/hku-mars/FAST_LIO
- ROS1 rosbag API: http://wiki.ros.org/rosbag/Code%20API
- Three.js: https://threejs.org/
