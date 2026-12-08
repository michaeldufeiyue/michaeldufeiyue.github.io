#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 /path/to/fastlio_result.bag [output-directory]"
  exit 2
fi
BAG="$1"
OUT="${2:-slam-viewer/data/session}"
source /opt/ros/noetic/setup.bash
# Source your own catkin workspace if needed:
# source ~/catkin_ws/devel/setup.bash
python3 tools/ros1_bag_to_web.py --bag "$BAG" --out "$OUT" \
  --odom-topic /Odometry --cloud-topic /cloud_registered \
  --cloud-frame world --point-stride 3 --max-points 10000
