#!/usr/bin/env python3
"""
Export a ROS1 FAST-LIO2 result bag into browser-friendly trajectory + point-cloud frames.

Expected common FAST-LIO2 outputs:
  /Odometry          nav_msgs/Odometry
  /cloud_registered  sensor_msgs/PointCloud2 (usually already in odom/map frame)
  /cloud_registered_body sensor_msgs/PointCloud2 (body-frame scan, if published)

The topic names vary by FAST-LIO2 fork and sensor configuration. Pass --odom-topic
and --cloud-topic explicitly when the bag uses different names.

Run inside a sourced ROS1 Noetic environment:
  python3 tools/ros1_bag_to_web.py --bag result.bag \
    --out slam-viewer/data/session \
    --odom-topic /Odometry --cloud-topic /cloud_registered
"""
import argparse
import array
import bisect
import csv
import json
import math
import os
import shutil
import sys

def stamp_seconds(stamp, fallback):
    try:
        value = stamp.to_sec()
        return float(value) if value > 0 else float(fallback)
    except Exception:
        return float(fallback)

def normalize_quat(q):
    x, y, z, w = q
    n = math.sqrt(x*x + y*y + z*z + w*w)
    if n < 1e-12:
        return (0.0, 0.0, 0.0, 1.0)
    return (x/n, y/n, z/n, w/n)

def quat_slerp(a, b, u):
    a = normalize_quat(a); b = normalize_quat(b)
    dot = sum(x*y for x,y in zip(a,b))
    if dot < 0:
        b = tuple(-v for v in b); dot = -dot
    if dot > 0.9995:
        return normalize_quat(tuple(x + u*(y-x) for x,y in zip(a,b)))
    theta = math.acos(max(-1.0,min(1.0,dot)))
    st = math.sin(theta)
    wa = math.sin((1-u)*theta)/st
    wb = math.sin(u*theta)/st
    return tuple(wa*x + wb*y for x,y in zip(a,b))

def quat_rotate(q, v):
    x, y, z, w = normalize_quat(q)
    vx, vy, vz = v
    # q * [v,0] * conjugate(q), expanded
    tx = 2.0*(y*vz - z*vy)
    ty = 2.0*(z*vx - x*vz)
    tz = 2.0*(x*vy - y*vx)
    return (vx + w*tx + (y*tz - z*ty),
            vy + w*ty + (z*tx - x*tz),
            vz + w*tz + (x*ty - y*tx))

def interpolate_pose(poses, times, stamp):
    if not poses:
        raise RuntimeError("No odometry poses found.")
    j = bisect.bisect_left(times, stamp)
    if j <= 0:
        return poses[0]
    if j >= len(poses):
        return poses[-1]
    a, b = poses[j-1], poses[j]
    dt = b["timestamp"] - a["timestamp"]
    u = 0.0 if dt <= 1e-9 else max(0.0,min(1.0,(stamp-a["timestamp"])/dt))
    p = {k: a[k] + u*(b[k]-a[k]) for k in ("x","y","z")}
    q = quat_slerp((a["qx"],a["qy"],a["qz"],a["qw"]),
                   (b["qx"],b["qy"],b["qz"],b["qw"]),u)
    p.update({"qx":q[0],"qy":q[1],"qz":q[2],"qw":q[3],"timestamp":stamp})
    return p

def choose_topic(topics, requested, candidates, expected_type, label):
    if requested:
        if requested not in topics:
            available = ", ".join(sorted(topics.keys()))
            raise RuntimeError("%s topic '%s' is not in bag. Available topics: %s" %
                               (label, requested, available))
        return requested
    for name in candidates:
        if name in topics and topics[name].msg_type == expected_type:
            return name
    matches = [name for name, info in topics.items() if info.msg_type == expected_type]
    if matches:
        return matches[0]
    available = ", ".join("%s (%s)" % (name, info.msg_type) for name,info in topics.items())
    raise RuntimeError("Cannot auto-detect %s topic of type %s. Topics: %s" %
                       (label, expected_type, available))

def get_cloud_points(msg, point_stride, max_points):
    from sensor_msgs import point_cloud2
    field_names = {field.name for field in msg.fields}
    intensity_name = next((n for n in ("intensity","reflectivity","reflectance") if n in field_names), None)
    names = ["x","y","z"] + ([intensity_name] if intensity_name else [])
    values = array.array("f")
    seen = 0
    for idx, point in enumerate(point_cloud2.read_points(msg, field_names=names, skip_nans=True)):
        if idx % point_stride:
            continue
        x, y, z = float(point[0]), float(point[1]), float(point[2])
        intensity = float(point[3]) if intensity_name and len(point) > 3 else 0.0
        values.extend((x,y,z,intensity))
        seen += 1
        if max_points > 0 and seen >= max_points:
            break
    return values, seen

def main():
    parser = argparse.ArgumentParser(description="Convert FAST-LIO2 ROS1 bag to a web replay dataset.")
    parser.add_argument("--bag", required=True, help="Input ROS1 .bag file")
    parser.add_argument("--out", default="slam-viewer/data/session", help="Output folder inside your website project")
    parser.add_argument("--odom-topic", default=None, help="Odometry topic, commonly /Odometry")
    parser.add_argument("--cloud-topic", default=None, help="PointCloud2 topic, commonly /cloud_registered")
    parser.add_argument("--cloud-frame", choices=("auto","world","body"), default="auto",
                        help="Coordinate frame of input clouds; auto treats *_body as body-frame and others as world-frame")
    parser.add_argument("--every-n-frames", type=int, default=1, help="Export one scan every N cloud messages")
    parser.add_argument("--point-stride", type=int, default=3, help="Keep one point out of every N points")
    parser.add_argument("--max-points", type=int, default=10000, help="Maximum exported points per scan; 0 means unlimited")
    parser.add_argument("--max-frames", type=int, default=0, help="Maximum exported frames; 0 means unlimited")
    parser.add_argument("--trajectory-step", type=int, default=1, help="Keep one odometry pose every N samples in trajectory.csv")
    args = parser.parse_args()

    if args.every_n_frames < 1 or args.point_stride < 1 or args.trajectory_step < 1:
        parser.error("--every-n-frames, --point-stride and --trajectory-step must be >= 1")
    try:
        import rosbag
        from sensor_msgs.msg import PointCloud2
        from nav_msgs.msg import Odometry
    except ImportError as exc:
        raise SystemExit("ROS1 Python modules are not available. Source /opt/ros/noetic/setup.bash and your catkin workspace first. Details: %s" % exc)

    if not os.path.isfile(args.bag):
        raise SystemExit("Bag file does not exist: %s" % args.bag)

    print("[1/4] Inspecting bag topics…")
    bag = rosbag.Bag(args.bag, "r")
    topic_info = bag.get_type_and_topic_info().topics
    topics = {
        "odom": choose_topic(topic_info, args.odom_topic, ("/Odometry","/odom","/aft_mapped_to_init"),
                             "nav_msgs/Odometry","Odometry"),
        "cloud": choose_topic(topic_info, args.cloud_topic,
                              ("/cloud_registered","/cloud_registered_body","/laser_cloud_map","/cloud"),
                              "sensor_msgs/PointCloud2","PointCloud2")
    }
    cloud_frame = args.cloud_frame
    if cloud_frame == "auto":
        cloud_frame = "body" if topics["cloud"].rstrip("/").endswith("_body") else "world"
    print("  Odometry:", topics["odom"])
    print("  Point cloud:", topics["cloud"])
    print("  Input cloud frame:", cloud_frame)

    print("[2/4] Reading odometry…")
    poses = []
    for topic, msg, bag_time in bag.read_messages(topics=[topics["odom"]]):
        pose = msg.pose.pose
        stamp = stamp_seconds(msg.header.stamp, bag_time.to_sec())
        q = normalize_quat((pose.orientation.x,pose.orientation.y,pose.orientation.z,pose.orientation.w))
        poses.append({"timestamp":stamp,"x":pose.position.x,"y":pose.position.y,"z":pose.position.z,
                      "qx":q[0],"qy":q[1],"qz":q[2],"qw":q[3]})
    poses.sort(key=lambda p:p["timestamp"])
    if not poses:
        bag.close()
        raise SystemExit("No Odometry messages found on %s." % topics["odom"])
    pose_times = [p["timestamp"] for p in poses]
    t0 = min(poses[0]["timestamp"], poses[-1]["timestamp"])
    print("  Odometry samples:", len(poses))

    out_dir = os.path.abspath(args.out)
    frames_dir = os.path.join(out_dir,"frames")
    os.makedirs(frames_dir,exist_ok=True)
    for old in os.listdir(frames_dir):
        if old.endswith(".bin"):
            os.remove(os.path.join(frames_dir,old))

    print("[3/4] Exporting point-cloud frames…")
    frame_meta = []
    cloud_seen = 0
    exported = 0
    for topic, msg, bag_time in bag.read_messages(topics=[topics["cloud"]]):
        cloud_seen += 1
        if (cloud_seen-1) % args.every_n_frames:
            continue
        stamp = stamp_seconds(msg.header.stamp, bag_time.to_sec())
        pose = interpolate_pose(poses,pose_times,stamp)
        points, count = get_cloud_points(msg,args.point_stride,args.max_points)
        if count == 0:
            continue
        if cloud_frame == "body":
            transformed = array.array("f")
            for i in range(0,len(points),4):
                xyz = quat_rotate((pose["qx"],pose["qy"],pose["qz"],pose["qw"]),
                                  (points[i],points[i+1],points[i+2]))
                transformed.extend((xyz[0]+pose["x"],xyz[1]+pose["y"],xyz[2]+pose["z"],points[i+3]))
            points = transformed
        if sys.byteorder != "little":
            points.byteswap()
        name = "frame_%06d.bin" % exported
        with open(os.path.join(frames_dir,name),"wb") as f:
            points.tofile(f)
        frame_meta.append({
            "file":"frames/"+name,
            "timestamp":stamp,
            "time":stamp-t0,
            "point_count":count,
            "pose":{k:pose[k] for k in ("x","y","z","qx","qy","qz","qw")}
        })
        exported += 1
        if exported % 100 == 0:
            print("  exported %d frames…" % exported)
        if args.max_frames and exported >= args.max_frames:
            break
    bag.close()
    if not frame_meta:
        raise SystemExit("No valid point-cloud frames were exported. Check the selected cloud topic and PointCloud2 fields x/y/z.")

    print("[4/4] Writing trajectory and manifest…")
    trajectory_path = os.path.join(out_dir,"trajectory.csv")
    with open(trajectory_path,"w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["time","timestamp","x","y","z","qx","qy","qz","qw"])
        for i,p in enumerate(poses):
            if i % args.trajectory_step: continue
            writer.writerow([p["timestamp"]-t0,p["timestamp"],p["x"],p["y"],p["z"],p["qx"],p["qy"],p["qz"],p["qw"]])

    manifest = {
        "schema_version":1,
        "algorithm":"FAST-LIO2",
        "synthetic":False,
        "coordinate_frame":"FAST-LIO2 odom/map local frame",
        "cloud_source_frame":cloud_frame,
        "odom_topic":topics["odom"],
        "cloud_topic":topics["cloud"],
        "trajectory":"trajectory.csv",
        "point_format":"float32 little-endian x,y,z,intensity (16 bytes per point)",
        "frame_count":len(frame_meta),
        "trajectory_count":len(poses[::args.trajectory_step]),
        "duration":frame_meta[-1]["time"],
        "frames":frame_meta
    }
    with open(os.path.join(out_dir,"manifest.json"),"w",encoding="utf-8") as f:
        json.dump(manifest,f,ensure_ascii=False,separators=(",",":"))
    total_points=sum(frame["point_count"] for frame in frame_meta)
    print("Done.")
    print("  Output:",out_dir)
    print("  Frames:",len(frame_meta))
    print("  Total exported scan points:",total_points)
    print("  Next: copy/upload the contents of this folder to slam-viewer/data/session/ in your GitHub Pages repository.")

if __name__ == "__main__":
    main()
