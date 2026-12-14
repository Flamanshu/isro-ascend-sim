import base64
import json
import math
import socket
import subprocess
import threading
import time
import cv2
import numpy as np

VM_IP = "192.168.56.2"  # Match your working Ubuntu VM IP
CMD_PORT = 5006
CAM_PORT = 5007
IMU_PORT = 5008

CAM_TOPIC = "/drone/camera/image"
IMU_TOPIC = "/drone/imu"

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", CMD_PORT))
sock.setblocking(False)

latest_pose = None
current_z = 3.0

def quat_to_yaw(x, y, z, w):
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)

def cmd_listener():
    global latest_pose
    while True:
        try:
            data, _ = sock.recvfrom(1024)
            latest_pose = json.loads(data.decode("utf-8"))
        except BlockingIOError:
            time.sleep(0.005)
        except Exception:
            pass

def pose_executor():
    global current_z
    last_sent = None
    while True:
        if latest_pose is not None and latest_pose != last_sent:
            last_sent = dict(latest_pose)
            x, y, z = last_sent["x"], last_sent["y"], last_sent["z"]
            yaw = last_sent.get("yaw", 0.0)
            current_z = z
            qz = math.sin(yaw / 2.0)
            qw = math.cos(yaw / 2.0)
            req = (
                f'name: "ascend_drone", '
                f'position: {{x: {x:.3f}, y: {y:.3f}, z: {z:.3f}}}, '
                f'orientation: {{x: 0.0, y: 0.0, z: {qz:.4f}, w: {qw:.4f}}}'
            )
            subprocess.run(
                [
                    "gz", "service", "-s", "/world/isro_arena/set_pose",
                    "--reqtype", "gz.msgs.Pose",
                    "--reptype", "gz.msgs.Boolean",
                    "--timeout", "100",
                    "--req", req
                ],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
        time.sleep(0.05)

def imu_streamer():
    proc = subprocess.Popen(
        ["gz", "topic", "-e", "-t", IMU_TOPIC, "--json-output"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1
    )
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
            q = msg.get("orientation", {})
            yaw = quat_to_yaw(q.get("x", 0.0), q.get("y", 0.0), q.get("z", 0.0), q.get("w", 1.0))
            ang = msg.get("angular_velocity", {})
            lin = msg.get("linear_acceleration", {})
            payload = json.dumps({
                "yaw": yaw,
                "wz": ang.get("z", 0.0),
                "ax": lin.get("x", 0.0),
                "ay": lin.get("y", 0.0),
                "alt": current_z
            }).encode("utf-8")
            sock.sendto(payload, (VM_IP, IMU_PORT))
        except Exception:
            pass

threading.Thread(target=cmd_listener, daemon=True).start()
threading.Thread(target=pose_executor, daemon=True).start()
threading.Thread(target=imu_streamer, daemon=True).start()

print(f"Streaming Camera ({CAM_PORT}) + IMU ({IMU_PORT}) to {VM_IP}...", flush=True)

cam_proc = subprocess.Popen(
    ["gz", "topic", "-e", "-t", CAM_TOPIC, "--json-output"],
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
    text=True,
    bufsize=1
)

for line in cam_proc.stdout:
    line = line.strip()
    if not line:
        continue
    try:
        msg = json.loads(line)
        w, h = int(msg["width"]), int(msg["height"])
        raw_bytes = base64.b64decode(msg["data"])
        img = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((h, w, 3))
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        ok, jpg = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok and len(jpg) < 60000:
            sock.sendto(jpg.tobytes(), (VM_IP, CAM_PORT))
    except Exception:
        pass
