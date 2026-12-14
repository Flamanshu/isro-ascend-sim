import base64
import json
import socket
import subprocess
import threading
import time
import cv2
import numpy as np

VM_IP = "192.168.56.2"  # Update if your Ubuntu VM IP differs
CAM_PORT = 5007
CMD_PORT = 5006
CAM_TOPIC = "/drone/camera/image"

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("0.0.0.0", CMD_PORT))
sock.setblocking(False)

latest_pose = None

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
    last_sent = None
    while True:
        if latest_pose is not None and latest_pose != last_sent:
            last_sent = dict(latest_pose)
            x, y, z = last_sent["x"], last_sent["y"], last_sent["z"]
            req = f'name: "ascend_drone", position: {{x: {x:.3f}, y: {y:.3f}, z: {z:.3f}}}'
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

threading.Thread(target=cmd_listener, daemon=True).start()
threading.Thread(target=pose_executor, daemon=True).start()

print(f"Streaming compressed camera frames to {VM_IP}:{CAM_PORT}...")

proc = subprocess.Popen(
    ["gz", "topic", "-e", "-t", CAM_TOPIC, "--json-output"],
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
        w, h = msg["width"], msg["height"]
        raw_bytes = base64.b64decode(msg["data"])
        img = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((h, w, 3))
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        ok, jpg = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        if ok and len(jpg) < 60000:
            sock.sendto(jpg.tobytes(), (VM_IP, CAM_PORT))
    except Exception:
        pass
