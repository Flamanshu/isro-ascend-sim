#!/usr/bin/env python3
"""ROS 2 companion node: Lawnmower search + center-hover capture + VIO overlay + deduplication."""
import json
import math
import os
import socket
import threading
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class DroneSim(Node):
    def __init__(self):
        super().__init__("drone_sim")
        self.declare_parameter("mac_ip", "192.168.56.1")
        self.declare_parameter("udp_port", 5005)
        self.declare_parameter("camera_topic", "/drone/camera/image_raw")
        self.declare_parameter("pose_topic", "/vio/pose")
        self.declare_parameter("map_size", 10.0)
        self.declare_parameter("spacing", 2.0)
        self.declare_parameter("altitude", 2.0)
        self.declare_parameter("template", os.path.expanduser("~/isro-ascend-sim/seed_images/target_1.png"))
        self.declare_parameter("output_dir", os.path.expanduser("~/isro-ascend-sim/captures"))

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", int(self.get_parameter("udp_port").value) + 1))
        self.sock.settimeout(0.5)
        threading.Thread(target=self.receive_udp, daemon=True).start()

        self.addr = (
            self.get_parameter("mac_ip").value,
            int(self.get_parameter("udp_port").value),
        )
        self.bridge = CvBridge()
        self.vio_pose = None
        self.sim_pose = (0.0, 0.0, float(self.get_parameter("altitude").value))
        self.sequence = 0
        self.output_dir = os.path.abspath(self.get_parameter("output_dir").value)
        os.makedirs(self.output_dir, exist_ok=True)

        template_path = self.get_parameter("template").value
        seed_dir = os.path.dirname(os.path.abspath(template_path))
        self.templates = {}
        for name in ["target_1_90.png", "target_2_90.png", "target_3_90.png"]:
            p = os.path.join(seed_dir, name)
            tpl = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if tpl is not None:
                self.templates[name] = tpl
        if not self.templates:
            tpl = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
            if tpl is not None:
                self.templates[os.path.basename(template_path)] = tpl

        # Mission & centering state
        self.detected_targets = set()     # Targets already centered, captured, and listed out
        self.centering_target = None      # Active target being centered before capture
        self.center_setpoint = None       # Current (x, y, z) hover setpoint while centering
        self.stable_frames = 0            # Consecutive centered frames before taking snapshot
        self.last_center_cmd_time = 0.0

        self.get_logger().info(f"Loaded {len(self.templates)} templates: {list(self.templates.keys())}")

        self.create_subscription(Image, self.get_parameter("camera_topic").value, self.on_image, 1)
        self.create_subscription(PoseStamped, self.get_parameter("pose_topic").value, self.on_pose, 10)
        self.status_pub = self.create_publisher(String, "/target_status", 10)
        self.timer = self.create_timer(0.1, self.send_waypoint)
        self.path = self.make_lawnmower(
            float(self.get_parameter("map_size").value),
            float(self.get_parameter("spacing").value),
            float(self.get_parameter("altitude").value),
        )
        self.get_logger().info(f"Lawnmower route has {len(self.path)} points; origin=start")

    @staticmethod
    def make_lawnmower(size, spacing, altitude):
        lo, hi = -size / 2 + 1.0, size / 2 - 1.0
        ys = []
        y = lo
        while y <= hi + 1e-6:
            ys.append(y)
            y += max(0.5, spacing)
        points = [(0.0, 0.0, altitude)]
        for row, y in enumerate(ys):
            xs = [lo, hi] if row % 2 == 0 else [hi, lo]
            points.extend((x, y, altitude) for x in xs)
        points.append((0.0, 0.0, altitude))
        return points

    def send_udp_setpoint(self, seq, x, y, z):
        packet = {"type": "setpoint", "seq": seq, "x": round(x, 3), "y": round(y, 3), "z": round(z, 3), "frame": "world"}
        try:
            self.sock.sendto(json.dumps(packet, separators=(",", ":")).encode(), self.addr)
        except OSError as exc:
            self.get_logger().warning(f"UDP send failed: {exc}")

    def send_waypoint(self):
        # Pause lawnmower progression while centering and hovering over a target
        if self.centering_target is not None and self.center_setpoint is not None:
            cx, cy, cz = self.center_setpoint
            self.send_udp_setpoint(-1, cx, cy, cz)
            return

        if self.sequence >= len(self.path):
            return
        x, y, z = self.path[self.sequence]
        self.send_udp_setpoint(self.sequence, x, y, z)

    def receive_udp(self):
        while rclpy.ok():
            try:
                raw, _ = self.sock.recvfrom(2048)
                packet = json.loads(raw.decode())
                if packet.get("type") == "ack" and self.centering_target is None:
                    self.sequence = max(self.sequence, int(packet.get("seq", -1)) + 1)
                elif packet.get("type") == "pose":
                    self.sim_pose = (float(packet["x"]), float(packet["y"]), float(packet["z"]))
            except (socket.timeout, ValueError, KeyError, OSError):
                continue

    def on_pose(self, msg):
        p = msg.pose.position
        self.vio_pose = (p.x, p.y, p.z)

    def current_pose(self):
        return self.vio_pose if self.vio_pose is not None else self.sim_pose

    def on_image(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        except Exception as exc:
            self.get_logger().warning(f"Camera conversion failed: {exc}")
            return

        img_h, img_w = image.shape[:2]
        cx_img, cy_img = img_w // 2, img_h // 2
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Draw camera center reticle
        cv2.drawMarker(image, (cx_img, cy_img), (255, 255, 255), cv2.MARKER_CROSS, 16, 1)

        score = 0.0
        best_name, best_loc, best_shape = None, None, None

        # Only evaluate templates NOT already detected and listed out
        for name, tpl in self.templates.items():
            if name in self.detected_targets:
                continue
            if self.centering_target is not None and name != self.centering_target:
                continue
            if gray.shape[0] >= tpl.shape[0] and gray.shape[1] >= tpl.shape[1]:
                result = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                _, s, _, loc = cv2.minMaxLoc(result)
                if s > score:
                    score, best_name, best_loc, best_shape = s, name, loc, tpl.shape

        pose_now = self.current_pose()
        vio_text = f"VIO: ({pose_now[0]:+.2f}, {pose_now[1]:+.2f}, {pose_now[2]:.2f})m"
        mode_text = f"CENTERING {self.centering_target}" if self.centering_target else f"SEARCH ({len(self.detected_targets)}/{len(self.templates)} done)"

        cv2.putText(image, f"{mode_text} | Score: {score:.2f}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1)
        cv2.putText(image, vio_text, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)

        found = score >= 0.65 and best_loc is not None
        if found:
            th, tw = best_shape
            tx_px = best_loc[0] + tw // 2
            ty_px = best_loc[1] + th // 2
            err_x_px = tx_px - cx_img
            err_y_px = ty_px - cy_img
            pixel_err = math.hypot(err_x_px, err_y_px)

            # Enter center-hover lock if newly spotted
            if self.centering_target is None:
                self.centering_target = best_name
                self.stable_frames = 0
                self.center_setpoint = (self.sim_pose[0], self.sim_pose[1], float(self.get_parameter("altitude").value))
                self.get_logger().info(f"Target spotted ({best_name}, score={score:.2f}) -> pausing search to center...")

            cv2.rectangle(image, best_loc, (best_loc[0] + tw, best_loc[1] + th), (0, 255, 0), 2)
            cv2.line(image, (cx_img, cy_img), (tx_px, ty_px), (0, 165, 255), 2)

            # Downward camera is pitched +90 deg (pitch=1.5708, yaw=0):
            # Image +X (right) -> World -Y; Image +Y (down) -> World -X
            # Focal length ~ 277 px for 320px width @ 60 deg FOV; scale = z / 277
            alt = max(0.5, self.sim_pose[2])
            meters_per_px = alt / 277.0
            now = time.time()

            if pixel_err > 14.0:
                self.stable_frames = 0
                if now - self.last_center_cmd_time > 0.25:
                    self.last_center_cmd_time = now
                    dx_world = -0.55 * err_y_px * meters_per_px
                    dy_world = -0.55 * err_x_px * meters_per_px
                    nx = max(-4.2, min(4.2, self.sim_pose[0] + dx_world))
                    ny = max(-4.2, min(4.2, self.sim_pose[1] + dy_world))
                    self.center_setpoint = (nx, ny, float(self.get_parameter("altitude").value))
                    self.send_udp_setpoint(-1, nx, ny, self.center_setpoint[2])
            else:
                # Hold position over center and wait for 3 consecutive settled frames
                self.stable_frames += 1
                if self.stable_frames >= 3:
                    # Stamp clean verification banner onto saved photo
                    cv2.rectangle(image, (0, img_h - 42), (img_w, img_h), (0, 0, 0), -1)
                    cv2.putText(
                        image,
                        f"LOCKED: {best_name[:-7]} | Score: {score:.2f}",
                        (8, img_h - 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (0, 255, 0),
                        1,
                    )
                    cv2.putText(
                        image,
                        f"{vio_text} | Err: {pixel_err:.1f}px",
                        (8, img_h - 7),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        (255, 255, 255),
                        1,
                    )
                    path = os.path.join(self.output_dir, f"{best_name[:-7]}_centered_{time.time_ns()}.jpg")
                    cv2.imwrite(path, image)

                    # Mark target as completed so return-to-base never recaptures it
                    self.detected_targets.add(best_name)
                    self.get_logger().info(
                        f"CAPTURED & LISTED OUT [{best_name}] ({len(self.detected_targets)}/{len(self.templates)}) "
                        f"at {vio_text} -> {path}"
                    )
                    self.centering_target = None
                    self.center_setpoint = None
                    self.stable_frames = 0
        else:
            # If target briefly slipped out of threshold during centering, keep holding last center_setpoint
            if self.centering_target is not None:
                self.stable_frames = 0

        status = String()
        status.data = json.dumps({
            "match": found,
            "score": round(float(score), 3),
            "pose": pose_now,
            "completed": sorted(list(self.detected_targets)),
        })
        self.status_pub.publish(status)
        cv2.imshow("OpenCV target match", image)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = DroneSim()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
