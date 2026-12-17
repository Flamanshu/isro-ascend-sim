import json
import math
import os
import socket
import time
import cv2
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float32MultiArray
from sensor_msgs.msg import Image
from nav_msgs.msg import Path
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker, MarkerArray
from cv_bridge import CvBridge

MAC_IP = "192.168.56.1"  # macOS vboxnet0 Host-Only IP
CMD_PORT = 5006

# Arena Geofence Limits (20m x 20m arena -> keep 2.0m safety margin from edges)
FENCE_MIN_X, FENCE_MAX_X = -8.0, 8.0
FENCE_MIN_Y, FENCE_MAX_Y = -8.0, 8.0
FENCE_MIN_Z, FENCE_MAX_Z = 0.2, 5.0

class MissionFsmNode(Node):
    def __init__(self):
        super().__init__('mission_fsm_node')
        self.bridge = CvBridge()

        self.sub_nav = self.create_subscription(Float32MultiArray, '/drone/base_nav', self.nav_cb, 10)
        self.sub_det = self.create_subscription(String, '/drone/target_detected', self.det_cb, 10)
        self.sub_img = self.create_subscription(Image, '/drone/camera/image_raw', self.img_cb, 10)

        self.pub_path = self.create_publisher(Path, '/drone/mission_path', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/drone/target_markers', 10)

        self.cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.log_dir = os.path.expanduser("~/isro-ascend-sim/logs")
        os.makedirs(self.log_dir, exist_ok=True)

        self.est_x = 0.0
        self.est_y = 0.0
        self.est_z = 0.2
        self.yaw = 0.0
        self.nav_ready = False
        self.latest_frame = None

        self.cmd_x = 0.0
        self.cmd_y = 0.0
        self.cmd_z = 0.2

        self.active_target = None
        self.det_dx = 0.0
        self.det_dy = 0.0
        self.last_det_time = 0.0
        self.center_start_time = 0.0

        self.logged_targets = {}
        self.expected_targets = 3

        # Lawnmower grid strictly inside [-6.5, +6.5]m
        self.waypoints = []
        y_lanes = [-6.0, -3.0, 0.0, 3.0, 6.0]
        for idx, wy in enumerate(y_lanes):
            if idx % 2 == 0:
                self.waypoints.extend([(-6.5, wy), (6.5, wy)])
            else:
                self.waypoints.extend([(6.5, wy), (-6.5, wy)])
        self.wp_idx = 0
        self.wp_start_time = time.time()

        self.state = "TAKEOFF"
        self.path_msg = Path()
        self.path_msg.header.frame_id = "odom"

        self.timer = self.create_timer(0.05, self.control_loop)
        self.get_logger().info(f"Mission FSM initialized with Geofence X,Y in [{FENCE_MIN_X}, {FENCE_MAX_X}]m -> TAKEOFF")

    def clamp_geofence(self):
        hit_fence = False
        clamped_x = max(FENCE_MIN_X, min(FENCE_MAX_X, self.cmd_x))
        clamped_y = max(FENCE_MIN_Y, min(FENCE_MAX_Y, self.cmd_y))
        clamped_z = max(FENCE_MIN_Z, min(FENCE_MAX_Z, self.cmd_z))
        if clamped_x != self.cmd_x or clamped_y != self.cmd_y:
            hit_fence = True
        self.cmd_x, self.cmd_y, self.cmd_z = clamped_x, clamped_y, clamped_z
        return hit_fence

    def nav_cb(self, msg):
        if len(msg.data) >= 6:
            self.est_x, self.est_y, self.est_z, self.yaw = msg.data[0], msg.data[1], msg.data[2], msg.data[3]
            self.nav_ready = True

    def img_cb(self, msg):
        self.latest_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")

    def det_cb(self, msg):
        parts = msg.data.split(",")
        if len(parts) == 4:
            name = parts[0]
            if name not in self.logged_targets:
                self.active_target = name
                self.det_dx = float(parts[2])
                self.det_dy = float(parts[3])
                self.last_det_time = time.time()

    def send_pose_cmd(self, x, y, z, yaw=0.0):
        payload = json.dumps({
            "x": round(x, 3), "y": round(y, 3), "z": round(z, 3), "yaw": round(yaw, 3)
        }).encode("utf-8")
        self.cmd_sock.sendto(payload, (MAC_IP, CMD_PORT))

    def step_toward(self, target_x, target_y, max_step=0.06):
        # Blend VIO position with commanded position so drift never causes runaway commands
        dx = target_x - self.est_x
        dy = target_y - self.est_y
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            return 0.0
        step = min(max_step, dist)
        self.cmd_x += (dx / dist) * step
        self.cmd_y += (dy / dist) * step
        return dist

    def save_snapshot(self, target_name, tx, ty, dist_base):
        if self.latest_frame is None:
            return
        snap = self.latest_frame.copy()
        cv2.putText(
            snap,
            f"{target_name} | VIO: ({tx:+.2f}, {ty:+.2f})m | Base Dist: {dist_base:.2f}m",
            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2
        )
        out_path = os.path.join(self.log_dir, f"snapshot_{target_name}")
        cv2.imwrite(out_path, snap)
        self.get_logger().info(f"Saved verification snapshot: {out_path}")

    def publish_rviz_telemetry(self):
        now = self.get_clock().now().to_msg()
        pose = PoseStamped()
        pose.header.stamp = now
        pose.header.frame_id = "odom"
        pose.pose.position.x = self.est_x
        pose.pose.position.y = self.est_y
        pose.pose.position.z = self.est_z
        self.path_msg.header.stamp = now
        self.path_msg.poses.append(pose)
        self.pub_path.publish(self.path_msg)

        markers = MarkerArray()
        for idx, (name, info) in enumerate(self.logged_targets.items()):
            m = Marker()
            m.header.stamp = now
            m.header.frame_id = "odom"
            m.ns = "detected_sites"
            m.id = idx
            m.type = Marker.CYLINDER
            m.action = Marker.ADD
            m.pose.position.x = info["x"]
            m.pose.position.y = info["y"]
            m.pose.position.z = 0.25
            m.scale.x = 0.8
            m.scale.y = 0.8
            m.scale.z = 0.5
            m.color.a = 0.9
            m.color.g = 1.0
            markers.markers.append(m)
        self.pub_markers.publish(markers)

    def control_loop(self):
        if not self.nav_ready:
            return

        if self.state == "TAKEOFF":
            if self.cmd_z < 3.0:
                self.cmd_z = min(3.0, self.cmd_z + 0.05)
            else:
                self.state = "LAWNMOWER_SEARCH"
                self.wp_start_time = time.time()
                self.get_logger().info("Altitude 3.0m reached -> State: LAWNMOWER_SEARCH")

        elif self.state == "LAWNMOWER_SEARCH":
            if self.active_target and (time.time() - self.last_det_time) < 0.5:
                self.state = "CENTER_ON_TARGET"
                self.center_start_time = time.time()
                self.get_logger().info(f"Spotted {self.active_target}! -> State: CENTER_ON_TARGET")
            elif self.wp_idx < len(self.waypoints):
                wx, wy = self.waypoints[self.wp_idx]
                dist = self.step_toward(wx, wy, max_step=0.06)
                hit_fence = self.clamp_geofence()
                timed_out = (time.time() - self.wp_start_time) > 14.0
                if dist < 0.35 or hit_fence or timed_out:
                    reason = "geofence limit" if hit_fence else ("timeout" if timed_out else "reached")
                    self.wp_idx += 1
                    self.wp_start_time = time.time()
                    self.get_logger().info(f"Waypoint {self.wp_idx}/{len(self.waypoints)} ({reason})")
            else:
                self.state = "RETURN_TO_BASE"
                self.wp_start_time = time.time()
                self.get_logger().info("Search grid complete -> State: RETURN_TO_BASE")

        elif self.state == "CENTER_ON_TARGET":
            elapsed = time.time() - self.center_start_time
            if (time.time() - self.last_det_time) > 1.5:
                self.active_target = None
                self.state = "LAWNMOWER_SEARCH"
                self.wp_start_time = time.time()
                self.get_logger().warn("Lost visual lock -> resuming LAWNMOWER_SEARCH")
            elif (abs(self.det_dx) <= 14.0 and abs(self.det_dy) <= 14.0) or elapsed > 6.0:
                self.state = "LOG_POSE"
            else:
                vx = max(-0.025, min(0.025, -0.0007 * self.det_dy))
                vy = max(-0.025, min(0.025, -0.0007 * self.det_dx))
                self.cmd_x += vx * math.cos(self.yaw) - vy * math.sin(self.yaw)
                self.cmd_y += vx * math.sin(self.yaw) + vy * math.cos(self.yaw)
                self.clamp_geofence()

        elif self.state == "LOG_POSE":
            dist_base = math.hypot(self.est_x, self.est_y)
            self.logged_targets[self.active_target] = {
                "x": round(self.est_x, 3),
                "y": round(self.est_y, 3),
                "dist_from_base": round(dist_base, 3)
            }
            self.get_logger().info(
                f"=== LOGGED SITE [{len(self.logged_targets)}/{self.expected_targets}]: {self.active_target} "
                f"at VIO=({self.est_x:+.2f}m, {self.est_y:+.2f}m), Dist from Base={dist_base:.2f}m ==="
            )
            self.save_snapshot(self.active_target, self.est_x, self.est_y, dist_base)
            self.active_target = None

            if len(self.logged_targets) >= self.expected_targets:
                self.state = "RETURN_TO_BASE"
                self.wp_start_time = time.time()
                self.get_logger().info("All 3 targets localized! -> State: RETURN_TO_BASE")
            else:
                self.state = "LAWNMOWER_SEARCH"
                self.wp_start_time = time.time()
                self.get_logger().info("Resuming -> State: LAWNMOWER_SEARCH")

        elif self.state == "RETURN_TO_BASE":
            dist_home = self.step_toward(0.0, 0.0, max_step=0.07)
            self.clamp_geofence()
            if dist_home < 0.30 or (time.time() - self.wp_start_time) > 15.0:
                self.state = "LAND"
                self.get_logger().info("Arrived above Base Station -> State: LAND")

        elif self.state == "LAND":
            if self.cmd_z > 0.2:
                self.cmd_z = max(0.2, self.cmd_z - 0.04)
            else:
                self.state = "MISSION_COMPLETE"
                report_path = os.path.join(self.log_dir, "mission_report.json")
                with open(report_path, "w") as f:
                    json.dump(self.logged_targets, f, indent=2)
                self.get_logger().info(f"=== MISSION COMPLETE: Landed at Base Station. Report saved to {report_path} ===")
                for name, info in self.logged_targets.items():
                    self.get_logger().info(
                        f"  * {name}: ({info['x']:+.2f}m, {info['y']:+.2f}m) | {info['dist_from_base']:.2f}m from Base"
                    )

        self.clamp_geofence()
        if self.state != "MISSION_COMPLETE":
            self.send_pose_cmd(self.cmd_x, self.cmd_y, self.cmd_z, 0.0)
        self.publish_rviz_telemetry()

def main():
    rclpy.init()
    node = MissionFsmNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

if __name__ == '__main__':
    main()
