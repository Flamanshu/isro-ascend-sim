import json
import math
import socket
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32MultiArray
from cv_bridge import CvBridge

class VioOdometryNode(Node):
    def __init__(self):
        super().__init__('vio_odometry_node')
        self.bridge = CvBridge()

        self.sub_img = self.create_subscription(
            Image, '/drone/camera/image_raw', self.image_callback, 10
        )

        self.pub_odom = self.create_publisher(Odometry, '/drone/vio_odom', 10)
        self.pub_nav = self.create_publisher(Float32MultiArray, '/drone/base_nav', 10)

        self.imu_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.imu_sock.bind(("0.0.0.0", 5008))
        self.imu_sock.setblocking(False)

        # Camera intrinsics matching worlds/arena.sdf (320x240, hfov=1.047 rad)
        self.fx = 320.0 / (2.0 * math.tan(1.047 / 2.0))

        self.est_x = 0.0
        self.est_y = 0.0
        self.est_z = 3.0
        self.yaw = 0.0

        self.prev_gray = None
        self.prev_pts = None
        self.frame_count = 0
        self.imu_count = 0

        cv2.namedWindow("ASCEND VIO Optical Flow", cv2.WINDOW_NORMAL)
        cv2.waitKey(1)

        self.imu_timer = self.create_timer(0.02, self.read_imu)
        self.get_logger().info("VIO Odometry Node started — waiting for /drone/camera/image_raw...")

    def read_imu(self):
        while True:
            try:
                data, _ = self.imu_sock.recvfrom(1024)
                imu = json.loads(data.decode("utf-8"))
                self.yaw = float(imu.get("yaw", self.yaw))
                self.est_z = float(imu.get("alt", self.est_z))
                self.imu_count += 1
            except BlockingIOError:
                break
            except Exception:
                break

    def image_callback(self, msg):
        if self.frame_count == 0:
            self.get_logger().info(f"First camera frame received! (IMU packets: {self.imu_count})")

        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis = frame.copy()

        tracked_count = 0

        if self.prev_gray is None or self.prev_pts is None or len(self.prev_pts) < 30:
            self.prev_pts = cv2.goodFeaturesToTrack(
                gray, maxCorners=150, qualityLevel=0.02, minDistance=10, blockSize=7
            )
        else:
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_pts, None,
                winSize=(21, 21), maxLevel=3
            )

            if next_pts is not None and status is not None:
                good_new = next_pts[status == 1]
                good_old = self.prev_pts[status == 1]
                tracked_count = len(good_new)

                if tracked_count >= 8:
                    flow = good_new - good_old
                    du = float(np.median(flow[:, 0]))
                    dv = float(np.median(flow[:, 1]))

                    dx_body = (dv / self.fx) * self.est_z
                    dy_body = (du / self.fx) * self.est_z

                    cos_y = math.cos(self.yaw)
                    sin_y = math.sin(self.yaw)
                    self.est_x += dx_body * cos_y - dy_body * sin_y
                    self.est_y += dx_body * sin_y + dy_body * cos_y

                    for new_pt, old_pt in zip(good_new, good_old):
                        nx, ny = int(new_pt[0]), int(new_pt[1])
                        ox, oy = int(old_pt[0]), int(old_pt[1])
                        cv2.line(vis, (ox, oy), (nx, ny), (0, 255, 0), 1)
                        cv2.circle(vis, (nx, ny), 2, (0, 255, 255), -1)

                self.prev_pts = good_new.reshape(-1, 1, 2)
            else:
                self.prev_pts = None

        self.prev_gray = gray

        dist_home = math.hypot(self.est_x, self.est_y)
        heading_home = math.atan2(-self.est_y, -self.est_x)

        cv2.putText(vis, f"VIO: ({self.est_x:+.2f}, {self.est_y:+.2f})m | Home: {dist_home:.2f}m | Pts: {tracked_count}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.imshow("ASCEND VIO Optical Flow", vis)
        cv2.waitKey(1)

        odom = Odometry()
        odom.header.stamp = self.get_clock().now().to_msg()
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = self.est_x
        odom.pose.pose.position.y = self.est_y
        odom.pose.pose.position.z = self.est_z
        odom.pose.pose.orientation.z = math.sin(self.yaw / 2.0)
        odom.pose.pose.orientation.w = math.cos(self.yaw / 2.0)
        self.pub_odom.publish(odom)

        nav = Float32MultiArray()
        nav.data = [self.est_x, self.est_y, self.est_z, self.yaw, dist_home, heading_home]
        self.pub_nav.publish(nav)

        self.frame_count += 1
        if self.frame_count % 5 == 0:
            self.get_logger().info(
                f"VIO Est: x={self.est_x:+.2f}m, y={self.est_y:+.2f}m | "
                f"Dist to Base: {dist_home:.2f}m (Pts={tracked_count})"
            )

def main():
    rclpy.init()
    node = VioOdometryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

if __name__ == '__main__':
    main()
