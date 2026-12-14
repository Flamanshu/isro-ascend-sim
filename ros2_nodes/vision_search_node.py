import os
import socket
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge

class VisionSearchNode(Node):
    def __init__(self):
        super().__init__('vision_search_node')
        self.bridge = CvBridge()
        self.pub_img = self.create_publisher(Image, '/drone/camera/image_raw', 10)
        self.pub_det = self.create_publisher(String, '/drone/target_detected', 10)

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 5007))
        self.sock.setblocking(False)

        # Initialize ORB detector and Brute-Force Hamming matcher
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)

        # Load seed target images and precompute their ORB descriptors
        seed_dir = os.path.expanduser("~/isro-ascend-sim/seed_images")
        self.targets = {}
        for fname in sorted(os.listdir(seed_dir)):
            if fname.endswith(".png"):
                img = cv2.imread(os.path.join(seed_dir, fname), cv2.IMREAD_GRAYSCALE)
                kp, des = self.orb.detectAndCompute(img, None)
                self.targets[fname] = {"img": img, "kp": kp, "des": des}
                self.get_logger().info(f"Loaded seed target: {fname} ({len(kp)} keypoints)")

        self.timer = self.create_timer(0.03, self.process_frame)

    def process_frame(self):
        latest_packet = None
        while True:
            try:
                latest_packet, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                break

        if latest_packet is None:
            return

        np_arr = np.frombuffer(latest_packet, dtype=np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        # Publish standard ROS 2 Image message
        self.pub_img.publish(self.bridge.cv2_to_imgmsg(frame, encoding="bgr8"))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        kp_frame, des_frame = self.orb.detectAndCompute(gray, None)

        h, w = gray.shape
        cx_img, cy_img = w // 2, h // 2
        best_target = None
        best_matches = []

        if des_frame is not None and len(kp_frame) > 10:
            for name, data in self.targets.items():
                if data["des"] is None:
                    continue
                matches = self.bf.knnMatch(data["des"], des_frame, k=2)
                # Lowe's ratio test to filter false matches
                good = [m for m, n in matches if len((m, n)) == 2 and m.distance < 0.75 * n.distance]
                if len(good) > len(best_matches):
                    best_matches = good
                    best_target = name

        display = frame.copy()
        cv2.line(display, (cx_img - 15, cy_img), (cx_img + 15, cy_img), (255, 255, 255), 1)
        cv2.line(display, (cx_img, cy_img - 15), (cx_img, cy_img + 15), (255, 255, 255), 1)

        if best_target and len(best_matches) >= 15:
            pts = np.float32([kp_frame[m.trainIdx].pt for m in best_matches])
            tx, ty = int(np.mean(pts[:, 0])), int(np.mean(pts[:, 1]))
            dx, dy = tx - cx_img, ty - cy_img

            for pt in pts:
                cv2.circle(display, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)
            cv2.circle(display, (tx, ty), 8, (0, 0, 255), 2)
            cv2.putText(display, f"MATCH: {best_target} ({len(best_matches)} pts) dx={dx} dy={dy}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            det_msg = String()
            det_msg.data = f"{best_target},{len(best_matches)},{dx},{dy}"
            self.pub_det.publish(det_msg)

        cv2.imshow("ASCEND Downward Camera (OpenCV ORB)", display)
        cv2.waitKey(1)

def main():
    rclpy.init()
    node = VisionSearchNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
