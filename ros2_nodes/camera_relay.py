import socket
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

class CameraRelay(Node):
    def __init__(self):
        super().__init__('camera_relay')
        self.bridge = CvBridge()
        self.pub = self.create_publisher(Image, '/drone/camera/image_raw', 1)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("0.0.0.0", 5007))
        self.sock.setblocking(False)
        self.create_timer(0.02, self.tick)

    def tick(self):
        pkt = None
        while True:
            try:
                pkt, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
        if pkt is None:
            return
        frame = cv2.imdecode(np.frombuffer(pkt, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            self.pub.publish(self.bridge.cv2_to_imgmsg(frame, encoding="bgr8"))

def main():
    rclpy.init()
    node = CameraRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

if __name__ == '__main__':
    main()
