import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped

class VioPoseRelay(Node):
    def __init__(self):
        super().__init__('vio_pose_relay')
        self.pub = self.create_publisher(PoseStamped, '/vio/pose', 10)
        self.sub = self.create_subscription(Odometry, '/drone/vio_odom', self.cb, 10)

    def cb(self, msg):
        out = PoseStamped()
        out.header = msg.header
        out.pose = msg.pose.pose
        self.pub.publish(out)

def main():
    rclpy.init()
    node = VioPoseRelay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()

if __name__ == '__main__':
    main()
