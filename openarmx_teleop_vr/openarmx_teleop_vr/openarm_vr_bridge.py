import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float32, Bool
import socket
import struct
import numpy as np

class OpenArmVRBridge(Node):
    def __init__(self):
        super().__init__('openarm_vr_bridge')
        
        # Parameters
        self.declare_parameter('listen_ip', '127.0.0.1')
        self.declare_parameter('listen_port', 54002)
        self.declare_parameter('frame_id', 'world')
        
        self.listen_ip = self.get_parameter('listen_ip').value
        self.listen_port = self.get_parameter('listen_port').value
        self.frame_id = self.get_parameter('frame_id').value
        
        # ROS 2 Publishers
        self.left_pose_pub = self.create_publisher(PoseStamped, '/vr/left/pose_relative', 10)
        self.right_pose_pub = self.create_publisher(PoseStamped, '/vr/right/pose_relative', 10)
        self.head_pose_pub = self.create_publisher(PoseStamped, '/vr/head/pose', 10)
        
        self.left_grip_pub = self.create_publisher(Float32, '/vr/left/grip', 10)
        self.right_grip_pub = self.create_publisher(Float32, '/vr/right/grip', 10)
        self.left_trigger_pub = self.create_publisher(Float32, '/vr/left/trigger', 10)
        self.right_trigger_pub = self.create_publisher(Float32, '/vr/right/trigger', 10)

        # Buttons
        self.right_button_b_pub = self.create_publisher(Bool, '/vr/right/button_b', 10)
        self.right_button_a_pub = self.create_publisher(Bool, '/vr/right/button_a', 10)
        self.left_button_x_pub = self.create_publisher(Bool, '/vr/left/button_x', 10)
        self.left_button_y_pub = self.create_publisher(Bool, '/vr/left/button_y', 10)
        
        # State latching to prevent chattering
        self.btn_state = {
            'a': False, 'b': False, 'x': False, 'y': False
        }

        # UDP Socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.listen_ip, self.listen_port))
        self.sock.setblocking(False)
        
        self.get_logger().info(f"Listening for VR data on {self.listen_ip}:{self.listen_port}")

        # Timer for polling UDP
        self.timer = self.create_timer(0.001, self.receive_udp)

        # Packet format V2 (124 bytes)
        self.packet_format_v2 = "<IHHId 3f 4f 3f 4f 3f 4f ffff I"
        self.packet_size_v2 = struct.calcsize(self.packet_format_v2)
        
        # New V2 with buttons (128 bytes)
        self.packet_format_v2_new = "<IHHId 3f 4f 3f 4f 3f 4f ffff BBH I"
        self.packet_size_v2_new = struct.calcsize(self.packet_format_v2_new)
        self.MAGIC = 0x3252564F  # 'OVR2'

    def receive_udp(self):
        try:
            while True:
                data, addr = self.sock.recvfrom(512)
                if len(data) < self.packet_size_v2:
                    continue
                
                # Check actual size to determine format
                if len(data) >= self.packet_size_v2_new:
                    unpacked = struct.unpack(self.packet_format_v2_new, data[:self.packet_size_v2_new])
                    has_buttons = True
                else:
                    unpacked = struct.unpack(self.packet_format_v2, data[:self.packet_size_v2])
                    has_buttons = False
                
                magic = unpacked[0]
                version = unpacked[1]
                
                if magic != self.MAGIC or version != 2:
                    continue
                
                # Extract fields
                seq = unpacked[3]
                
                right_pos = unpacked[5:8]
                right_rot = unpacked[8:12]
                
                left_pos = unpacked[12:15]
                left_rot = unpacked[15:19]
                
                hmd_pos = unpacked[19:22]
                hmd_rot = unpacked[22:26]
                
                right_grip = unpacked[26]
                left_grip = unpacked[27]
                right_trigger = unpacked[28]
                left_trigger = unpacked[29]

                now = self.get_clock().now().to_msg()

                # Publish Poses
                msg_l = PoseStamped()
                msg_l.header.stamp = now
                msg_l.header.frame_id = self.frame_id
                msg_l.pose.position.x, msg_l.pose.position.y, msg_l.pose.position.z = left_pos
                msg_l.pose.orientation.x, msg_l.pose.orientation.y, msg_l.pose.orientation.z, msg_l.pose.orientation.w = left_rot
                self.left_pose_pub.publish(msg_l)

                msg_r = PoseStamped()
                msg_r.header.stamp = now
                msg_r.header.frame_id = self.frame_id
                msg_r.pose.position.x, msg_r.pose.position.y, msg_r.pose.position.z = right_pos
                msg_r.pose.orientation.x, msg_r.pose.orientation.y, msg_r.pose.orientation.z, msg_r.pose.orientation.w = right_rot
                self.right_pose_pub.publish(msg_r)

                msg_h = PoseStamped()
                msg_h.header.stamp = now
                msg_h.header.frame_id = self.frame_id
                msg_h.pose.position.x, msg_h.pose.position.y, msg_h.pose.position.z = hmd_pos
                msg_h.pose.orientation.x, msg_h.pose.orientation.y, msg_h.pose.orientation.z, msg_h.pose.orientation.w = hmd_rot
                self.head_pose_pub.publish(msg_h)

                # Publish Grips and Triggers
                self.left_grip_pub.publish(Float32(data=float(left_grip)))
                self.right_grip_pub.publish(Float32(data=float(right_grip)))
                self.left_trigger_pub.publish(Float32(data=float(left_trigger)))
                self.right_trigger_pub.publish(Float32(data=float(right_trigger)))

                # Publish Buttons if available
                if has_buttons:
                    r_btns = unpacked[30]
                    l_btns = unpacked[31]
                    
                    cur_a = bool(r_btns & 0x01)
                    cur_b = bool(r_btns & 0x02)
                    cur_x = bool(l_btns & 0x01)
                    cur_y = bool(l_btns & 0x02)


                    # Publish only on change
                    if cur_a != self.btn_state['a']:
                        self.right_button_a_pub.publish(Bool(data=cur_a))
                        self.btn_state['a'] = cur_a
                    if cur_b != self.btn_state['b']:
                        self.right_button_b_pub.publish(Bool(data=cur_b))
                        self.btn_state['b'] = cur_b
                    if cur_x != self.btn_state['x']:
                        self.left_button_x_pub.publish(Bool(data=cur_x))
                        self.btn_state['x'] = cur_x
                    if cur_y != self.btn_state['y']:
                        self.left_button_y_pub.publish(Bool(data=cur_y))
                        self.btn_state['y'] = cur_y

        except BlockingIOError:
            pass
        except Exception as e:
            self.get_logger().error(f"Error in UDP receive: {e}")

def main(args=None):
    rclpy.init(args=args)
    node = OpenArmVRBridge()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == '__main__':
    main()
