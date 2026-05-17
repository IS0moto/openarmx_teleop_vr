import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, Vector3
from std_msgs.msg import Float32, Bool
import socket
import struct

class OpenArmVRBridge(Node):
    def __init__(self):
        super().__init__('openarm_vr_bridge')
        
        # Parameters
        self.declare_parameter('listen_ip', '0.0.0.0')
        self.declare_parameter('listen_port', 54002)
        self.declare_parameter('frame_id', 'world')
        
        self.listen_ip = self.get_parameter('listen_ip').value
        self.listen_port = self.get_parameter('listen_port').value
        self.frame_id = self.get_parameter('frame_id').value
        
        # ROS 2 Publishers
        self.left_pose_pub = self.create_publisher(PoseStamped, '/vr/left/pose_relative', 10)
        self.right_pose_pub = self.create_publisher(PoseStamped, '/vr/right/pose_relative', 10)
        self.left_absolute_pose_pub = self.create_publisher(PoseStamped, '/vr/left/pose_absolute', 10)
        self.right_absolute_pose_pub = self.create_publisher(PoseStamped, '/vr/right/pose_absolute', 10)
        self.head_pose_pub = self.create_publisher(PoseStamped, '/vr/head/pose', 10)
        
        self.left_grip_pub = self.create_publisher(Float32, '/vr/left/grip', 10)
        self.right_grip_pub = self.create_publisher(Float32, '/vr/right/grip', 10)
        self.left_trigger_pub = self.create_publisher(Float32, '/vr/left/trigger', 10)
        self.right_trigger_pub = self.create_publisher(Float32, '/vr/right/trigger', 10)

        self.left_thumbstick_pub = self.create_publisher(Vector3, '/vr/left/thumbstick', 10)
        self.right_thumbstick_pub = self.create_publisher(Vector3, '/vr/right/thumbstick', 10)

        # Buttons
        self.right_button_b_pub = self.create_publisher(Bool, '/vr/right/button_b', 10)
        self.right_button_a_pub = self.create_publisher(Bool, '/vr/right/button_a', 10)
        self.left_button_x_pub = self.create_publisher(Bool, '/vr/left/button_x', 10)
        self.left_button_y_pub = self.create_publisher(Bool, '/vr/left/button_y', 10)
        self.right_button_menu_pub = self.create_publisher(Bool, '/vr/right/button_menu', 10)
        self.left_button_menu_pub = self.create_publisher(Bool, '/vr/left/button_menu', 10)
        
        # State latching to prevent chattering
        self.btn_state = {
            'a': False,
            'b': False,
            'x': False,
            'y': False,
            'right_menu': False,
            'left_menu': False,
        }

        # UDP Socket
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((self.listen_ip, self.listen_port))
        self.sock.setblocking(False)
        
        self.get_logger().info(f"Listening for VR data on {self.listen_ip}:{self.listen_port}")

        # Timer for polling UDP
        self.timer = self.create_timer(0.001, self.receive_udp)

        # Current VrRelativeTeleopPacketV2 from quest2_openxr_logger/include/vr_protocol.hpp.
        # The relative ROS topics intentionally use the HMD-yaw based deltas so the IK
        # mapper sees controller motion in the operator-facing frame instead of room/world axes.
        self.packet_format_v2 = (
            "<IHHId "
            "3f 4f "
            "3f 4f 3f 4f 3f 4f f f 2f B "
            "3f 4f 3f 4f 3f 4f f f 2f B "
            "H I"
        )
        self.packet_size_v2 = struct.calcsize(self.packet_format_v2)
        self.MAGIC = 0x3252564F  # 'OVR2'
        self.received_packet_count = 0

    def receive_udp(self):
        try:
            while True:
                data, addr = self.sock.recvfrom(512)
                if len(data) < self.packet_size_v2:
                    continue

                magic, version, packet_size = struct.unpack_from("<IHH", data, 0)
                if magic != self.MAGIC or version != 2:
                    continue
                if packet_size != self.packet_size_v2:
                    self.get_logger().warn(
                        f"Unsupported VR packet size {packet_size}; expected {self.packet_size_v2}",
                        throttle_duration_sec=2.0,
                    )
                    continue

                unpacked = struct.unpack(self.packet_format_v2, data[:self.packet_size_v2])
                packet = self._decode_v2_packet(unpacked)
                if self.received_packet_count == 0:
                    self.get_logger().info(
                        f"First VR packet received from {addr[0]}:{addr[1]} "
                        f"(size={packet_size} bytes)"
                    )
                self.received_packet_count += 1

                now = self.get_clock().now().to_msg()

                # Publish Poses
                msg_l = PoseStamped()
                msg_l.header.stamp = now
                msg_l.header.frame_id = self.frame_id
                msg_l.pose.position.x, msg_l.pose.position.y, msg_l.pose.position.z = packet["left_pos"]
                msg_l.pose.orientation.x, msg_l.pose.orientation.y, msg_l.pose.orientation.z, msg_l.pose.orientation.w = packet["left_rot"]
                self.left_pose_pub.publish(msg_l)

                msg_r = PoseStamped()
                msg_r.header.stamp = now
                msg_r.header.frame_id = self.frame_id
                msg_r.pose.position.x, msg_r.pose.position.y, msg_r.pose.position.z = packet["right_pos"]
                msg_r.pose.orientation.x, msg_r.pose.orientation.y, msg_r.pose.orientation.z, msg_r.pose.orientation.w = packet["right_rot"]
                self.right_pose_pub.publish(msg_r)

                msg_h = PoseStamped()
                msg_h.header.stamp = now
                msg_h.header.frame_id = self.frame_id
                msg_h.pose.position.x, msg_h.pose.position.y, msg_h.pose.position.z = packet["hmd_pos"]
                msg_h.pose.orientation.x, msg_h.pose.orientation.y, msg_h.pose.orientation.z, msg_h.pose.orientation.w = packet["hmd_rot"]
                self.head_pose_pub.publish(msg_h)

                msg_l_abs = PoseStamped()
                msg_l_abs.header.stamp = now
                msg_l_abs.header.frame_id = self.frame_id
                msg_l_abs.pose.position.x, msg_l_abs.pose.position.y, msg_l_abs.pose.position.z = packet["left_abs_pos"]
                msg_l_abs.pose.orientation.x, msg_l_abs.pose.orientation.y, msg_l_abs.pose.orientation.z, msg_l_abs.pose.orientation.w = packet["left_abs_rot"]
                self.left_absolute_pose_pub.publish(msg_l_abs)

                msg_r_abs = PoseStamped()
                msg_r_abs.header.stamp = now
                msg_r_abs.header.frame_id = self.frame_id
                msg_r_abs.pose.position.x, msg_r_abs.pose.position.y, msg_r_abs.pose.position.z = packet["right_abs_pos"]
                msg_r_abs.pose.orientation.x, msg_r_abs.pose.orientation.y, msg_r_abs.pose.orientation.z, msg_r_abs.pose.orientation.w = packet["right_abs_rot"]
                self.right_absolute_pose_pub.publish(msg_r_abs)

                # Publish Grips and Triggers
                self.left_grip_pub.publish(Float32(data=float(packet["left_grip"])))
                self.right_grip_pub.publish(Float32(data=float(packet["right_grip"])))
                self.left_trigger_pub.publish(Float32(data=float(packet["left_trigger"])))
                self.right_trigger_pub.publish(Float32(data=float(packet["right_trigger"])))

                self.left_thumbstick_pub.publish(
                    Vector3(x=float(packet["left_thumbstick"][0]), y=float(packet["left_thumbstick"][1]), z=0.0)
                )
                self.right_thumbstick_pub.publish(
                    Vector3(x=float(packet["right_thumbstick"][0]), y=float(packet["right_thumbstick"][1]), z=0.0)
                )

                r_btns = packet["right_buttons"]
                l_btns = packet["left_buttons"]
                cur_a = bool(r_btns & 0x01)
                cur_b = bool(r_btns & 0x02)
                cur_x = bool(l_btns & 0x01)
                cur_y = bool(l_btns & 0x02)
                cur_right_menu = bool(r_btns & 0x04)
                cur_left_menu = bool(l_btns & 0x04)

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
                if cur_right_menu != self.btn_state['right_menu']:
                    self.right_button_menu_pub.publish(Bool(data=cur_right_menu))
                    self.btn_state['right_menu'] = cur_right_menu
                if cur_left_menu != self.btn_state['left_menu']:
                    self.left_button_menu_pub.publish(Bool(data=cur_left_menu))
                    self.btn_state['left_menu'] = cur_left_menu

        except BlockingIOError:
            if self.received_packet_count == 0:
                self.get_logger().warn(
                    f"No VR UDP packets received yet on {self.listen_ip}:{self.listen_port}",
                    throttle_duration_sec=2.0,
                )
            pass
        except Exception as e:
            self.get_logger().error(f"Error in UDP receive: {e}")

    def _decode_v2_packet(self, unpacked):
        return {
            "left_pos": unpacked[19:22],
            "left_rot": unpacked[22:26],
            "right_pos": unpacked[45:48],
            "right_rot": unpacked[48:52],
            "hmd_pos": unpacked[5:8],
            "hmd_rot": unpacked[8:12],
            "left_grip": unpacked[33],
            "left_trigger": unpacked[34],
            "left_thumbstick": unpacked[35:37],
            "left_buttons": unpacked[37],
            "right_grip": unpacked[59],
            "right_trigger": unpacked[60],
            "right_thumbstick": unpacked[61:63],
            "right_buttons": unpacked[63],
            "left_abs_pos": unpacked[26:29],
            "left_abs_rot": unpacked[29:33],
            "right_abs_pos": unpacked[52:55],
            "right_abs_rot": unpacked[55:59],
        }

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
