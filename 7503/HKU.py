#!/usr/bin/env python3
"""
HKU.py  -  DASE7503 Assignment, Question 1
ROS2 Jazzy + turtlesim: control the turtle to draw the path "HKU".
Method
------
* The turtle is driven ONLY through /turtle1/cmd_vel (geometry_msgs/Twist);
  the feedback comes from /turtle1/pose (turtlesim/Pose).
* Every segment is executed with a simple "rotate -> move" go-to-point
  controller (proportional control on heading and on distance).
* The pen is switched on/off with the /turtle1/set_pen service, so the
  turtle can jump between strokes without drawing.
* The letters are described as a list of strokes (polylines) in metres,
  using the dimensions of the figure: 10 m wide, 9 m high.

Geometry of the figure (origin = lower-left corner of the "H")
    H : left vertical x = 0, cross bar at y = 4.5, right leg x = 3.2
    K : stem x = 3.2 (shared with the H), arms from (3.2, 4.5) to (6.5, 9) and (6.5, 0)
    U : left stroke x = 6.5, bottom y = 0, right stroke x = 10
"""

import math

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from turtlesim.msg import Pose
from turtlesim.srv import SetPen

# --------------------------------------------------------------------------
# 1. Path definition (metres)
# --------------------------------------------------------------------------
W, H = 10.0, 9.0        # total width / height of "HKU" (from the figure)
X_STEM = 3.2            # H right leg = K stem
X_U = 6.5               # left stroke of the U = end of the K arms
Y_MID = 4.5             # height of the H cross bar / K junction

# The turtlesim window is about 11.09 m x 11.09 m, so the 10 m x 9 m drawing
# is shifted to keep it inside the window.
X0, Y0 = 0.5, 1.0

# Each stroke is a polyline: the turtle travels to the first point with the pen
# UP, then draws through the remaining points with the pen DOWN.
STROKES = [
    # 1) H : left vertical
    [(0.0, 0.0), (0.0, H)],
    # 2) H : cross bar
    [(0.0, Y_MID), (X_STEM, Y_MID)],
    # 3) H right leg / K stem
    [(X_STEM, H), (X_STEM, 0.0)],
    # 4) K lower arm, K upper arm, U left stroke (closes the triangle),
    #    U bottom, U right stroke
    [(X_U, 0.0), (X_STEM, Y_MID), (X_U, H), (X_U, 0.0), (W, 0.0), (W, H)],
]


def build_waypoints():
    """Convert the strokes to a flat list of (x, y, pen_down) way-points."""
    waypoints = []
    for stroke in STROKES:
        x, y = stroke[0]
        waypoints.append((X0 + x, Y0 + y, False))      # travel, pen up
        for x, y in stroke[1:]:
            waypoints.append((X0 + x, Y0 + y, True))   # draw, pen down
    return waypoints


# --------------------------------------------------------------------------
# 2. Controller parameters
# --------------------------------------------------------------------------
CONTROL_DT = 0.02       # s, control loop period (50 Hz)
K_LIN = 2.0             # P gain on distance      [1/s]
K_ANG = 4.0             # P gain on heading error [1/s]
MAX_V, MIN_V = 3.0, 0.15    # m/s
MAX_W = 3.0             # rad/s
DIST_TOL = 0.01         # m   - way-point reached
ANG_TOL = 0.002         # rad - heading aligned
PEN_COLOR = (255, 255, 255)
PEN_WIDTH = 3


def clamp(value, low, high):
    return max(low, min(high, value))


def normalize_angle(angle):
    """Wrap an angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


# --------------------------------------------------------------------------
# 3. ROS2 node
# --------------------------------------------------------------------------
class HKUDrawer(Node):
    def __init__(self):
        super().__init__('hku_drawer')

        self.cmd_pub = self.create_publisher(Twist, '/turtle1/cmd_vel', 10)
        self.create_subscription(Pose, '/turtle1/pose', self.pose_callback, 10)
        self.pen_client = self.create_client(SetPen, '/turtle1/set_pen')

        while rclpy.ok() and not self.pen_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for /turtle1/set_pen (is turtlesim_node running?) ...')

        self.pose = None
        self.pen_future = None
        self.waypoints = build_waypoints()
        self.index = 0
        self.state = 'ROTATE'       # ROTATE -> SET_PEN -> MOVE -> (next way-point)
        self.done = False

        self.timer = self.create_timer(CONTROL_DT, self.control_loop)
        self.get_logger().info(f'Drawing "HKU" with {len(self.waypoints)} way-points ...')

    # ---- helpers ---------------------------------------------------------
    def pose_callback(self, msg):
        self.pose = msg

    def publish_cmd(self, linear=0.0, angular=0.0):
        cmd = Twist()
        cmd.linear.x = float(linear)
        cmd.angular.z = float(angular)
        self.cmd_pub.publish(cmd)

    def stop(self):
        self.publish_cmd(0.0, 0.0)

    def request_pen(self, pen_down):
        req = SetPen.Request()
        req.r, req.g, req.b = PEN_COLOR
        req.width = PEN_WIDTH
        req.off = 0 if pen_down else 1
        self.pen_future = self.pen_client.call_async(req)

    # ---- main control loop ----------------------------------------------
    def control_loop(self):
        if self.pose is None or self.done:
            return

        if self.index >= len(self.waypoints):
            self.stop()
            self.done = True
            self.get_logger().info('Finished drawing "HKU".')
            return

        tx, ty, pen_down = self.waypoints[self.index]
        dx, dy = tx - self.pose.x, ty - self.pose.y
        dist = math.hypot(dx, dy)
        heading_err = normalize_angle(math.atan2(dy, dx) - self.pose.theta)

        if self.state == 'ROTATE':
            if dist < DIST_TOL:                      # already at the way-point
                self.index += 1
            elif abs(heading_err) < ANG_TOL:         # aligned -> set pen, then go
                self.stop()
                self.request_pen(pen_down)
                self.state = 'SET_PEN'
            else:
                self.publish_cmd(0.0, clamp(K_ANG * heading_err, -MAX_W, MAX_W))

        elif self.state == 'SET_PEN':
            if self.pen_future is not None and self.pen_future.done():
                self.state = 'MOVE'

        elif self.state == 'MOVE':
            if dist < DIST_TOL:                      # way-point reached
                self.stop()
                self.index += 1
                self.state = 'ROTATE'
            else:
                v = clamp(K_LIN * dist, MIN_V, MAX_V)
                # small heading correction keeps the line straight;
                # switched off very close to the target (bearing gets noisy)
                w = K_ANG * heading_err if dist > 0.1 else 0.0
                self.publish_cmd(v, clamp(w, -MAX_W, MAX_W))


def main(args=None):
    rclpy.init(args=args)
    node = HKUDrawer()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
