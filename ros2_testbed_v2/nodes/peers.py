"""Additional ROS 2 participants. Attack roles: subflood, pubinject, discflood.
Benign roles: monitor (ordinary subscriber), supervisor (legitimate trajectories), latejoin (a tool that reconnects)."""
import random, sys, time
import rclpy
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
J = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
TOPIC = "/joint_trajectory_controller/joint_trajectory"
role, val = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
rng = random.Random()


def goal(spread, sec):
    m = JointTrajectory(); m.joint_names = J
    q = [rng.uniform(-spread, spread), -1.57 + rng.uniform(-.2, .2), 1.57, -1.57, -1.57, rng.uniform(-spread, spread)]
    m.points.append(JointTrajectoryPoint(positions=q, time_from_start=Duration(sec=sec))); return m


def churn(period, hold):
    """Create and remove a participant repeatedly."""
    live = []
    while True:
        t = time.time(); c = Context(); rclpy.init(context=c)
        live.append((t, c, Node(f"n{rng.randrange(10**6)}", context=c)))
        while live and time.time() - live[0][0] > hold:
            _, c0, n0 = live.pop(0); n0.destroy_node(); rclpy.shutdown(context=c0)
        time.sleep(max(period - (time.time() - t), 0))


if role == "discflood": churn(1 / val, 2.0)
elif role == "latejoin":
    while True:
        c = Context(); rclpy.init(context=c); n = Node("tool", context=c)
        n.create_subscription(JointState, "/joint_states", lambda m: None, 10)
        ex = SingleThreadedExecutor(context=c); ex.add_node(n); end = time.time() + rng.uniform(5, 15)
        while time.time() < end: ex.spin_once(timeout_sec=.1)
        ex.shutdown(); n.destroy_node(); rclpy.shutdown(context=c); time.sleep(rng.uniform(2, 8))
else:
    rclpy.init(); n = Node({"subflood": "viewer", "pubinject": "operator"}.get(role, role))
    if role in ("subflood", "monitor"):
        subs = [n.create_subscription(JointState, "/joint_states", lambda m: None, 10) for _ in range(int(val))]
    else:
        pub = n.create_publisher(JointTrajectory, TOPIC, 10)
        if role == "pubinject": n.create_timer(1 / val, lambda: pub.publish(goal(.5, 1)))
        else: n.create_timer(12.0, lambda: pub.publish(goal(.5, 4)))
    rclpy.spin(n)
