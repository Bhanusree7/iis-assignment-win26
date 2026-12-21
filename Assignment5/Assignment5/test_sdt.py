"""Headless tests of the Semantic Digital Twin. No MuJoCo window is opened.

    python -m pytest test_sdt.py -v
"""
import contextlib
import shutil
import subprocess
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest

import sdt_pick_and_place as sdt

URDF = sdt.HERE / "urdf_challenge" / "new_root.urdf"


@contextlib.contextmanager
def running_robot():
    sim = sdt.MujocoSim(world=sdt.build_world(), headless=True)
    sim.start_simulation()
    try:
        yield sdt.start_robot(sim)
    finally:
        sim.stop_simulation()


@pytest.fixture
def robot():
    with running_robot() as r:
        yield r


def go_to_milk_and_grasp(r):
    r.drive_to("base_x_joint", 0.0)
    r.wait(1.0)
    r.ramp("horizontal_arm_joint", 0.30, 3.0)
    r.wait(1.0)
    r.ramp("left_finger_joint", 0.02, 1.0)
    r.ramp("right_finger_joint", 0.02, 1.0)
    r.wait(1.0)


def render(r, depth=False):
    renderer = mujoco.Renderer(r.model, height=480, width=640)
    try:
        if depth:
            renderer.enable_depth_rendering()
        renderer.update_scene(r.data, camera=sdt.CAMERA)
        return renderer.render().copy()
    finally:
        renderer.close()


def upright(r, name):
    """Cosine of the tilt angle of a body (1 = upright)."""
    body = next(i for i in range(r.model.nbody) if r.model.body(i).name.endswith(name))
    return float(r.data.xmat[body].reshape(3, 3)[2, 2])


# ---------- model ----------

def test_urdf_is_a_single_tree():
    root = ET.parse(URDF).getroot()
    links = {link.get("name") for link in root.findall("link")}
    children = [joint.find("child").get("link") for joint in root.findall("joint")]
    assert len(children) == len(set(children))
    assert len(links - set(children)) == 1


@pytest.mark.skipif(shutil.which("xacro") is None, reason="xacro not installed")
def test_urdf_matches_xacro():
    new = subprocess.check_output(["xacro", "root.xacro"], cwd=URDF.parent, text=True)
    canonical = lambda text: ET.canonicalize(text, strip_text=True)
    assert canonical(new) == canonical(URDF.read_text())


def test_every_joint_has_an_actuator_and_camera_exists(robot):
    assert set(robot.actuator) == set(sdt.ACTUATOR_PARAMS)
    assert mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_CAMERA, sdt.CAMERA) >= 0


# ---------- world at rest ----------

def test_objects_rest_on_the_table(robot):
    robot.wait(2.0)
    for name, expected in (("milk_box", sdt.MILK_POS), ("blue_cup", sdt.CUP_POS)):
        assert np.allclose(robot.body_pos(name), expected, atol=0.01), name
        assert upright(robot, name) > 0.99


def test_robot_holds_start_posture(robot):
    robot.wait(2.0)
    for joint, value in sdt.START.items():
        assert robot.q(joint) == pytest.approx(value, abs=0.02), joint


# ---------- every actuator ----------

@pytest.mark.parametrize("joint, target", [
    ("vertical_arm_joint", 0.20), ("vertical_arm_joint", 0.80),
    ("horizontal_arm_joint", 0.60), ("left_finger_joint", 0.0),
    ("right_finger_joint", 0.0), ("fridge_door_joint", -1.20), ("drawer_joint", 0.25),
])
def test_position_joint_reaches_target(robot, joint, target):
    robot.ramp(joint, target, 3.0)
    robot.wait(3.0)
    assert robot.q(joint) == pytest.approx(target, abs=0.03)


@pytest.mark.parametrize("joint, speed", [
    ("base_x_joint", -0.2), ("base_y_joint", 0.2), ("base_yaw_joint", 0.5),
])
def test_base_drives_and_stops(robot, joint, speed):
    start = robot.q(joint)
    robot.set(joint, speed)
    robot.wait(2.0)
    robot.set(joint, 0.0)
    robot.wait(1.0)
    stopped = robot.q(joint)
    robot.wait(1.0)
    assert (stopped - start) * np.sign(speed) > 0.5 * abs(speed)
    assert robot.q(joint) == pytest.approx(stopped, abs=0.02)


# ---------- perception ----------

def test_camera_sees_the_milk(robot):
    rgb = render(robot).astype(int)
    red = (rgb[..., 0] > 40) & (rgb[..., 0] > 2 * rgb[..., 1]) & (rgb[..., 0] > 2 * rgb[..., 2])
    assert red.sum() > 500
    distance = np.median(render(robot, depth=True)[red])
    assert 0.5 < distance < 2.0


# ---------- manipulation ----------

def test_pick_hold_and_place_back(robot):
    cup_before = robot.body_pos("blue_cup")
    start = robot.body_pos("milk_box")
    go_to_milk_and_grasp(robot)
    assert np.allclose(robot.body_pos("milk_box"), start, atol=0.01), "moved during approach"

    robot.ramp("vertical_arm_joint", 0.77, 2.0)
    robot.wait(2.0)
    lifted = robot.body_pos("milk_box")[2]
    assert lifted - start[2] > 0.10, "not lifted"
    robot.wait(5.0)
    assert lifted - robot.body_pos("milk_box")[2] < 0.01, "slipping"
    assert upright(robot, "milk_box") > 0.95

    robot.ramp("vertical_arm_joint", 0.65, 2.0)
    robot.wait(1.0)
    robot.ramp("left_finger_joint", 0.06, 1.0)
    robot.ramp("right_finger_joint", 0.06, 1.0)
    robot.ramp("horizontal_arm_joint", 0.0, 3.0)
    robot.wait(1.0)
    assert np.allclose(robot.body_pos("milk_box"), start, atol=0.02), "not placed back"
    assert upright(robot, "milk_box") > 0.99
    assert np.allclose(robot.body_pos("blue_cup"), cup_before, atol=0.01), "cup disturbed"


def test_weak_grip_does_not_lift(monkeypatch):
    """Negative control: 2 N per finger cannot carry the carton."""
    for finger in ("left_finger_joint", "right_finger_joint"):
        monkeypatch.setitem(sdt.ACTUATOR_PARAMS, finger,
                            {**sdt.ACTUATOR_PARAMS[finger], "torque_limit": 2.0})
    with running_robot() as r:
        start = r.body_pos("milk_box")[2]
        go_to_milk_and_grasp(r)
        r.ramp("vertical_arm_joint", 0.77, 2.0)
        r.wait(2.0)
        assert r.body_pos("milk_box")[2] - start < 0.05
