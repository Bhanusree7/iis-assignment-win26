#!/usr/bin/env python3
"""Semantic Digital Twin: approach, grasp and lift the milk, saving RGB-D images.

python sdt_pick_and_place.py            scripted run without a window
python sdt_pick_and_place.py --gui      drive with the MuJoCo sliders, press ENTER to capture
"""
import os
import sys
import time
from pathlib import Path

GUI = "--gui" in sys.argv
if not GUI and sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco

from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.adapters.multi_sim import (
    MujocoSim, MujocoActuator, MujocoCamera)
from semantic_digital_twin.world_description.world_entity import Body, PositionServo, VelocityServo
from semantic_digital_twin.world_description.connection_properties import ServoGains, VelocityServoGains
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.geometry import Scale, Box, Cylinder
try:    # newer library versions
    from krrood_image.color import Color
    rgb_color = Color.from_red_green_blue
except ImportError:    # course server version
    from semantic_digital_twin.world_description.geometry import Color
    rgb_color = Color.from_rgba
try:
    from semantic_digital_twin.world_description.shape_collection import ShapeCollection
except ImportError:
    from semantic_digital_twin.world_description.world_entity import ShapeCollection

HERE = Path(__file__).resolve().parent
CAMERA = "camera_mujoco_link_rgbd"
TABLE_TOP = 0.75
MILK_POS = (0.50, -0.80, TABLE_TOP + 0.195 / 2)
CUP_POS = (0.50, -0.55, TABLE_TOP + 0.10 / 2)
START = {"base_x_joint": -0.50, "base_y_joint": -0.80, "vertical_arm_joint": 0.65,
         "horizontal_arm_joint": 0.0, "left_finger_joint": 0.06, "right_finger_joint": 0.06}


def position(k, d, limit):
    return {"kind": "position", "stiffness": k, "damping": d, "torque_limit": limit}


def velocity(d, limit):
    return {"kind": "velocity", "damping": d, "torque_limit": limit}


# Names match the joints in new_root.urdf
ACTUATOR_PARAMS = {
    "base_x_joint": velocity(200.0, 100.0),
    "base_y_joint": velocity(200.0, 100.0),
    "base_yaw_joint": velocity(20.0, 50.0),
    "vertical_arm_joint": position(3000.0, 300.0, 100.0),
    "horizontal_arm_joint": position(1000.0, 100.0, 100.0),
    "left_finger_joint": position(1500.0, 60.0, 20.0),
    "right_finger_joint": position(1500.0, 60.0, 20.0),
    "fridge_door_joint": position(60.0, 15.0, 40.0),
    "drawer_joint": position(200.0, 40.0, 50.0),
}


def add_parametrized_actuators(world):
    dofs = {dof.name.name: dof for dof in world.degrees_of_freedom}
    missing = set(ACTUATOR_PARAMS) - set(dofs)
    assert not missing, f"joints not in URDF: {missing}"
    for joint, cfg in ACTUATOR_PARAMS.items():
        name = PrefixedName(name=f"{joint}_servo", prefix="sdt")
        if cfg["kind"] == "velocity":
            servo = VelocityServo(name=name, gains=VelocityServoGains(
                damping=cfg["damping"], torque_limit=cfg["torque_limit"]))
            servo.add_dof(dof=dofs[joint])
            actuator = MujocoActuator.create_velocity_servo(servo=servo)
        else:
            servo = PositionServo(name=name, gains=ServoGains(
                stiffness=cfg["stiffness"], damping=cfg["damping"], torque_limit=cfg["torque_limit"]))
            servo.add_dof(dof=dofs[joint])
            actuator = MujocoActuator.create_servo(servo=servo)
        servo.simulator_additional_properties.append(actuator)
        world.add_actuator(actuator=servo)


def free_body(world, name, shape):
    body = Body(name=PrefixedName(name=name, prefix="env"),
                visual=ShapeCollection(shapes=[shape]), collision=ShapeCollection(shapes=[shape]))
    connection = Connection6DoF.create_with_dofs(parent=world.root, child=body, world=world)
    world.add_connection(connection=connection)
    return connection


def build_world():
    world = URDFParser.from_file(file_path=str(HERE / "urdf_challenge" / "new_root.urdf")).create_world()
    with world.modify_world():
        milk = free_body(world, "milk_box", Box(scale=Scale(x=0.07, y=0.07, z=0.195),
                                                 color=rgb_color(red=1.0, green=0.0, blue=0.0)))
        cup = free_body(world, "blue_cup", Cylinder(width=0.08, height=0.10,
                                                    color=rgb_color(red=0.0, green=0.0, blue=1.0)))
        add_parametrized_actuators(world)
        camera_body = world.get_body_by_name(name="camera_mujoco_link")
        camera_body.simulator_additional_properties.append(
            MujocoCamera(name=CAMERA, body=camera_body, fovy=58.0, resolution=[640.0, 480.0]))
    for connection, pos in ((milk, MILK_POS), (cup, CUP_POS)):
        for axis, value in zip((connection.x, connection.y, connection.z), pos):
            world.state[axis.id].position = value
    dofs = {dof.name.name: dof for dof in world.degrees_of_freedom}
    for joint, value in START.items():
        world.state[dofs[joint].id].position = value
    world.notify_state_change()
    return world


class Robot:
    """Access to the running MuJoCo model by joint name."""

    def __init__(self, sim):
        self.model = sim.simulator._mj_model
        self.data = sim.simulator._mj_data
        self.actuator = {}
        for i in range(self.model.nu):
            joint = self.model.joint(int(self.model.actuator_trnid[i, 0])).name
            self.actuator[joint] = i

    def q(self, joint):
        return float(self.data.joint(joint).qpos[0])

    def set(self, joint, value):
        self.data.ctrl[self.actuator[joint]] = value

    def wait(self, seconds):
        end = self.data.time + seconds
        while self.data.time < end:
            time.sleep(0.005)

    def ramp(self, joint, target, seconds):
        start = float(self.data.ctrl[self.actuator[joint]])
        for i in range(1, 101):
            self.set(joint, start + (target - start) * i / 100)
            self.wait(seconds / 100)

    def drive_to(self, joint, target, speed=0.2):
        while abs(target - self.q(joint)) > 0.003:
            error = target - self.q(joint)
            self.set(joint, max(-speed, min(speed, 2.0 * error)))
            self.wait(0.02)
        self.set(joint, 0.0)

    def body_pos(self, name):
        for i in range(self.model.nbody):
            if self.model.body(i).name.endswith(name):
                return self.data.xpos[i].copy()
        raise KeyError(name)


def capture(robot, phase):
    robot.model.vis.headlight.ambient[:] = 0.5
    robot.model.vis.headlight.diffuse[:] = 0.6
    print(f"[{phase}] joints", {j: round(robot.q(j), 3) for j in robot.actuator})
    renderer = mujoco.Renderer(robot.model, height=480, width=640)
    try:
        renderer.update_scene(robot.data, camera=CAMERA)
        rgb = renderer.render().copy()
        renderer.enable_depth_rendering()
        renderer.update_scene(robot.data, camera=CAMERA)
        depth = renderer.render().copy()
    finally:
        renderer.close()
    out = HERE / "images"
    out.mkdir(exist_ok=True)
    plt.imsave(out / f"{phase}_rgb.png", rgb)
    plt.imsave(out / f"{phase}_depth.png", depth, cmap="plasma", vmin=0.1, vmax=3.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].imshow(rgb)
    axes[0].set_title(f"RGB: {phase}")
    image = axes[1].imshow(depth, cmap="plasma", vmin=0.1, vmax=3.0)
    axes[1].set_title("Depth [m]")
    for ax in axes:
        ax.axis("off")
    fig.colorbar(image, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / f"{phase}_panel.png", dpi=110)
    plt.close(fig)
    print(f"[{phase}] milk at {robot.body_pos('milk_box').round(3)}, saved images")


def start_robot(sim):
    """Call right after sim.start_simulation(): solver settings and start posture."""
    robot = Robot(sim)
    # MuJoCo's default soft friction lets a held object creep downwards
    robot.model.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    robot.model.opt.impratio = 10.0
    while robot.data.time == 0.0:
        time.sleep(0.001)
    for joint, value in START.items():  # so hold the start posture right after
        if not joint.startswith("base"):
            robot.set(joint, value)
    robot.wait(2.0)
    return robot


def main():
    sim = MujocoSim(world=build_world(), headless=not GUI)
    sim.start_simulation()                  # this resets the controls to zero
    try:
        robot = start_robot(sim)
        if GUI:
            for phase in ("approach", "grasp", "lift"):
                input(f"[{phase}] move the robot with the sliders, then press ENTER ")
                capture(robot, phase)
            return
        robot.drive_to("base_x_joint", 0.0)
        robot.wait(1.0)
        capture(robot, "approach")
        robot.ramp("horizontal_arm_joint", 0.30, 3.0)
        robot.wait(1.0)
        robot.ramp("left_finger_joint", 0.02, 1.0)
        robot.ramp("right_finger_joint", 0.02, 1.0)
        robot.wait(1.0)
        capture(robot, "grasp")
        before = robot.body_pos("milk_box")[2]
        robot.ramp("vertical_arm_joint", 0.77, 2.0)
        robot.wait(2.0)
        capture(robot, "lift")
        rise = robot.body_pos("milk_box")[2] - before
        print(f"milk lifted by {rise * 100:.1f} cm -> {'SUCCESS' if rise > 0.08 else 'FAILED'}")
    finally:
        sim.stop_simulation()


if __name__ == "__main__":
    main()
