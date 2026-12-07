"""Run every computation of Assignment 4 (writes the figures into ./figures)."""
import subprocess, sys
for f in ("part1_control_demos.py", "part2_kinematics.py", "part3_dynamics.py", "part4_grasping.py"):
    print("=" * 30, f, "=" * 30)
    subprocess.run([sys.executable, f], check=True)
