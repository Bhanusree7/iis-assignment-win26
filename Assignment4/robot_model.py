"""Shared model of the planar mobile manipulator (Tutorial 4, Parts 2-4).
Frame: x forward, y up, angles counter-clockwise from +x. Units: SI."""
import numpy as np

G = 9.81
# --- parameters from the task sheet -------------------------------------
W_BASE, H_BASE, M_BASE, R_W = 0.50, 0.25, 25.0, 0.10
SHOULDER_OFFSET = np.array([0.15, 0.45])      # relative to (x_base, 0)
L1, L2, LG = 0.45, 0.40, 0.12
M1, M2, MG = 3.0, 2.0, 0.5
H_TABLE, X_TABLE = 0.72, 1.25
MILK_W, MILK_H, MILK_M = 0.08, 0.20, 1.06
MILK_POS = np.array([1.48, 0.82])
MU_DRY, MU_WET, K_OBJ, DD_MAX = 0.35, 0.18, 800.0, 0.030


def shoulder(x_base):
    return np.array([x_base + SHOULDER_OFFSET[0], SHOULDER_OFFSET[1]])


def fk(x_base, q):
    """TCP pose [x, y, phi] and the joint positions (shoulder, elbow, wrist, tcp)."""
    q1, q2, q3 = q
    s = shoulder(x_base)
    e = s + L1 * np.array([np.cos(q1), np.sin(q1)])
    w = e + L2 * np.array([np.cos(q1 + q2), np.sin(q1 + q2)])
    t = w + LG * np.array([np.cos(q1 + q2 + q3), np.sin(q1 + q2 + q3)])
    return np.array([t[0], t[1], q1 + q2 + q3]), (s, e, w, t)


def jacobian(q):
    q1, q2, q3 = q
    a1, a12, a123 = q1, q1 + q2, q1 + q2 + q3
    s1, s12, s123 = np.sin(a1), np.sin(a12), np.sin(a123)
    c1, c12, c123 = np.cos(a1), np.cos(a12), np.cos(a123)
    return np.array([
        [-L1*s1 - L2*s12 - LG*s123, -L2*s12 - LG*s123, -LG*s123],
        [ L1*c1 + L2*c12 + LG*c123,  L2*c12 + LG*c123,  LG*c123],
        [1.0, 1.0, 1.0]])


def ik_horizontal(x_base, target_xy, phi=0.0, elbow="up"):
    """Analytic IK. 'up' means q2 < 0 (convention of the task sheet)."""
    s = shoulder(x_base)
    w = np.array([target_xy[0] - LG*np.cos(phi), target_xy[1] - LG*np.sin(phi)])
    d = w - s
    r2 = d @ d
    c2 = (r2 - L1**2 - L2**2) / (2*L1*L2)
    if abs(c2) > 1:
        return None, np.sqrt(r2)
    q2 = -np.arccos(c2) if elbow == "up" else np.arccos(c2)
    q1 = np.arctan2(d[1], d[0]) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    q3 = phi - q1 - q2
    return np.array([q1, q2, q3]), np.sqrt(r2)


def gravity_torques(q, payload=0.0):
    """Point-mass model: each link mass sits at the distal end of its link.
    payload (kg) is a point mass at the TCP. Torque about each joint = sum m*g*horizontal lever arm."""
    _, (s, e, w, t) = fk(0.0, q)
    masses_pts = [(M1, e), (M2, w), (MG, t)]
    if payload:
        masses_pts.append((payload, t))
    joints = [s, e, w]
    first_mass = [0, 1, 2]    # first moving mass index that is distal to joint i
    tau = np.zeros(3)
    for i, j in enumerate(joints):
        for k, (m, p) in enumerate(masses_pts):
            if k >= first_mass[i]:
                tau[i] += m * G * (p[0] - j[0])
    return tau
