"""Part 2 (E5-E8): FK, IK, Jacobian velocity control, singularity + wheel compensation."""
import numpy as np, sympy as sp
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from robot_model import *

np.set_printoptions(precision=4, suppress=True)
deg = np.degrees
R = {}


def draw_scene(ax, x_base, q, milk=MILK_POS, title="", color="C0", ghost=False):
    _, pts = fk(x_base, q)
    P = np.array(pts)
    a = 0.35 if ghost else 1.0
    ax.add_patch(Rectangle((x_base - W_BASE/2, R_W), W_BASE, H_BASE, fc="0.75", ec="k", alpha=a))
    for dx in (-0.18, 0.18):
        ax.add_patch(Circle((x_base + dx, R_W), R_W, fc="0.3", ec="k", alpha=a))
    ax.add_patch(Rectangle((x_base - W_BASE/2, R_W + H_BASE), W_BASE, SHOULDER_OFFSET[1] - R_W - H_BASE + 0.0001,
                           fc="0.85", ec="none", alpha=0))
    ax.plot(P[:, 0], P[:, 1], "-o", color=color, lw=4, ms=7, alpha=a)
    ax.plot(*P[-1], "r*", ms=14, alpha=a)
    ax.set_aspect("equal"); ax.grid(alpha=.3); ax.set_title(title, fontsize=10)


def draw_env(ax, milk, shelf=False):
    ax.add_patch(Rectangle((X_TABLE, H_TABLE - 0.04), 1.0, 0.04, fc="#c8a46e", ec="k"))        # kitchen table top
    for lx in (X_TABLE + 0.02, X_TABLE + 0.92):
        ax.add_patch(Rectangle((lx, 0), 0.06, H_TABLE - 0.04, fc="#a8844e", ec="k"))           # legs
    if shelf:                                                                                    # lower shelf (assumed) holding the deep carton
        ax.add_patch(Rectangle((X_TABLE, milk[1] - MILK_H/2 - 0.02), 1.0, 0.02, fc="#a8844e", ec="k"))
    ax.add_patch(Rectangle((milk[0] - MILK_W/2, milk[1] - MILK_H/2), MILK_W, MILK_H, fc="white", ec="b", lw=2))
    ax.axhline(0, color="k", lw=2)
    ax.set_xlim(-0.4, 2.3); ax.set_ylim(-0.05, 1.5)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")


# ------------------------------------------------------------------ E5 FK (symbolic)
xb, q1s, q2s, q3s = sp.symbols("x_base q1 q2 q3")
xs_ = xb + sp.Rational(15, 100); ys_ = sp.Rational(45, 100)
xt = xs_ + sp.Rational(45,100)*sp.cos(q1s) + sp.Rational(40,100)*sp.cos(q1s+q2s) + sp.Rational(12,100)*sp.cos(q1s+q2s+q3s)
yt = ys_ + sp.Rational(45,100)*sp.sin(q1s) + sp.Rational(40,100)*sp.sin(q1s+q2s) + sp.Rational(12,100)*sp.sin(q1s+q2s+q3s)
print("E5  FK symbolic:\n x_tcp =", xt, "\n y_tcp =", yt, "\n phi_g = q1+q2+q3")
Jsym = sp.Matrix([xt, yt, q1s+q2s+q3s]).jacobian([q1s, q2s, q3s])
print("E7  J(q) symbolic:"); sp.pprint(sp.simplify(Jsym))
print("    det J (symbolic) =", sp.simplify(Jsym.det()), " -> L1*L2*sin(q2) = 0.18 sin(q2)")
q0 = np.zeros(3)
pose0, _ = fk(0.30, q0)
print("    sanity: q=0, x_base=0.30 -> TCP pose =", pose0)

# ------------------------------------------------------------------ E6 IK
print("\nE6  (a) reachability with x_base = 0.30 m")
s0 = shoulder(0.30); w_star = MILK_POS - np.array([LG, 0.0])
d0 = np.linalg.norm(w_star - s0)
print(f"    shoulder = {s0}, wrist* = {w_star}, distance = {d0:.4f} m, max reach L1+L2 = {L1+L2:.2f} m"
      f"  -> {'REACHABLE' if d0 <= L1+L2 else 'NOT reachable (short by %.4f m)' % (d0-L1-L2)}")
R["dist0"] = d0
q_sol, d1 = ik_horizontal(0.55, MILK_POS, 0.0, "up")
print(f"E6  (b) x_base = 0.55: shoulder = {shoulder(0.55)}, wrist-distance = {d1:.4f} m")
print(f"    cos(q2) = {((d1**2-L1**2-L2**2)/(2*L1*L2)):.4f}")
print(f"    elbow-up : q1 = {deg(q_sol[0]):.3f} deg, q2 = {deg(q_sol[1]):.3f} deg, q3 = {deg(q_sol[2]):.3f} deg")
q_dn, _ = ik_horizontal(0.55, MILK_POS, 0.0, "down")
print(f"    elbow-down (for comparison): {np.round(deg(q_dn),3)} deg")
pose_chk, pts = fk(0.55, q_sol)
print("    FK check:", pose_chk, " (target 1.48, 0.82, 0)")
# collision sanity: wrist/elbow heights and gripper vs table top
P = np.array(pts)
print(f"    elbow = {P[1]}, wrist = {P[2]}; elbow & forearm stay above table top (y>0.72)?",
      "elbow y=%.3f" % P[1][1], "(table x starts at 1.25, elbow x=%.3f -> clear of table)" % P[1][0])
R["q_e6"] = q_sol

# ------------------------------------------------------------------ E7 joint velocity
J = jacobian(q_sol)
xdot = np.array([0.15, 0.0, 0.0])
qdot = np.linalg.solve(J, xdot)
print("\nE7  J(q*) =\n", J)
print(f"    det J = {np.linalg.det(J):.5f} (analytic L1 L2 sin q2 = {L1*L2*np.sin(q_sol[1]):.5f}), cond = {np.linalg.cond(J):.2f}")
print(f"    qdot = {qdot} rad/s = {deg(qdot)} deg/s")
print("    check J@qdot =", J @ qdot)
R["J"] = J; R["qdot"] = qdot

# ------------------------------------------------------------------ E8 singularity
print("\nE8  deeper carton at (1.67, 0.45), x_base = 0.30")
tgt = np.array([1.67, 0.45]); s0 = shoulder(0.30)
w2 = tgt - np.array([LG, 0]); dd = np.linalg.norm(w2 - s0)
print(f"    wrist* = {w2}, distance from shoulder = {dd:.3f} m  vs  L1+L2 = {L1+L2:.2f} m")
print(f"    max TCP x with arm fully stretched (q=0): {fk(0.30, q0)[0][0]:.3f} m -> carton is {tgt[0]-fk(0.30,q0)[0][0]:.3f} m beyond reach")
print("    => cos(q2) = %.3f > 1: no IK solution. The closest the arm can get is the fully stretched pose" %
      ((dd**2-L1**2-L2**2)/(2*L1*L2)))
print("       q = (0,0,0): boundary singularity, because det J = L1 L2 sin(q2) = 0.")
Jb = jacobian(q0)
print("    J(0,0,0) =\n", Jb, "\n    det =", np.linalg.det(Jb), " rank =", np.linalg.matrix_rank(Jb))
U, S, Vt = np.linalg.svd(Jb[:2, :])
print("    singular values of the 2x3 positional block:", S)
# x-velocity capability near singularity: q2 = -eps
for eps in (30, 10, 3, 1, 0.1):
    qe = np.array([np.radians(eps)*0 + 0.0, -np.radians(eps), 0.0])
    # keep phi=0 with q3 = +eps, q1 = +eps*L2/(L1+L2)-style tracking; use IK at the same wrist height
    Je = jacobian(np.array([0.0, -np.radians(eps), np.radians(eps)]))
    qd = np.linalg.solve(Je, np.array([0.15, 0, 0]))
    print(f"      (q1=0,q3=-q2) q2=-{eps:>5} deg : |qdot|_max for 0.15 m/s = {np.max(np.abs(qd)):9.3f} rad/s")
# base compensation
q2_des = -np.radians(45)
wrist = tgt - np.array([LG, 0.0])                       # y = 0.45 = shoulder height -> dy = 0
q1_des = -np.arctan2(L2*np.sin(q2_des), L1 + L2*np.cos(q2_des))
reach = np.hypot(L1 + L2*np.cos(q2_des), L2*np.sin(q2_des))
xs_new = wrist[0] - reach
xb_new = xs_new - SHOULDER_OFFSET[0]
dx = xb_new - 0.30; dphi = dx / R_W
q3_des = -(q1_des + q2_des)
print(f"\n    desired q2 = -45 deg, phi = 0 -> q1 = {deg(q1_des):.3f} deg, q3 = {deg(q3_des):.3f} deg, wrist-shoulder distance = {reach:.4f} m")
print(f"    shoulder x = {xs_new:.4f} m, x_base = {xb_new:.4f} m")
print(f"    Delta x_base = {dx:.4f} m ;  Delta phi_w = {dphi:.4f} rad = {deg(dphi):.2f} deg  ({dphi/(2*np.pi):.3f} wheel revolutions)")
print(f"    minimum shift just to touch the boundary (q=0): {tgt[0]-fk(0.30,q0)[0][0]:.3f} m  -> {(tgt[0]-fk(0.30,q0)[0][0])/R_W:.3f} rad")
qc, _ = ik_horizontal(xb_new, tgt, 0.0, "up")
print("    FK check:", fk(xb_new, qc)[0], " J det =", np.linalg.det(jacobian(qc)))
R.update(dx=dx, dphi=dphi, xb_new=xb_new)

# ------------------------------------------------------------------ figures
fig, ax = plt.subplots(figsize=(9, 5))
draw_env(ax, MILK_POS)
draw_scene(ax, 0.30, q0, title="", color="0.5", ghost=True)
draw_scene(ax, 0.55, q_sol, title="E6: base moved to x=0.55 m, elbow-up IK, gripper horizontal", color="C0")
ax.plot(*s0, "ks"); ax.text(0.05, 1.3, f"q = [{deg(q_sol[0]):.1f}, {deg(q_sol[1]):.1f}, {deg(q_sol[2]):.1f}] deg", fontsize=10)
ax.annotate("grey: start pose (base 0.30 m,\nTCP cannot reach carton)", (0.9, 0.45), (-0.3, 1.0), fontsize=8, arrowprops=dict(arrowstyle="->"))
fig.tight_layout(); fig.savefig("figures/fig_e6_ik_solution.png", dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(13, 4.8))
draw_env(axs[0], tgt, shelf=True)
axs[0].add_patch(Rectangle((tgt[0]-MILK_W/2, tgt[1]-MILK_H/2), MILK_W, MILK_H, fc="white", ec="r", lw=2))
draw_scene(axs[0], 0.30, q0, title="E8a: base at 0.30 m, arm fully stretched = boundary singularity (carton unreachable)", color="C3")
axs[0].plot([1.42, 1.67], [0.45, 0.45], "r--"); axs[0].text(1.43, 0.50, "0.25 m gap", color="r", fontsize=8)
draw_env(axs[1], tgt, shelf=True)
draw_scene(axs[1], xb_new, qc, title=f"E8c: base translated +{dx:.3f} m, q2=-45 deg, phi=0", color="C2")
draw_scene(axs[1], 0.30, q0, title=f"E8c: base translated +{dx:.3f} m, q2=-45 deg, phi=0", color="0.5", ghost=True)
axs[0].title.set_fontsize(8); axs[1].title.set_fontsize(9)
fig.tight_layout(); fig.savefig("figures/fig_e8_singularity_base_shift.png", dpi=130); plt.close(fig)

# manipulability / det J vs q2 plot
q2g = np.linspace(-np.pi, np.pi, 400)
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(deg(q2g), L1*L2*np.sin(q2g)); ax.axhline(0, color="k", lw=.5)
ax.set_xlabel("q2 [deg]"); ax.set_ylabel("det J = L1 L2 sin q2"); ax.set_title("Singularities at q2 = 0 deg and +-180 deg"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("figures/fig_e8_detJ.png", dpi=130); plt.close(fig)

# schematic with the original file name referenced by the tutorial notebook
fig, ax = plt.subplots(figsize=(9, 5))
draw_env(ax, MILK_POS)
draw_scene(ax, 0.30, q0, title="Tutorial 4 scenario (re-drawn): base x=0.30 m, arm stretched, table 0.72 m, milk carton at (1.48, 0.82)", color="C0")
ax.title.set_fontsize(9)
ax.plot(*MILK_POS, "bx"); ax.annotate("shoulder (0.45, 0.45)", s0, (0.0, 0.7), fontsize=8, arrowprops=dict(arrowstyle="->"))
fig.tight_layout(); fig.savefig("tutorial4_2d_mobile_manipulator.png", dpi=130); plt.close(fig)
