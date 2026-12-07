"""Part 1 (E1-E4): small numerical demos that back up the textual answers + figures."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
G = 9.81

# ---------------- E3: open loop vs P/PD/PID on one gravity-loaded joint (a fridge-shelf arm link) ------------
m_true, m_nom, l, b = 2.4, 2.0, 0.5, 0.8          # true mass is 20 % heavier than the model believes
I = m_true*l**2
th_ref = np.radians(30)

def sim(ctrl, T=6.0, dt=1e-3):
    th, w, ie = 0.0, 0.0, 0.0
    out = []
    for k in range(int(T/dt)):
        e = th_ref - th
        ie += e*dt
        tau = ctrl(e, w, ie)
        acc = (tau - m_true*G*l*np.cos(th) - b*w)/I
        w += acc*dt; th += w*dt
        out.append(th)
    return np.degrees(out)

g_nom = lambda: m_nom*G*l*np.cos(th_ref)
kp, kd, ki = 60.0, 12.0, 120.0
runs = {
    "open loop (model torque only)": lambda e, w, ie: g_nom(),
    "P+D (no integral)":              lambda e, w, ie: kp*e - kd*w,
    "PID":                            lambda e, w, ie: kp*e - kd*w + ki*ie,
    "PD + gravity comp. (model)":     lambda e, w, ie: kp*e - kd*w + g_nom(),
}
t = np.arange(0, 6.0, 1e-3)
fig, ax = plt.subplots(figsize=(7.5, 4))
print("E3 demo: joint under gravity, target 30 deg, true mass 2.4 kg vs model 2.0 kg")
for name, c in runs.items():
    y = sim(c); ax.plot(t, y, label=name)
    print(f"   {name:32s} final angle = {y[-1]:6.2f} deg  (error {30-y[-1]:+.2f} deg)")
ax.axhline(30, color="k", ls="--", lw=.8); ax.set_xlabel("t [s]"); ax.set_ylabel("joint angle [deg]")
ax.legend(fontsize=8); ax.grid(alpha=.3); ax.set_title("E3: open-loop vs closed-loop under gravity and model error")
fig.tight_layout(); fig.savefig("figures/fig_e3_pid_gravity.png", dpi=130); plt.close(fig)
from scipy.optimize import brentq
e_ss = brentq(lambda e: kp*e - m_true*G*l*np.cos(th_ref - e), 0, 1)
print(f"   exact PD steady-state error from kp*e = m g l cos(th_ref - e): {np.degrees(e_ss):.2f} deg")

# ---------------- E4: stiff position control vs impedance when pulling a fridge door ------------------------
r = 0.60                                   # hinge-to-handle radius [m]
s = np.linspace(0, 0.35, 200)             # straight (tangent) travel commanded to the hand
dev = np.sqrt(r**2 + s**2) - r             # lateral mismatch with the door's circular arc
K_pid_eq, K_imp = 5000.0, 200.0           # effective lateral stiffness [N/m]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.plot(s, K_pid_eq*dev, label="stiff position loop (PID, K_eff = 5000 N/m)")
ax.plot(s, K_imp*dev, label="impedance, compliant laterally (K = 200 N/m)")
ax.axhline(50, color="r", ls=":", label="handle / door-seal damage limit (assumed 50 N)")
ax.set_xlabel("commanded straight pull distance s [m]"); ax.set_ylabel("lateral contact force [N]")
ax.set_title("E4: fridge-door pull, quasi-static lateral force"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig("figures/fig_e4_door_pid_vs_impedance.png", dpi=130); plt.close(fig)
print("\nE4 demo (door radius 0.60 m, pull s = 0.30 m): lateral mismatch = %.4f m" % (np.sqrt(r**2+0.3**2)-r))
print("   PID-like stiff loop: F = %.0f N ; impedance: F = %.1f N" % (K_pid_eq*(np.sqrt(r**2+0.09)-r), K_imp*(np.sqrt(r**2+0.09)-r)))

# ---------------- E2: hybrid position/force controller diagram ---------------------------------------------
def box(ax, x, y, w, h, txt, fc="#e8f0fe"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="k"))
    ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=8)
def arrow(ax, x0, y0, x1, y1, txt=""):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="->"))
    if txt: ax.text((x0+x1)/2, (y0+y1)/2 + 0.05, txt, fontsize=7, ha="center")
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 4.6); ax.axis("off")
box(ax, 0.1, 2.8, 1.5, 0.9, "desired pose\nx*  (wipe path)")
box(ax, 0.1, 0.7, 1.5, 0.9, "desired force\nF* (press 10 N)")
box(ax, 2.4, 2.8, 2.0, 0.9, "position law\nKp(x*-x)+Kd(v*-v)\n\u00d7 S  (tangential)")
box(ax, 2.4, 0.7, 2.0, 0.9, "force law\nKf(F*-F)+Ki\u222b\n\u00d7 (I-S)  (normal)")
box(ax, 5.1, 1.75, 1.3, 0.9, "sum  \u03a3\n(wrench F_cmd)", fc="#fff4cc")
box(ax, 6.9, 1.75, 1.3, 0.9, "\u03c4 = J\u1d40 F_cmd\n+ g(q) [+ M\u00b7a]", fc="#fff4cc")
box(ax, 8.7, 1.75, 1.2, 0.9, "robot arm\n+ contact\n(counter top)", fc="#d9f2d9")
box(ax, 4.2, 4.0, 3.3, 0.5, "selection matrix  S = diag(1,1,0)  per axis", fc="#fde0e0")
arrow(ax, 1.6, 3.25, 2.4, 3.25); arrow(ax, 1.6, 1.15, 2.4, 1.15)
arrow(ax, 4.4, 3.25, 5.4, 2.65); arrow(ax, 4.4, 1.15, 5.4, 1.75)
arrow(ax, 6.4, 2.2, 6.9, 2.2); arrow(ax, 8.2, 2.2, 8.7, 2.2)
ax.plot([9.3, 9.3, 3.4], [1.75, 0.3, 0.3], "k--", lw=1); ax.annotate("", (3.4, 0.7), (3.4, 0.3), arrowprops=dict(arrowstyle="->", ls="--"))
ax.text(6.3, 0.38, "measured wrench F (F/T sensor or joint torque)", fontsize=7, ha="center")
ax.plot([9.3, 9.3, 3.4], [2.65, 3.8, 3.8], "k--", lw=1); ax.annotate("", (3.4, 3.7), (3.4, 3.8), arrowprops=dict(arrowstyle="->", ls="--"))
ax.text(6.3, 3.83, "measured pose x, v (encoders + FK)", fontsize=7, ha="center")
ax.set_title("E2: hybrid position/force controller (wiping a kitchen counter: x,y position-controlled, z force-controlled)", fontsize=9)
fig.tight_layout(); fig.savefig("figures/fig_e2_hybrid_controller.png", dpi=130); plt.close(fig)
print("\nfigures written.")
