"""Part 4 (E12-E15): grasp force corridor, wet carton, Jacobian-transpose wrench."""
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from robot_model import *
np.set_printoptions(precision=4, suppress=True)
m, ay = MILK_M, 2.0

# ---- E12 ------------------------------------------------------------------
W_load = m*(G + ay)
Fn_min = W_load/(2*MU_DRY)
print(f"E12 weight = m g = {m*G:.3f} N ; required vertical friction = m(g+a) = {W_load:.3f} N")
print(f"    F_n,min = m(g+a)/(2 mu_s) = {W_load:.3f}/(2*{MU_DRY}) = {Fn_min:.3f} N per finger")
print(f"    friction per pad at limit = mu*Fn = {MU_DRY*Fn_min:.3f} N (x2 = {2*MU_DRY*Fn_min:.3f} N)")

# ---- E13 ------------------------------------------------------------------
Fn_max = K_OBJ*DD_MAX
dd_min = Fn_min/K_OBJ
wg_hi = MILK_W - 2*dd_min; wg_lo = MILK_W - 2*DD_MAX
print(f"\nE13 F_n,max = k*dd_max = {K_OBJ}*{DD_MAX} = {Fn_max:.2f} N")
print(f"    corridor F_n in [{Fn_min:.2f}, {Fn_max:.2f}] N  (width {Fn_max-Fn_min:.2f} N, margin factor {Fn_max/Fn_min:.2f})")
print(f"    indentation per side in [{dd_min*1000:.2f}, {DD_MAX*1000:.1f}] mm")
print(f"    finger closure width w_grip in [{wg_lo*1000:.1f}, {wg_hi*1000:.2f}] mm  (window {1000*(wg_hi-wg_lo):.2f} mm)")
print(f"    note: the carton is 80 mm wide, so w_grip = 80 - 2*dd")

# ---- E14 ------------------------------------------------------------------
Fn_wet = W_load/(2*MU_WET)
dd_wet = Fn_wet/K_OBJ
Fn_wet_static = m*G/(2*MU_WET)
print(f"\nE14 wet: F_n,min = {W_load:.3f}/(2*{MU_WET}) = {Fn_wet:.3f} N  -> indentation {dd_wet*1000:.1f} mm vs limit {DD_MAX*1000:.0f} mm "
      f"=> {'SAFE' if Fn_wet <= Fn_max else 'NOT safe'} (exceeds F_max by {Fn_wet-Fn_max:.2f} N, factor {Fn_wet/Fn_max:.2f})")
print(f"    even static hold (a=0) needs {Fn_wet_static:.2f} N > {Fn_max:.0f} N")
mu_req_lift = W_load/(2*Fn_max); mu_req_static = m*G/(2*Fn_max)
print(f"    minimum friction coefficient so that F_max suffices: lift {mu_req_lift:.3f}, static {mu_req_static:.3f}")
a_max_wet = 2*MU_WET*Fn_max/m - G
print(f"    max acceleration with wet pads at F_max: a = 2 mu F_max/m - g = {a_max_wet:.2f} m/s^2 (negative: cannot even hold)")
print(f"    dry carton: max lift acceleration at F_max = {2*MU_DRY*Fn_max/m - G:.2f} m/s^2")

# ---- E15 ------------------------------------------------------------------
q_sol, _ = ik_horizontal(0.55, MILK_POS, 0.0, 'up')   # grasp configuration of Part 2, E6 (base at 0.55 m)
_, (S_, E_, W_, T_) = fk(0.55, q_sol)
J = jacobian(q_sol)
f_ext = np.array([0.0, -m*G, 0.0])
d_tau = -J.T @ f_ext
g_arm = gravity_torques(q_sol)
g_with = gravity_torques(q_sol, payload=m)
print("\nE15 configuration q* (E6) =", np.degrees(q_sol), "deg")
print("    J^T =\n", J.T)
print(f"    f_ext = {f_ext}  (m g = {m*G:.3f} N)")
print("    Delta tau = -J^T f_ext =", d_tau, "N m")
lev = np.array([T_[0]-S_[0], T_[0]-E_[0], T_[0]-W_[0]])
print("    lever-arm check (horizontal distance joint->TCP):", np.round(lev, 4), "m ; x m g =", np.round(lev*m*G, 4), "N m")
print("    arm self-weight g(q*) (point-mass) =", g_arm)
print("    tau_hold = g(q*) + Delta tau          =", g_arm + d_tau)
print("    direct gravity incl. payload (check)  =", g_with)

# ---- figure: grasp corridor ------------------------------------------------
Fn = np.linspace(0, 40, 400)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.plot(Fn, 2*MU_DRY*Fn, label="friction capacity, dry (mu=0.35)")
ax.plot(Fn, 2*MU_WET*Fn, label="friction capacity, wet (mu=0.18)")
ax.axhline(W_load, color="k", ls="--", label=f"required m(g+a) = {W_load:.1f} N")
ax.axvline(Fn_max, color="r", ls=":", label=f"dent limit F_max = {Fn_max:.0f} N")
ax.axvspan(Fn_min, Fn_max, color="g", alpha=.15, label="admissible corridor (dry)")
ax.set_xlabel("normal force per finger F_n [N]"); ax.set_ylabel("vertical friction force [N]"); ax.legend(fontsize=7); ax.grid(alpha=.3)
ax.set_title("E12-E14: grasp force corridor")
fig.tight_layout(); fig.savefig("figures/fig_e12_e14_grasp_corridor.png", dpi=130); plt.close(fig)
