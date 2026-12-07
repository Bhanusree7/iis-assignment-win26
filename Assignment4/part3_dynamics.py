"""Part 3 (E9-E11): simplified planar dynamics  M(q) qdd + g(q) = tau."""
import numpy as np
from robot_model import *
np.set_printoptions(precision=4, suppress=True)

# ---- E9 mobile base ------------------------------------------------------
m_tot = M_BASE + M1 + M2 + MG
a = 0.8
F = m_tot * a
tau_w = F * R_W
print(f"E9  m_total = {m_tot} kg; F_wheel = m_total*a = {F:.2f} N; tau_w = F*r_w = {tau_w:.3f} N m total"
      f" ({tau_w/2:.3f} N m per wheel for 2 driven wheels)")
print(f"    wheel angular acceleration = a/r_w = {a/R_W:.1f} rad/s^2")

# ---- E10 gravity torques, q = 0, point masses at distal ends ---------------
q0 = np.zeros(3)
tg = gravity_torques(q0)
print("\nE10 point-mass gravity torques at q = [0,0,0]  (positions measured from each joint):")
print(f"    tau_g1 = g*(m1*L1 + m2*(L1+L2) + mg*(L1+L2+Lg)) = {G}*({M1*L1:.3f} + {M2*(L1+L2):.3f} + {MG*(L1+L2+LG):.3f}) = {tg[0]:.3f} N m")
print(f"    tau_g2 = g*(m2*L2 + mg*(L2+Lg))               = {G}*({M2*L2:.3f} + {MG*(L2+LG):.3f}) = {tg[1]:.3f} N m")
print(f"    tau_g3 = g*mg*Lg                              = {G}*{MG*LG:.3f} = {tg[2]:.4f} N m")
# cross-check by numerical virtual work: tau = dU/dq, U = sum m g y
def U(q):
    _, (s, e, w, t) = fk(0.0, q)
    return G*(M1*e[1] + M2*w[1] + MG*t[1])
h = 1e-6
num = np.array([(U(q0 + h*np.eye(3)[i]) - U(q0 - h*np.eye(3)[i]))/(2*h) for i in range(3)])
print("    check by numeric dU/dq (virtual work):", num)

# ---- E11 dynamic elbow torque ---------------------------------------------
I22 = M2*L2**2 + MG*(L2 + LG)**2
qdd2 = 1.5
tau2 = I22*qdd2 + tg[1]
print(f"\nE11 I22 = m2 L2^2 + mg (L2+Lg)^2 = {M2*L2**2:.4f} + {MG*(L2+LG)**2:.4f} = {I22:.4f} kg m^2")
print(f"    I22*qdd2 = {I22*qdd2:.4f} N m ; tau_g2 = {tg[1]:.4f} N m ; tau_2 = {tau2:.4f} N m")
print(f"    inertial share = {100*I22*qdd2/tau2:.1f} %, gravity share = {100*tg[1]/tau2:.1f} %")
