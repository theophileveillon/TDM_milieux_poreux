#TDM Milieux Poreux
from random import random

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import curve_fit
import pandas as pd

L = 0.02
a_total_geom1 = L * 0.01
rho = 1
mu = 0.2
C0 = 0.5
Re = np.array([0.001,0.01,0.1,1,2,5,10,20,50,100,150,200,400])


# ----------------------------------------------------------------------------
# GEOM 1
# ----------------------------------------------------------------------------

n_obstacle_geom1 = 20
d_obstacle_geom1 = 0.002

a_fluide_geom1 = a_total_geom1 - n_obstacle_geom1 * (np.pi * d_obstacle_geom1 ** 2 / 4)

epsilon_geom1 = a_fluide_geom1 / a_total_geom1

P_fs_geom1 = 18 * np.pi * d_obstacle_geom1
A_solide_geom1 = a_total_geom1 - a_fluide_geom1
sspec_geom1 = P_fs_geom1 / A_solide_geom1
k_kozeny_geom1 = C0 * epsilon_geom1**3 / sspec_geom1
dm_geom1 = 6 * (1- epsilon_geom1) / sspec_geom1
k_carman_geom1 = dm_geom1 **2 * epsilon_geom1**3 / (180 * (1 - epsilon_geom1)**2)
Uin_geom1 = Re * mu / (rho * d_obstacle_geom1)

pression_inlet_geom1 = np.array([3885.8,38859,3.8859e+5,3.8875e+6,7.7811e+6,1.9540e+7,3.9609e+7,8.2603e+7,2.429e+8,6.2106e+8,1.1301e+9,1.7594e+9,5.4054e+9])
pression_outlet_geom1 = np.array([7.8805,78.688,776.47,7214.5,13793,31425,56730,1.063e+5,2.5526e+5,-9.8774e+5,-5.0818e+6,-1.1973e+7,-6.0046e+7])
deltaP_geom1 = pression_outlet_geom1 - pression_inlet_geom1

#on voit que deltaP ~ pression
plt.figure(figsize=(10, 6))
plt.plot(Re, deltaP_geom1, color="blue", linewidth=2, label=r"$\Delta P(Re)$")
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("question4_geom1.png")
plt.close()


# ----------------------------------------------------------------------------
# GEOM 2
# ----------------------------------------------------------------------------


n_obstacle_geom2 = 36
d_obstacle_geom2 = 0.001
a_total_geom2 = 0.02 * 0.01

a_fluide_geom2 = a_total_geom2 - n_obstacle_geom2 * (np.pi * d_obstacle_geom2 ** 2 / 4) - 9 * (np.pi * d_obstacle_geom2 ** 2 / 4) / 2

epsilon_geom2 = a_fluide_geom2 / a_total_geom2
P_fs_geom2 = 40.5 * np.pi * d_obstacle_geom2
A_solide_geom2 = a_total_geom2 - a_fluide_geom2
sspec_geom2 = P_fs_geom2 / A_solide_geom2

k_kozeny_geom2 = C0 * epsilon_geom2**3 / sspec_geom2

dm_geom2 = 6 * (1- epsilon_geom2) / sspec_geom2
k_carman_geom2 = dm_geom2 **2 * epsilon_geom2**3 / (180 * (1 - epsilon_geom2)**2)

rho_geom2 = 1
mu_geom2 = 0.2

Uin_geom2 = Re * mu_geom2 / (rho_geom2 * d_obstacle_geom2)

deltaP_geom2 = - np.array([7433.4,74335,7.4349e+5,7.4626e+6,1.5036e+7,3.8844e+7,8.3020e+7, 1.8762e+8,6.1257e+8,1.6447e+9,3.0996e+9,4.9742e+9,1.6934e+10])


plt.figure(figsize=(10, 6))
plt.plot(Re, deltaP_geom2, color="blue", linewidth=2, label=r"$\Delta P(Re)$")
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("question4_geom2.png")
plt.close()

# ----------------------------------------------------------------------------
# GEOM 3
# ----------------------------------------------------------------------------

n_obstacle_geom3 = 36
d_obstacle_geom3 = 0.001
a_total_geom3 = 0.02 * 0.01

a_fluide_geom3 = a_total_geom3 - n_obstacle_geom3 * (np.pi * d_obstacle_geom3 ** 2 / 4) - 18 * (np.pi * d_obstacle_geom3 ** 2 / 4) / 2

epsilon_geom3 = a_fluide_geom3 / a_total_geom3

P_fs_geom3 = 45 * np.pi * d_obstacle_geom3
A_solide_geom3 = a_total_geom3 - a_fluide_geom3
sspec_geom3 = P_fs_geom3 / A_solide_geom3

k_kozeny_geom3 = C0 * epsilon_geom3**3 / sspec_geom3

dm_geom3 = 6 * (1- epsilon_geom3) / sspec_geom3
k_carman_geom3 = dm_geom3 **2 * epsilon_geom3**3 / (180 * (1 - epsilon_geom3)**2)

Uin_geom3 = Re * mu / (rho * d_obstacle_geom3)

deltaP_geom3 = - np.array([9162.5,9162.5,9.1633e+5,9.1819e+6,1.8450e+7,4.7325e+7,1.0038e+8,2.2456e8,7.2148e8,1.9153e+9,3.5796e+9,5.7330e+9,1.9773e10])

plt.figure(figsize=(10, 6))
plt.plot(Re, deltaP_geom3, color="blue", linewidth=2, label=r"$\Delta P(Re)$")
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("question4_geom3.png")
plt.close()

# ----------------------------------------------------------------------------
# On a les images ???
# ----------------------------------------------------------------------------


plt.figure(figsize=(10, 6))
plt.plot(Re[:6], deltaP_geom1[:6], color="blue", marker = "x", linewidth=2, label = "geom1")
plt.plot(Re[:6], deltaP_geom2[:6], color="red", marker = "x", linewidth=2, label = "geom2")
plt.plot(Re[:6], deltaP_geom3[:6], color="green", marker = "x", linewidth=2, label = "geom3")
plt.xscale('log')
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("question4_Re_inf_10.png")
plt.close()

plt.figure(figsize=(10, 6))

plt.plot(Re[6:], deltaP_geom1[6:], color="blue", marker = "x", linewidth=2, label = "geom1")
plt.plot(Re[6:], deltaP_geom2[6:], color="red", marker = "x", linewidth=2, label = "geom2")
plt.plot(Re[6:], deltaP_geom3[6:], color="green", marker = "x", linewidth=2, label = "geom3")
plt.xscale('log')
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("question4_Re_sup_10.png")
plt.close()

plt.figure(figsize=(10, 6))

plt.plot(Re, deltaP_geom1, color="blue", marker = "x", linewidth=2, label = "geom1")
plt.plot(Re, deltaP_geom2, color="red", marker = "x", linewidth=2, label = "geom2")
plt.plot(Re, deltaP_geom3, color="green", marker = "x", linewidth=2, label = "geom3")
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("question4.png")
plt.close()

# ----------------------------------------------------------------------------
# k Darcy -> ...
# ----------------------------------------------------------------------------

A1_geom1 = np.linalg.lstsq(Uin_geom1[6:].reshape(-1, 1), -deltaP_geom1[6:]/L, rcond=None)[0][0]
A1_geom2 = np.linalg.lstsq(Uin_geom1[6:].reshape(-1, 1), -deltaP_geom2[6:]/L, rcond=None)[0][0]
A1_geom3 = np.linalg.lstsq(Uin_geom1[6:].reshape(-1, 1), -deltaP_geom3[6:]/L, rcond=None)[0][0]
k1_geom1 = mu / A1_geom1
k1_geom2 = mu / A1_geom2
k1_geom3 = mu / A1_geom3

# ----------------------------------------------------------------------------
# Question 4...
# ----------------------------------------------------------------------------

M_geom1 = np.column_stack((Uin_geom1[6:], Uin_geom1[6:]**2))
M_geom2 = np.column_stack((Uin_geom2[6:], Uin_geom2[6:]**2))
M_geom3 = np.column_stack((Uin_geom3[6:], Uin_geom3[6:]**2))

A_geom1, B_geom1 = np.linalg.lstsq(M_geom1, -deltaP_geom1[6:]/L, rcond=None)[0]
A_geom2, B_geom2 = np.linalg.lstsq(M_geom1, -deltaP_geom1[6:]/L, rcond=None)[0]
A_geom3, B_geom3 = np.linalg.lstsq(M_geom1, -deltaP_geom1[6:]/L, rcond=None)[0]

k_geom1 = mu / A_geom1
k_geom2 = mu / A_geom2
k_geom3 = mu / A_geom3

beta_geom1 = B_geom1 / rho
beta_geom2 = B_geom2 / rho
beta_geom3 = B_geom3 / rho

deltaP_darcy_geom1 = mu/k1_geom1 * Uin_geom1 * L

ratio = deltaP_geom1/deltaP_darcy_geom1


plt.figure(figsize=(10, 6))

plt.plot(Re, ratio, color="blue", marker = "x", linewidth=2, label = "ratio")
plt.xscale('log')
plt.xlabel(r"$Re$")
plt.ylabel(r"$ratio$")
plt.legend()
plt.grid()
plt.savefig("question4_Rratio.png")
plt.close()

# ----------------------------------------------------------------------------
# Comparaison k
# ----------------------------------------------------------------------------

tableau_k = pd.DataFrame(
    {
        "Geom 1": [k1_geom1, k_carman_geom1, k_kozeny_geom1],
        "Geom 2": [k1_geom2, k_carman_geom2, k_kozeny_geom2],
        "Geom 3": [k1_geom3, k_carman_geom3, k_kozeny_geom3],
    },
    index=["Darcy", "Carman", "Kozeny"],
)

pd.set_option("display.float_format", "{:.3e}".format)
print("\nPerméabilité k (m²)")
print(tableau_k)