#TDM Milieux Poreux
from random import random
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import curve_fit
import pandas as pd
import os

os.makedirs("img", exist_ok=True)

H = 0.01 # hauteur de la cellule (m)
L = 0.02 # largeur de la cellule (m)
A_total = L * H

rho = 1
mu = 0.2
C0 = 0.5
Re = np.array([0.001,0.01,0.1,1,2,5,10,20,50,100,150,200,400])
g = 9.81

# ----------------------------------------------------------------------------
# GEOM 1
# ----------------------------------------------------------------------------

n_obstacle_geom1 = 18 + 4*0.5
d_obstacle_geom1 = 0.002

A_fluide_geom1 = A_total - n_obstacle_geom1 * (np.pi * d_obstacle_geom1 ** 2 / 4)
A_solide_geom1 = A_total - A_fluide_geom1

epsilon_geom1 = A_fluide_geom1 / A_total # porosité surfacique

P_fs_geom1 = n_obstacle_geom1 * np.pi * d_obstacle_geom1 # périmètre total de l’interface fluide–solide
sspec_geom1 = P_fs_geom1 / A_solide_geom1 # surface spécifique interfaciale rapportée à l'air total du milieu

k_kozeny_geom1 = C0 * epsilon_geom1**3 / (sspec_geom1 * (1-epsilon_geom1))**2

dm_geom1 = 6 * (1- epsilon_geom1) / sspec_geom1
k_carman_geom1 = dm_geom1 **2 * epsilon_geom1**3 / (180 * (1 - epsilon_geom1)**2)

Uin_geom1 = Re * mu / (rho * d_obstacle_geom1)
Q_geom1 = Uin_geom1 * (H - 2 * d_obstacle_geom1)
Us_geom1 = Q_geom1 / H

P_inlet_geom1 = np.array([3885.8,38859,3.8859e+5,3.8875e+6,7.7811e+6,1.9540e+7,3.9609e+7,8.2603e+7,2.429e+8,6.2106e+8,1.1301e+9,1.7594e+9,5.4054e+9])
P_outlet_geom1 = np.array([7.8805,78.688,776.47,7214.5,13793,31425,56730,1.063e+5,2.5526e+5,-9.8774e+5,-5.0818e+6,-1.1973e+7,-6.0046e+7])
delta_P_geom1 = P_inlet_geom1 - P_outlet_geom1

# on voit que delta P ~ P inlet
plt.figure(figsize=(10, 6))
plt.plot(Re, delta_P_geom1, color="blue", linewidth=2, label=r"$\Delta P(Re)$")
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("img/00_geom1_delta_P_equivalent_P_inlet.png")
plt.close()


# ----------------------------------------------------------------------------
# GEOM 2
# ----------------------------------------------------------------------------

n_obstacle_geom2 = 36 + 9*0.5
d_obstacle_geom2 = 0.001

A_fluide_geom2 = A_total - n_obstacle_geom2 * (np.pi * d_obstacle_geom2 ** 2 / 4)
A_solide_geom2 = A_total - A_fluide_geom2

epsilon_geom2 = A_fluide_geom2 / A_total # porosité surfacique

P_fs_geom2 = n_obstacle_geom2 * np.pi * d_obstacle_geom2 # périmètre total de l’interface fluide–solide
sspec_geom2 = P_fs_geom2 / A_solide_geom2 # surface spécifique interfaciale rapportée à l'air total du milieu

k_kozeny_geom2 = C0 * epsilon_geom2**3 / (sspec_geom2 * (1-epsilon_geom2))**2

dm_geom2 = 6 * (1- epsilon_geom2) / sspec_geom2
k_carman_geom2 = dm_geom2 **2 * epsilon_geom2**3 / (180 * (1 - epsilon_geom2)**2)

Uin_geom2 = Re * mu / (rho * d_obstacle_geom2)
Q_geom2 = Uin_geom2 * H

delta_P_geom2 = np.array([7433.4,74335,7.4349e+5,7.4626e+6,1.5036e+7,3.8844e+7,8.3020e+7, 1.8762e+8,6.1257e+8,1.6447e+9,3.0996e+9,4.9742e+9,1.6934e+10])

# ----------------------------------------------------------------------------
# GEOM 3
# ----------------------------------------------------------------------------

n_obstacle_geom3 = 36 + 18*0.5
d_obstacle_geom3 = 0.001

A_fluide_geom3 = A_total - n_obstacle_geom3 * (np.pi * d_obstacle_geom3 ** 2 / 4)
A_solide_geom3 = A_total - A_fluide_geom3

epsilon_geom3 = A_fluide_geom3 / A_total # porosité surfacique

P_fs_geom3 = n_obstacle_geom3 * np.pi * d_obstacle_geom3 # périmètre total de l’interface fluide–solide
sspec_geom3 = P_fs_geom3 / A_solide_geom3 # surface spécifique interfaciale rapportée à l'air total du milieu

k_kozeny_geom3 = C0 * epsilon_geom3**3 / (sspec_geom3 * (1-epsilon_geom3))**2

dm_geom3 = 6 * (1- epsilon_geom3) / sspec_geom3
k_carman_geom3 = dm_geom3 **2 * epsilon_geom3**3 / (180 * (1 - epsilon_geom3)**2)

Uin_geom3 = Re * mu / (rho * d_obstacle_geom3)
Q_geom3 = Uin_geom3 * H

delta_P_geom3 = np.array([9162.5,9.163e4,9.1633e+5,9.1819e+6,1.8450e+7,4.7325e+7,1.0038e+8,2.2456e8,7.2148e8,1.9153e+9,3.5796e+9,5.7330e+9,1.9773e10])

# ----------------------------------------------------------------------------
# Analyse des résultats
# ----------------------------------------------------------------------------

plt.figure(figsize=(10, 6))
plt.plot(Re[:7], delta_P_geom1[:7], color="blue", marker = "x", linewidth=1.5, label ="Géométrie 1")
plt.plot(Re[:7], delta_P_geom2[:7], color="red", marker = "x", linewidth=1.5, label ="Géométrie 2")
plt.plot(Re[:7], delta_P_geom3[:7], color="green", marker = "x", linewidth=1.5, label ="Géométrie 3")
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("img/01_Re_inf_10_P_lineaire_en_Re_regime_darceen.png")
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(Re[6:], delta_P_geom1[6:], color="blue", marker = "x", linewidth=1.5, label ="Géométrie 1")
plt.plot(Re[6:], delta_P_geom2[6:], color="red", marker = "x", linewidth=1.5, label ="Géométrie 2")
plt.plot(Re[6:], delta_P_geom3[6:], color="green", marker = "x", linewidth=1.5, label ="Géométrie 3")
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P\, (Pa)$")
plt.legend()
plt.grid()
plt.savefig("img/02_Re_sup_10_P_pas_lineaire_en_Re.png")
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(Re, Q_geom1/delta_P_geom1, color="blue", marker = "x", linewidth=1.5, label ="Géométrie 1")
plt.plot(Re, Q_geom2/delta_P_geom2, color="red", marker = "x", linewidth=1.5, label ="Géométrie 2")
plt.plot(Re, Q_geom3/delta_P_geom3, color="green", marker = "x", linewidth=1.5, label ="Géométrie 3")
plt.axvline(x=10, color='gray', linestyle='--')
plt.xscale('log')
plt.xlabel(r"$Re$")
plt.ylabel(r"$Q/\Delta P$")
plt.legend()
plt.grid()
plt.savefig("img/03_P_en_fct_Re.png")
plt.close()

# ----------------------------------------------------------------------------
# Pérmabilité avec la loi de Darcy dans la zone darcéen
# ----------------------------------------------------------------------------

# juste la regression linéaire mais avec des matrices
A_darcy_geom1 = np.linalg.lstsq(Us_geom1[:4].reshape(-1, 1), delta_P_geom1[:4] /L, rcond=None)[0][0]
A_darcy_geom2 = np.linalg.lstsq(Uin_geom2[:4].reshape(-1, 1), delta_P_geom2[:4] /L, rcond=None)[0][0]
A_darcy_geom3 = np.linalg.lstsq(Uin_geom3[:4].reshape(-1, 1), delta_P_geom3[:4] /L, rcond=None)[0][0]

k_darcy_geom1 = mu / A_darcy_geom1
k_darcy_geom2 = mu / A_darcy_geom2
k_darcy_geom3 = mu / A_darcy_geom3

delta_P_darcy_geom1 = L * mu / k_darcy_geom1 * Us_geom1
delta_P_darcy_geom2 = L * mu / k_darcy_geom2 * Uin_geom2
delta_P_darcy_geom3 = L * mu / k_darcy_geom3 * Uin_geom3

plt.figure(figsize=(10, 6))
plt.plot(Re, delta_P_darcy_geom1, color="blue", linewidth=1.5, label ="Géométrie 1")
plt.plot(Re, delta_P_darcy_geom2, color="red", linewidth=1.5, label ="Géométrie 2")
plt.plot(Re, delta_P_darcy_geom3, color="green", linewidth=1.5, label ="Géométrie 3")
plt.plot(Re, delta_P_geom1, alpha=0.30, color="blue",  linewidth=1.5)
plt.plot(Re, delta_P_geom2, alpha=0.30, color="red", linewidth=1.5)
plt.plot(Re, delta_P_geom3, alpha=0.30, color="green", linewidth=1.5)
plt.xscale('log')
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P$")
plt.legend()
plt.grid()
plt.savefig("img/04_delta_P_Darcy.png")
plt.close()

# ----------------------------------------------------------------------------
# Pérmabilité avec la relation de Darcy Forchheimer
# ----------------------------------------------------------------------------

M_forchheimer_geom1 = np.column_stack((Us_geom1, Us_geom1**2))
M_forchheimer_geom2 = np.column_stack((Uin_geom2, Uin_geom2**2))
M_forchheimer_geom3 = np.column_stack((Uin_geom3, Uin_geom3**2))

A_forchheimer_geom1, B_forchheimer_geom1 = np.linalg.lstsq(M_forchheimer_geom1, delta_P_geom1/L, rcond=None)[0]
A_forchheimer_geom2, B_forchheimer_geom2 = np.linalg.lstsq(M_forchheimer_geom2, delta_P_geom2/L, rcond=None)[0]
A_forchheimer_geom3, B_forchheimer_geom3 = np.linalg.lstsq(M_forchheimer_geom3, delta_P_geom3/L, rcond=None)[0]

k_forchheimer_geom1 = mu / A_forchheimer_geom1
k_forchheimer_geom2 = mu / A_forchheimer_geom2
k_forchheimer_geom3 = mu / A_forchheimer_geom3
beta_forchheimer_geom1 = B_forchheimer_geom1 / rho
beta_forchheimer_geom2 = B_forchheimer_geom2 / rho
beta_forchheimer_geom3 = B_forchheimer_geom3 / rho

delta_P_forchheimer_geom1 = L * (mu/k_forchheimer_geom1 * Us_geom1 + beta_forchheimer_geom1 * rho * Us_geom1**2)
delta_P_forchheimer_geom2 = L * (mu/k_forchheimer_geom2 * Uin_geom2 + beta_forchheimer_geom2 * rho * Uin_geom2**2)
delta_P_forchheimer_geom3 = L * (mu/k_forchheimer_geom3 * Uin_geom3 + beta_forchheimer_geom3 * rho * Uin_geom3**2)

plt.figure(figsize=(10, 6))
plt.plot(Re, delta_P_forchheimer_geom1, color="blue", linewidth=1.5, label ="Géométrie 1")
plt.plot(Re, delta_P_forchheimer_geom2, color="red", linewidth=1.5, label ="Géométrie 2")
plt.plot(Re, delta_P_forchheimer_geom3, color="green", linewidth=1.5, label ="Géométrie 3")
plt.plot(Re, delta_P_geom1, alpha=0.30, color="blue",  linewidth=1.5)
plt.plot(Re, delta_P_geom2, alpha=0.30, color="red", linewidth=1.5)
plt.plot(Re, delta_P_geom3, alpha=0.30, color="green", linewidth=1.5)
plt.xscale('log')
plt.xlabel(r"$Re$")
plt.ylabel(r"$\Delta P$")
plt.legend()
plt.grid()
plt.savefig("img/05_delta_P_Darcy_Forchheimer.png")
plt.close()

# ----------------------------------------------------------------------------
# Comparaison k
# ----------------------------------------------------------------------------

tableau_k = pd.DataFrame(
    {
        "Geom 1": [k_kozeny_geom1, k_carman_geom1, k_darcy_geom1, k_forchheimer_geom1],
        "Geom 2": [k_kozeny_geom2, k_carman_geom2, k_darcy_geom2, k_forchheimer_geom2],
        "Geom 3": [k_kozeny_geom3, k_carman_geom3, k_darcy_geom3, k_forchheimer_geom3],
    },
    index=["Kozeny","Carman","Darcy","Darcy Forchheimer"],
)

pd.set_option("display.float_format", "{:.3e}".format)
print("\nPerméabilité k (m²)")
print(tableau_k)

# ----------------------------------------------------------------------------
# Comparaison Loi Darcy
# ----------------------------------------------------------------------------

F_d_darcy_geom1 = delta_P_geom1 / delta_P_darcy_geom1
F_d_darcy_geom2 = delta_P_geom2 / delta_P_darcy_geom2
F_d_darcy_geom3 = delta_P_geom3 / delta_P_darcy_geom3

plt.figure(figsize=(10, 6))
plt.plot(Re, F_d_darcy_geom1, color="blue", linewidth=1.5, label ="Géométrie 1")
plt.plot(Re, F_d_darcy_geom2, color="red", linewidth=1.5, label ="Géométrie 2")
plt.plot(Re, F_d_darcy_geom3, color="green", linewidth=1.5, label ="Géométrie 3")
plt.xscale('log')
plt.xlabel(r"$Re$")
plt.ylabel(rf"$ F_d = \Delta P_{{\mathrm{{Numérique}}}}/\Delta P_{{\mathrm{{Darcy-Forchheimer}}}}$")
plt.legend()
plt.grid()
plt.savefig("img/06_Rratio_numerique_sur_forchheimer.png")
plt.close()

# ----------------------------------------------------------------------------
# Comparaison Milieu Sandwich
# ----------------------------------------------------------------------------

Grand_k_geom1 = rho * g * k_darcy_geom1 / mu
Grand_k_geom2 = rho * g * k_darcy_geom2 / mu
Grand_k_geom3 = rho * g * k_darcy_geom3 / mu

Grand_k_barbar_parallele = 0.01 * (Grand_k_geom1 + Grand_k_geom2 + Grand_k_geom3) / 0.03

Petit_k_barbar_parallele = Grand_k_barbar_parallele * mu / (rho * g)

print("k_barbar_parallele", Petit_k_barbar_parallele)