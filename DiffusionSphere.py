import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import math
import random
from mpl_toolkits.mplot3d import Axes3D

pi = math.pi
R = 10
L = 10.0
N_theta = 181
N_fi = 360

d_theta = pi / 180
d_fi = 2 * pi / 360
D = 1.0

theta_min = d_theta
sin_min = np.sin(theta_min)
dx_phi_min = R * sin_min * d_fi
dx_theta = R * d_theta
dx_min = min(dx_theta, dx_phi_min)
dt = 0.2 * (dx_min**2) / D

T = 2.0
Nt = int(T / dt) + 1
theta = np.linspace(0, pi, N_theta)
fi = np.linspace(0, 2 * pi, N_fi + 2)
FI, THETA = np.meshgrid(fi, theta)

u = np.zeros((N_theta, N_fi + 2))

theta_fi = np.zeros((N_theta, N_fi + 2, 2))

points = np.random.randint([0,0], [N_theta, N_fi], size=(10 , 2))

center = np.mean(points, axis=0)
angles = np.arctan2(points[:,1] - center[1], points[:,0] - center[0])
ordered_points = points[np.argsort(angles)]

x = np.arange(N_theta)
y = np.arange(N_fi)
xx, yy = np.meshgrid(x, y, indexing='xy')

grid_points = np.vstack([xx.ravel(), yy.ravel()]).T
path = mpath.Path(ordered_points)
mask = path.contains_points(grid_points).reshape((N_theta, N_fi))

u[:, 1:N_fi+1][mask] = 1


for i in range(N_theta):
    for j in range(N_fi):
        theta_fi[i, j + 1, 0] = i * pi / 180
        theta_fi[i, j + 1, 1] = j * 2 * pi / N_fi


for i in range(0, N_theta):
    u[i, 0] = u[i, -2]
    u[i, -1] = u[i, 1]
    theta_fi[i, 0, 0] = theta_fi[i, -2, 0]
    theta_fi[i, -1, 0] = theta_fi[i, 1, 0]


def evolve(u, D, dt, d_fi, d_theta):
    u_new = u.copy()
    plus_part = (-(
              (np.sin(theta_fi[1:-1, 1:-1, 0] + d_theta / 2) + np.sin(theta_fi[1:-1, 1:-1, 0] - d_theta / 2)) /
              ((R ** 2) * np.sin(theta_fi[1:-1, 1:-1, 0]) * (d_theta ** 2)) +
              2 / ((R * np.sin(theta_fi[1:-1, 1:-1, 0]) * d_fi) ** 2)
            ) * u[1:-1, 1:-1] +
            (
             (np.sin(theta_fi[1:-1, 1:-1, 0] - d_theta / 2)) / ((R ** 2) * np.sin(theta_fi[1:-1, 1:-1, 0]) * (d_theta ** 2))
            ) * u[:-2, 1:-1] +
            (
             (np.sin(theta_fi[1:-1, 1:-1, 0] + d_theta / 2)) / ((R ** 2) * np.sin(theta_fi[1:-1, 1:-1, 0]) * (d_theta ** 2))
             ) * u[2:, 1:-1] +
            (
             1 / ((R * np.sin(theta_fi[1:-1, 1:-1, 0]) * d_fi) ** 2)
             ) * u[1:-1, 2:] +
            (
             1 / ((R * np.sin(theta_fi[1:-1, 1:-1, 0]) * d_fi) ** 2)
             ) * u[1:-1, :-2]
                 )
    u_new[1:-1, 1:-1] = u[1:-1, 1:-1] + D * dt * plus_part
    avg_north = np.mean(u[1, 1:-1])
    lap_north = 4 * (avg_north - u[0, 1]) / (R ** 2 * d_theta ** 2)
    u_new[0, :] = u[0, 1] + D * dt * lap_north

    avg_south = np.mean(u[-2, 1:-1])
    lap_south = 4 * (avg_south - u[-1, 1]) / (R ** 2 * d_theta ** 2)
    u_new[-1, :] = u[-1, 1] + D * dt * lap_south

    for i in range(0, N_theta):
        u_new[i, 0] = u_new[i,  -2]
        u_new[i, -1] = u_new[i, 1]
    print(u_new.min())
    return u_new

show_times = [0.0, 0.2, 0.4, 1.0, 1.6, T]

snapshots = []
actual_times = []
current_time = 0.0
u_current = u.copy()

next_idx = 0
for step in range(Nt):
    if next_idx < len(show_times) and current_time >= show_times[next_idx] - 1e-10:
        snapshots.append(u_current.copy())
        actual_times.append(current_time)
        next_idx += 1
    u_current = evolve(u_current, D, dt, d_fi, d_theta)
    current_time += dt

if len(snapshots) < len(show_times):
    snapshots.append(u_current.copy())
    actual_times.append(current_time)

nrows = 2
ncols = 3
fig, axes = plt.subplots(nrows, ncols, figsize=(12, 8))
axes = axes.flatten()

for i, (ax, u_state, t_actual) in enumerate(zip(axes, snapshots, actual_times)):
    cont = ax.contourf(FI, THETA, u_state, levels=20, cmap='hot', vmin=0, vmax=1)
    ax.set_title(f't = {t_actual:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    plt.colorbar(cont, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle('Диффузия \"Расплывание кляксы на сфере\"')
plt.tight_layout()
plt.show()

theta_3d = theta
fi_3d = fi[:-1]
THETA_3d, FI_3d = np.meshgrid(theta_3d, fi_3d, indexing='ij')
X = R * np.sin(THETA_3d) * np.cos(FI_3d)
Y = R * np.sin(THETA_3d) * np.sin(FI_3d)
Z = R * np.cos(THETA_3d)

fig_3d = plt.figure(figsize=(15, 10))
for i, (u_state, t_actual) in enumerate(zip(snapshots, actual_times)):
    ax = fig_3d.add_subplot(2, 3, i + 1, projection='3d')
    u_plot = u_state[:, 1:N_fi + 1]

    norm = plt.Normalize(vmin=0, vmax=1)
    colors = plt.cm.hot(norm(u_plot))

    surf = ax.plot_surface(X, Y, Z, facecolors=colors,
                           rstride=1, cstride=1, alpha=0.9, shade=False)
    ax.set_title(f't = {t_actual:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=20, azim=-60)

plt.suptitle('3D визуализация диффузии на сфере')
plt.tight_layout()
plt.show()
