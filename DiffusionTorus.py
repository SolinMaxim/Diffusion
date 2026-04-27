import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath
import math

pi = math.pi
r = 2
R = 10
L = 1.0
N = 360

d_r = pi / 180
D = 1.0

dt = 0.9 * d_r ** 2 / (4 * D)

T = 0.1
Nt = int(T / dt) + 1
fi = np.linspace(0, 2 * pi, N + 2)
ksi = np.linspace(0, 2 * pi, N + 2)
FI, KSI = np.meshgrid(fi, ksi)

u = np.zeros((N + 2, N + 2))

ksi_fi = np.zeros((N + 2, N + 2, 2))

points = np.random.randint(0, N, size=(10 , 2))

center = np.mean(points, axis=0)
angles = np.arctan2(points[:,1] - center[1], points[:,0] - center[0])
ordered_points = points[np.argsort(angles)]

x = np.arange(N)
y = np.arange(N)
xx, yy = np.meshgrid(x, y, indexing='xy')

grid_points = np.vstack([xx.ravel(), yy.ravel()]).T
path = mpath.Path(ordered_points)
mask = path.contains_points(grid_points).reshape((N, N))

u[1 : N + 1, 1 : N + 1][mask] = 1


for i in range(1, N + 1):
    for j in range(1, N + 1):
        ksi_fi[i, j, 0] = i * 2 * pi / N   # ksi
        ksi_fi[i, j, 1] = j * 2 * pi / N   # fi

for i in range(1,N + 1):
    u[0, i] = u[-2, i]
    u[i, 0] = u[i, -2]
    u[-1, i] = u[1, i]
    u[i, -1] = u[i, 1]

    ksi_fi[0, i] = ksi_fi[-2, i]
    ksi_fi[i, 0] = ksi_fi[i, -2]
    ksi_fi[-1, i] = ksi_fi[1, i]
    ksi_fi[i, -1] = ksi_fi[i, 1]

def h2(ksi):
    return (1 + (r/R) * np.sin(ksi / r))

def evolve(u, D, dt, dr):
    u_new = u.copy()
    u_new[1:-1, 1:-1] = u[1:-1, 1:-1] + D * dt * (
        -((h2(ksi_fi[1:-1, 1:-1,0]) * (h2(ksi_fi[1:-1, 1:-1,0] + dr/2) + h2(ksi_fi[1:-1, 1:-1,0] - dr/2)) + 2)
        / ((dr * h2(ksi_fi[1:-1, 1:-1, 0])) ** 2)) * u[1:-1, 1:-1] +
        (h2(ksi_fi[1:-1, 1:-1,0] - dr / 2) / ((dr ** 2) * h2(ksi_fi[1:-1, 1:-1,0])) * u[:-2, 1:-1]) +
        (h2(ksi_fi[1:-1, 1:-1,0] + dr / 2) / ((dr ** 2) * h2(ksi_fi[1:-1, 1:-1,0])) * u[2:, 1:-1]) +
        (1 / ((dr * h2(ksi_fi[1:-1, 1:-1,0])) ** 2) * u[1:-1, 2:]) +
        (1 / ((dr * h2(ksi_fi[1:-1, 1:-1,0])) ** 2) * u[1:-1, :-2])
    )
    u[0]
    for i in range(1, N + 1):
        u_new[0, i] = u_new[-2, i]
        u_new[i, 0] = u_new[i, -2]
        u_new[-1, i] = u_new[1, i]
        u_new[i, -1] = u_new[i, 1]
    return u_new

show_times = [0.0, 0.01, 0.02, 0.05, 0.08, T]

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
    u_current = evolve(u_current, D, dt, d_r)
    current_time += dt

if len(snapshots) < len(show_times):
    snapshots.append(u_current.copy())
    actual_times.append(current_time)

nrows = 2
ncols = 3
fig, axes = plt.subplots(nrows, ncols, figsize=(12, 8))
axes = axes.flatten()

for i, (ax, u_state, t_actual) in enumerate(zip(axes, snapshots, actual_times)):
    cont = ax.contourf(FI, KSI, u_state, levels=20, cmap='hot')
    ax.set_title(f't = {t_actual:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    plt.colorbar(cont, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle('Диффузия \"Расплывание кляксы на торе\"')
plt.tight_layout()
plt.show()

ksi_3d = ksi[1:-1]
fi_3d = fi[1:-1]
KSI_3d, FI_3d = np.meshgrid(ksi_3d, fi_3d, indexing='ij')
X = (R + r * np.cos(KSI_3d)) * np.cos(FI_3d)
Y = (R + r * np.cos(KSI_3d)) * np.sin(FI_3d)
Z = r * np.sin(KSI_3d)

fig_3d = plt.figure(figsize=(15, 10))
for i, (u_state, t_actual) in enumerate(zip(snapshots, actual_times)):
    ax = fig_3d.add_subplot(2, 3, i + 1, projection='3d')
    u_plot = u_state[1: N + 1, 1:N + 1]

    norm = plt.Normalize(vmin=0, vmax=1)
    colors = plt.cm.hot(norm(u_plot))

    surf = ax.plot_surface(X, Y, Z, facecolors=colors,
                           rstride=1, cstride=1, alpha=0.9, shade=False)
    ax.set_title(f't = {t_actual:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_box_aspect([1, 1, r/R])
    ax.view_init(elev=20, azim=-60)

plt.suptitle('3D визуализация диффузии на торе')
plt.tight_layout()
plt.show()
