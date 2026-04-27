import numpy as np
import matplotlib.pyplot as plt
import matplotlib.path as mpath

L = 1.0
N = 50
dx = L / (N - 1)
dy = dx
D = 1.0

dt = 0.9 * dx**2 / (4 * D)

T = 0.6
Nt = int(T / dt) + 1

x = np.linspace(0, L, N)
y = np.linspace(0, L, N)
X, Y = np.meshgrid(x, y)

u = np.zeros((N, N))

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

u[mask] = 1

def evolve(u, D, dt, dx, dy):
    u_new = u.copy()
    u_new[1:-1, 1:-1] = u[1:-1, 1:-1] + D * dt * (
        (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2 +
        (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    )
    u_new[mask] = 1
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
    u_current = evolve(u_current, D, dt, dx, dy)
    current_time += dt

if len(snapshots) < len(show_times):
    snapshots.append(u_current.copy())
    actual_times.append(current_time)

nrows = 2
ncols = 3
fig, axes = plt.subplots(nrows, ncols, figsize=(12, 8))
axes = axes.flatten()

for i, (ax, u_state, t_actual) in enumerate(zip(axes, snapshots, actual_times)):
    cont = ax.contourf(X, Y, u_state, levels=20, cmap='hot', vmin=0, vmax=1)
    ax.set_title(f't = {t_actual:.4f}')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_aspect('equal')
    plt.colorbar(cont, ax=ax, fraction=0.046, pad=0.04)

plt.suptitle('Диффузия \"Расплывание кляксы в квадрате\"')
plt.tight_layout()
plt.show()
