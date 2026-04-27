import numpy as np
import matplotlib.pyplot as plt

L = 1.0
N = 50
dx = L / (N - 1)
dy = dx
D = 1

dt = 0.9 * dx**2 / (4 * D)

T = 0.04
Nt = int(T / dt) + 1

x = np.linspace(0, L, N)
y = np.linspace(0, L, N)
X, Y = np.meshgrid(x, y)

u = np.zeros((N, N))
u[0, :] = 1.0
u[-1, :] = 1.0
u[:, 0] = 1.0
u[:, -1] = 1.0


def evolve(u, D, dt, dx, dy):
    u_new = u.copy()
    u_new[1:-1, 1:-1] = u[1:-1, 1:-1] + D * dt * (
        (u[2:, 1:-1] - 2*u[1:-1, 1:-1] + u[:-2, 1:-1]) / dx**2 +
        (u[1:-1, 2:] - 2*u[1:-1, 1:-1] + u[1:-1, :-2]) / dy**2
    )
    u_new[0, :] = 1.0
    u_new[-1, :] = 1.0
    u_new[:, 0] = 1.0
    u_new[:, -1] = 1.0
    return u_new

show_times = [0.0, 0.1*T, 0.2*T, 0.5*T, 0.8*T, T]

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

plt.suptitle('Диффузия от границы (u=1) в квадратную область (начальное u=0 внутри)')
plt.tight_layout()
plt.show()
