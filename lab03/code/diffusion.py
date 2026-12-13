"""Диффузия на отрезке с нулевыми граничными условиями."""

import numpy as np

from output import plt, save, table
from steps import euler, backward, trap, sdirk2, thomas, amplification

N, R, NU = 140, 40., 1.
H = 1/N
X = np.arange(N+1)*H


def initial():
    j = np.arange(1, N)
    return np.where((4*j == N) | (4*j == 3*N), .5,
                    ((4*j > N) & (4*j < 3*N)).astype(float))


def full(x):
    return np.r_[0., x, 0.]


def rhs(u):
    v = full(u)
    return NU*(v[2:] - 2*u + v[:-2])/H**2


def solve(b, d, x0):
    r = NU*d/H**2
    off = np.full(len(b)-1, -r)
    return thomas(off, np.full_like(b, 1+2*r), off, b)


def exact(t):
    kpi = np.arange(1, 10*N+1)*np.pi
    coeff = 2*(np.cos(kpi/4) - np.cos(3*kpi/4))/kpi
    return (coeff*np.exp(-NU*t*kpi**2)) @ np.sin(np.outer(kpi, X))


def explicit(result):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4))
    rows = []
    for ax, r in zip(axes, (.49, .51)):
        dt = r*H**2/NU
        u = initial()
        if r < .5:
            ax.plot(X, full(u), "k--", lw=1, label="t = 0")
        for j in range(1, round(.1/dt)+1):
            u = euler(rhs, u, dt)
            if r < .5 and j in (20, 200, 1000, round(.1/dt)):
                ax.plot(X, full(u), label=f"t = {j*dt:g}")
            if max(abs(u)) > 10:
                result["n_ftcs_051"] = j
                ax.plot(X, full(u), lw=1, label=f"n = {j}")
                ax.plot(X, exact(j*dt), "k--", label="Точно")
                break
        rows.append((r, j, j*dt, max(abs(u)), max(abs(full(u) - exact(j*dt)))))
        ax.set(title=f"Явная схема, r = {r:g}", xlabel="x", ylabel="u")
        ax.legend()
    table("ftcs", "r steps time max_abs error", rows)
    save(fig, "fig09_ftcs")


def implicit(result):
    dt = R*H**2/NU
    z = -4*R*np.cos(np.pi*H/2)**2
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7))
    panels = {1: axes[0, 0], 2: axes[0, 1], 5: axes[0, 2], 20: axes[1, 0]}
    for j, ax in panels.items():
        ax.plot(X, exact(j*dt), "k--", zorder=5, label="Точно", lw=1.1)
        ax.set(title=f"Шаг {j}", xlabel="x", ylabel="u")
    tv_ax, err_ax = axes[1, 1:]
    rows, history, final_errors = [], [], {}
    for m, label, key in zip((backward, trap, sdirk2),
                              ("Неявный Эйлер", "Кранк–Николсон", "SDIRK2"),
                              ("ie", "cn", "sdirk2")):
        u = initial()
        tv0 = abs(np.diff(full(u))).sum()
        ratio = [1.]
        errors = []
        for j in range(1, 21):
            u = m(rhs, u, dt, solve)
            v = full(u)
            ratio.append(abs(np.diff(v)).sum()/tv0)
            errors.append(max(abs(v-exact(j*dt))))
            if j in panels:
                panels[j].plot(X, v, label=label, lw=1.3)
            history.append((key, j, ratio[-1], errors[-1]))
        tv_ax.plot(ratio, ".-", label=label)
        err_ax.semilogy(np.arange(1, 21), errors, ".-", label=label)
        factor = float(amplification(m, z))
        if m == trap:
            result.update(G_cn=factor, tvmax_cn=max(ratio))
        final_errors["err_"+key+"_20"] = errors[-1]
        rows.append((key, z, factor, max(ratio), ratio[-1], errors[-1]))
    result.update(final_errors)
    tv_ax.set(title="Полная вариация", xlabel="Шаг n", ylabel="TV / TV₀")
    err_ax.set(title="Отклонение от ряда Фурье", xlabel="Шаг n", ylabel="Макс. ошибка (лог.)")
    for ax in axes.flat:
        ax.legend(fontsize=7.1)
    save(fig, "fig10_implicit")
    table("implicit", "method z G tv_max tv_end error", rows)
    table("implicit_history", "method n tv error", history)
