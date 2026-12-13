"""Задачи Коши, устойчивость и колебания."""

import numpy as np
from scipy.special import ellipk

from output import COLORS, orders, plt, save, slope, table
from steps import euler, heun, rk4, backward, trap, linear_step, amplification, bisect

LAM, W, W0, THETA = -2., 10., 1., 2.8
T0 = 2*np.pi / W0


def symplectic(force, y, dt):
    q, p = y
    p = p + dt*force(q)
    return np.array([q + dt*p, p])


METHODS = (euler, heun, rk4, backward, trap, symplectic)
LABELS = ("Явный Эйлер", "Хойн", "РК4", "Неявный Эйлер", "Трапеции", "Симпл. Эйлер")
KEYS = ("euler_expl", "heun", "rk4", "euler_impl", "trapz", "sympl")


def orbit_step(method, y, dt, pendulum=False):
    def force(q):
        return -W0**2 * (np.sin(q) if pendulum else q)

    def rhs(state):
        return np.array([state[1], force(state[0])])

    def solve(b, d, x0):
        if not pendulum:
            return np.array([b[0]+d*b[1], b[1]-d*W0**2*b[0]]) / (1+(W0*d)**2)
        x = x0 + dt*rhs(x0)
        for _ in range(50):
            jac = np.array([[1., -d], [d*W0**2*np.cos(x[0]), 1.]])
            delta = np.linalg.solve(jac, b + d*rhs(x) - x)
            x += delta
            if max(abs(delta)) < 1e-12:
                return x
        raise RuntimeError("Ньютон на шаге маятника не сошёлся")

    if method == symplectic:
        return method(force, y, dt)
    if method in (backward, trap):
        return method(rhs, y, dt, solve)
    return method(rhs, y, dt)


def orbit(method, dt, n):
    y = np.empty((n+1, 2))
    y[0] = [1., 0.]
    for j in range(n):
        y[j+1] = orbit_step(method, y[j], dt)
    return y.T


def end_value(method, n, time, lam):
    y = 1.
    dt = time / n
    for _ in range(n):
        y = linear_step(method, y, dt, lam)
    return y


def convergence(result):
    ns = 10 * 2**np.arange(6)
    fig, (ax, zoom) = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = []
    for method, name, key in zip(METHODS, LABELS, KEYS):
        if method == symplectic:
            dt = T0 / ns
            errors = np.array([max(abs(orbit(method, d, n)[0] -
                                       np.cos(W0*d*np.arange(n+1)))) for d, n in zip(dt, ns)])
        else:
            dt = 1 / ns
            errors = np.array([abs(end_value(method, n, 1., LAM)-np.exp(LAM)) for n in ns])
        rows.extend(zip([key]*len(ns), ns, dt, errors, orders(dt, errors)))
        result["p_" + key] = slope(dt[2:], errors[2:])
        ax.loglog(dt, errors, "o-", label=name + (" (C)" if method == symplectic else " (A)"))
    ax.set(title="Сходимость шести методов", xlabel="Шаг τ (лог.)", ylabel="Ошибка E (лог.)")
    ax.legend()
    table("ode", "method N tau E p", rows)
    more = 10 * 2**np.arange(15)
    dt = 1 / more
    e = np.array([abs(end_value(rk4, n, 1., LAM)-np.exp(LAM)) for n in more])
    p = orders(dt, e)
    first = np.flatnonzero(e[1:] >= e[:-1])[0]
    result["tau_rk4_plateau"] = dt[first]
    zoom.loglog(dt, np.where(e>0, e, np.nan), "o-", c=COLORS[2], label="РК4 (A)")
    zoom.loglog(dt[:9], e[4]*(dt[:9]/dt[4])**4, "--", c="#242D36", label="∝ τ⁴")
    zoom.axvline(dt[first], ls=":", color=COLORS[1], label="Начало плато")
    zoom.set(title="Дальнейшее дробление шага", xlabel="Шаг τ (лог.)", ylabel="Ошибка E (лог.)")
    zoom.legend()
    save(fig, "fig04_ode_order")
    table("rk4_roundoff", "N tau E p", zip(more, dt, e, p))
    t = 4*np.pi / W
    table("imaginary", "N tau euler heun",
          ((n, t/n, abs(end_value(euler, n, t, 1j*W)), abs(end_value(heun, n, t, 1j*W)))
           for n in ns))


def stability(result):
    x, y = np.linspace(-5, 3, 801), np.linspace(-5, 5, 1001)
    z = x + 1j*y[:, None]
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.6))
    stats = []
    for ax, method, name in zip(axes.flat, METHODS[:5], LABELS):
        mod = abs(amplification(method, z))
        ax.grid(False)
        ax.contourf(x, y, mod, levels=[0, 1], colors=["#D2E9F8"])
        ax.contour(x, y, mod, levels=[1], colors=[COLORS[0]], linewidths=1.6)
        ax.axhline(0, c="#334455", lw=.65, ls=":")
        ax.axvline(0, c="#334455", lw=.65, ls=":")
        ax.set(title=name, xlabel="Re z", ylabel="Im z", aspect="equal")
        if method in (backward, trap):
            stats.append([method.__name__, mod[:, x<=0].max(),
                          *abs(amplification(method, -10.**np.arange(1, 14, 3)))])
    note = axes[1, 2]
    note.axis("off")
    note.plot([], [], c=COLORS[0], label="Граница |G| = 1")
    note.fill_between([], [], color="#D2E9F8", label="Область |G| ≤ 1")
    note.legend(loc="center", fontsize=11)
    save(fig, "fig05_stability_regions")
    table("implicit_limits", "method max_left z_m10 z_m1e4 z_m1e7 z_m1e10 z_m1e13", stats)
    for method, key in zip(METHODS, ("euler", "heun", "rk4")):
        result["z_real_"+key] = -bisect(lambda r: abs(amplification(method, -r))-1, .5, 4.)
    result["z_imag_rk4"] = bisect(lambda r: abs(amplification(rk4, 1j*r))-1, 1., 4.)
    # Последнее значение таблицы округляем с абсолютной точностью 1e-10.
    result["limG_euler_impl"], result["limG_trapz"] = [round(row[-1], 10) for row in stats]

    def radius(dt):
        matrix = np.column_stack([orbit_step(rk4, v, dt) for v in np.eye(2)])
        return max(abs(np.linalg.eigvals(matrix)))

    result["tau_max_rk4_osc"] = bisect(lambda d: radius(d) - 1, 1/W0, 4/W0)
    assert abs(result["tau_max_rk4_osc"]*W0 / np.sqrt(8) - 1) < 1e-3


def oscillator(result):
    dt = T0/20
    t = np.arange(401)/20
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.9))
    energy, (ax, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    phi = np.linspace(0, 2*np.pi, 251)
    drift = []
    for i, method in enumerate(METHODS):
        q, p = orbit(method, dt, 400)
        panel = axes.flat[i]
        panel.plot(np.cos(phi), -W0*np.sin(phi), "k--", lw=1, label="Точно")
        panel.plot(q[:101], p[:101], ".-", color=COLORS[i], lw=1.15, ms=3, label=LABELS[i])
        panel.set(xlabel="q", ylabel="p", aspect="equal", title=LABELS[i])
        panel.legend(loc="upper right", fontsize=7)
        e = (p*p + (W0*q)**2)/2
        drift.append((KEYS[i], e[-1], e[-1]/e[0]-1, max(abs(e/e[0]-1))))
        ax.semilogy(t, e, color=COLORS[i], label=LABELS[i])
        if method in (rk4, trap, symplectic):
            right.plot(t, e, color=COLORS[i], label=LABELS[i])
        if method in (euler, trap, symplectic):
            result["E_drift_"+KEYS[i]] = abs(e[-1]/e[0]-1)
        if method == symplectic:
            em = e - dt*W0**2*q*p/2
            right.plot(t, em, "k--", label="Модифицированная")
            result["Emod_drift_sympl"] = abs(em[-1]/em[0]-1)
            drift.append(("modified", em[-1], em[-1]/em[0]-1, max(abs(em/em[0]-1))))
    ax.set(xlabel="t / T₀", ylabel="E (лог.)", title="Двадцать периодов")
    right.set(xlabel="t / T₀", ylabel="Энергия", title="Окрестность E₀ = 0,5", xlim=(0, 5))
    for panel in (ax, right):
        panel.legend(ncol=2)
    save(fig, "fig06_phase_portraits")
    save(energy, "fig07_energy")
    table("drift", "method E_end signed_drift max_abs_drift", drift)
    rows = []
    for a in (1.9, 1.99, 2., 2.01, 2.1):
        q, p = orbit(symplectic, a/W0, 100)
        rows.append((a, max(abs(q)), q[-1], p[-1]))
    table("symplectic_boundary", "omega_tau max_q q100 p100", rows)


def period(theta, n, method=rk4):
    dt = T0/n
    y = np.array([theta, 0.])
    zeros = []
    for j in range(5*n):
        new = orbit_step(method, y, dt, pendulum=True)
        if y[1]*new[1] <= 0 and y[1] != 0:
            zeros.append(dt*(j + y[1]/(y[1]-new[1])))
            if len(zeros) == 2:
                return 2*(zeros[1]-zeros[0])
        y = new
    raise RuntimeError("Не найдены два поворота")


def pendulum(result):
    def exact(a):
        return 4/W0*ellipk(np.sin(a/2)**2)

    ns = 40 * 2**np.arange(6)
    refined = np.array([period(THETA, n) for n in ns])
    assert f"{refined[-1]:.5g}" == f"{refined[-2]:.5g}"
    result.update(T_pend_num=refined[-1], T_pend_ell=exact(THETA))
    table("period", "N tau T err", zip(ns, T0/ns, refined, abs(refined-exact(THETA))))
    table("implicit_pendulum", "method N T",
          ((m.__name__, n, period(THETA, n, m)) for m in (backward, trap) for n in (640, 1280)))
    angles = np.r_[.001, np.arange(.05, 3., .05), 2.99]
    periods = np.array([period(a, ns[-1]) for a in angles])
    fig, (ax, detail) = plt.subplots(1, 2, figsize=(10, 4), width_ratios=(1.65, 1))
    ax.plot(angles, exact(angles), label="Эллиптический интеграл")
    ax.plot(angles, periods, "o", ms=3.5, mfc="white", label="РК4")
    ax.axhline(T0, ls=":", color=COLORS[2], label="2π / ω₀")
    ax.set(xlabel="Начальный угол θ₀, рад", ylabel="Период T", title="Период маятника")
    detail.plot(angles, 1e9*(periods-exact(angles)), ".-", label="РК4 − точное")
    detail.set(xlabel="Начальный угол θ₀, рад", ylabel="Разность × 10⁹", title="Ошибка интерполяции и шага")
    ax.legend()
    detail.legend()
    save(fig, "fig08_pendulum_period")
    table("amplitude", "theta T_num T_exact", zip(angles, periods, exact(angles)))
