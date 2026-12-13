"""Вариант 11. Разности, квадратуры и смешанная краевая задача."""

import numpy as np
from scipy.linalg import solve_banded

from output import COLORS, orders, plt, save, slope, table


def f(x):
    return x / (1 + x*x)


def derivative(result):
    x = .7
    exact = (1 - x*x) / (1 + x*x)**2
    h = 10.**(-np.arange(41) / 4)
    d = np.array([(f(x+h) - f(x)) / h,
                  (f(x+h) - f(x-h)) / (2*h),
                  (f(x-2*h) - 8*f(x-h) + 8*f(x+h) - f(x+2*h)) / (12*h)])
    errors = abs(d - exact)
    columns = [h]
    fits = []
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    # Окна выбраны по локальным порядкам. На правой ветви наклон свободный.
    for i, (name, e, span, tail, label) in enumerate(zip(
            ("forward", "central", "five"), errors,
            (slice(10, 26), slice(6, 18), slice(4, 12)), (33, 24, 16),
            ("Правая", "Центральная", "Пятиточечная"))):
        columns.extend((e, orders(h, e)))
        p, log_a = np.polyfit(np.log(h[span]), np.log(e[span]), 1)
        a = np.exp(log_a)
        prod = e[tail:] * h[tail:]
        b = np.exp(np.mean(np.log(prod[prod > 0])))
        opt = (b / a)**(1 / (p + 1))
        fits.append((name, h[span][-1], h[span][0], h[tail], p, a, b, opt, min(e)))
        result["p_" + name] = p
        color = COLORS[i]
        ax.loglog(h, e, "o-", lw=1, ms=3, c=color, label=label)
        t = np.geomspace(opt/5, .45, 80)
        ax.plot(t, a*t**p, "--", c=color, lw=1.3, label="A hᵖ" if i == 0 else None)
        t = np.geomspace(h[-1], 5*opt, 80)
        ax.plot(t, b/t, ":", c=color, lw=1.8, label="B / h" if i == 0 else None)
        ax.scatter(opt, b/opt, color=color, edgecolor="white", zorder=4, s=48)
    ax.set(xlabel="Шаг h (лог.)", ylabel="Абсолютная ошибка ε (лог.)",
           title="Производная в точке x = 0,7")
    ax.legend(ncol=2, loc="upper left")
    save(fig, "fig01_deriv_error")
    third = -6 * (x**4 - 6*x*x + 1) / (1 + x*x)**4
    delta = np.finfo(float).eps * abs(f(x))
    result.update(h_opt_central_meas=fits[1][-2],
                  h_opt_central_theory=(3*delta/abs(third))**(1/3),
                  eps_min_central=errors[1].min())
    table("derivative", "h E1 p1 E2 p2 E4 p4", zip(*columns))
    table("fits", "method h_min h_max h_round_max p A B h_cross E_min", fits)


def quadrature(result):
    ns = 10 * 2**np.arange(14)
    steps = 3 / ns
    exact = np.log(10.) / 2
    samples = []
    for n, h in zip(ns, steps):
        x = h * np.arange(n+1)
        y, mid = f(x), f(x[:-1] + h/2)
        samples.append([h*y[:-1].sum(), h*mid.sum(),
                        h*(.5*y[0] + y[1:-1].sum() + .5*y[-1]),
                        h/6*(y[:-1] + 4*mid + y[1:]).sum()])
    signed = np.array(samples).T - exact
    ratio = signed[2] / signed[1]
    fig, ax = plt.subplots(figsize=(8, 4.7))
    columns = [ns, steps]
    for i, (key, label, err) in enumerate(zip(
            ("rect_left", "midpoint", "trapezoid", "simpson"),
            ("Левые прямоугольники", "Средние прямоугольники", "Трапеции", "Симпсон"),
            abs(signed))):
        span = slice(2, 8) if i == 3 else slice(6, 13)
        result["p_" + key] = slope(steps[span], err[span])
        columns.extend((err, orders(steps, err)))
        ax.loglog(steps, np.where(err > 0, err, np.nan), "o-", label=label)
    plateau = np.flatnonzero(abs(signed[3]) <= 2*np.spacing(exact))[0]
    ax.axvline(steps[plateau], color="#455664", ls=":", label="Уровень округления")
    ax.set(xlabel="Шаг h (лог.)", ylabel="|Q − I| (лог.)", title="Интеграл на отрезке [0, 3]")
    ax.legend()
    save(fig, "fig02_quad_error")
    result.update(ratio_trap_mid=ratio[-1], N_simpson_plateau=ns[plateau])
    columns.extend((ratio, signed[0]/steps))
    table("quadrature", "N h E_left p_left E_mid p_mid E_trap p_trap E_simp p_simp ratio left_over_h",
          zip(*columns))


def bvp(n):
    h = 1/n
    x = np.arange(n+1) * h
    t = np.tanh(2*x - 1)
    exact = t + np.sin(x)
    source = t * (1 - 8*(1-t*t))
    gamma = 2/np.cosh(1)**2 + np.cos(1)

    # Внутренние строки умножены на h², правая граничная на 2h.
    band = np.zeros((4, n+1))
    band[0, 2:] = 1
    band[1, 1:n] = h*h - 2
    band[1, 0], band[1, n] = 1, 3
    band[2, :n-1] = 1
    band[2, n-1], band[3, n-2] = -4, 1
    rhs = np.r_[exact[0], h*h*source[1:n], 2*h*gamma]
    error = solve_banded((2, 1), band, rhs) - exact
    r = (exact[2:] - 2*exact[1:-1] + exact[:-2])/h**2 + exact[1:-1] - source[1:-1]
    r_end = (3*exact[-1] - 4*exact[-2] + exact[-3])/(2*h) - gamma
    return max(abs(error)), np.sqrt(h * (error @ error)), max(abs(r)), abs(r_end)


def manufactured(result):
    ns = 20 * 2**np.arange(7)
    h = 1 / ns
    errors = np.array([bvp(n) for n in ns]).T
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    columns = [ns, h]
    for i, (key, err, name) in enumerate(zip(
            ("bvp_inf", "bvp_l2", "resid_interior", "resid_boundary"), errors,
            ("Максимум", "Норма L₂", "Внутри", "Правая граница"))):
        result["p_" + key] = slope(h[2:], err[2:])
        columns.extend((err, orders(h, err)))
        axes[i//2].loglog(h, err, "o-", label=name)
    for ax, title in zip(axes, ("Ошибка решения", "Невязка точной функции")):
        ax.set(xlabel="Шаг h (лог.)", ylabel="Норма (лог.)", title=title)
        ax.legend()
    save(fig, "fig03_mms_bvp")
    table("bvp", "N h Linf p_inf L2 p_2 r_int p_int r_end p_end", zip(*columns))
