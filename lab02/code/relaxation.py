"""Изохорическая релаксация CO. Энергии в Дж/кг, время в секундах."""

import numpy as np

from output import COLORS, plt, save, table
from steps import backward, trap, sdirk2, amplification

R, M, MU = 8.314462618, .0280101, 14.0050
TVIB, T0, P0 = 3122., 5000., .5
RHO = P0*101325*M/(R*T0)
CTR = 2.5*R/M
A = 1.16e-3 * MU**.5 * TVIB**(4/3)
B = .015 * MU**.25
METHODS = (backward, trap, sdirk2)
NAMES = ("Неявный Эйлер", "Трапеции", "SDIRK2")


def eps(t):
    return R/M * TVIB / np.expm1(TVIB/t)


def cv(t):
    z = TVIB/t
    return R/M * z*z*np.exp(z) / np.expm1(z)**2


def tv(ev):
    return TVIB / np.log1p(R/M*TVIB/ev)


def tau(t):
    atm = RHO*R*t/(M*101325)
    return np.exp(A*(t**(-1/3)-B)-18.42)/atm


def rhs(y):
    t, ev = y
    q = (eps(t)-ev)/tau(t)
    return np.array([-q/CTR, q])


def jac(y):
    t, ev = y
    rate = 1/tau(t)
    qt = rate*(cv(t) + (eps(t)-ev)*(1/t + A/3*t**(-4/3)))
    return np.array([[-qt/CTR, rate/CTR], [qt, -rate]])


def solve(b, d, x):
    for _ in range(50):
        delta = np.linalg.solve(np.eye(2)-d*jac(x), b+d*rhs(x)-x)
        x = x+delta
        if max(abs(delta)/np.maximum(abs(x), 1.)) < 1e-13:
            return x
    raise ArithmeticError("Не сошлась неявная стадия")


def integrate(method, initial, times):
    states = [initial]
    for step in np.diff(times):
        states.append(method(rhs, states[-1], step, solve))
    return np.array(states)


def regions():
    x, y = np.linspace(-5, 6, 1101), np.linspace(-6, 6, 1201)
    z = x + 1j*y[:, None]
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    rows = []
    for ax, method, label in zip(axes, METHODS, NAMES):
        mod = abs(amplification(method, z))
        ax.grid(False)
        ax.contourf(x, y, mod, levels=[0, 1], colors=["#D2E9F8"])
        ax.contour(x, y, mod, levels=[1], colors=[COLORS[0]])
        ax.axhline(0, c="k", lw=.65, ls=":")
        ax.axvline(0, c="k", lw=.65, ls=":")
        ax.plot([], [], c=COLORS[0], label="|G| = 1")
        ax.fill_between([], [], color="#D2E9F8", label="|G| ≤ 1")
        ax.set(title=label, xlabel="Re z", ylabel="Im z", aspect="equal")
        ax.legend(loc="lower left", fontsize=7)
        rows.append((method.__name__, mod[:, x<=0].max(),
                     *abs(amplification(method, -np.array([100., 1e4, 1e8, 1e12])))))
    table("stability", "method max_left z_m100 z_m1e4 z_m1e8 z_m1e12", rows)
    save(fig, "fig11_sdirk2_region")


def reactor(result):
    initial = np.array([T0, eps(300.)])
    energy = CTR*T0 + initial[1]
    eq = T0
    for _ in range(50):
        change = (CTR*eq + eps(eq) - energy)/(CTR+cv(eq))
        eq -= change
        if abs(change) < 1e-10:
            break
    t_eq = tau(eq)
    lam = -(1+cv(eq)/CTR)/t_eq
    result.update(T_eq=eq, tau_eq=t_eq, lam_eq=lam)

    times = np.r_[0., t_eq*np.geomspace(.001, 20., 200)]
    rows = []
    for m in METHODS:
        states = integrate(m, initial, times)
        t, ev = states.T
        drift = max(abs(CTR*t + ev - energy))/energy
        rows.append((m.__name__, drift, t[-1], tv(ev[-1])))
        assert drift < 1e-12
    table("energy", "method max_drift T_final Tv_final", rows)
    rate = np.array([np.trace(jac(y)) for y in states])
    table("co", "time T Tv lambda lambda_tau", zip(times, t, tv(ev), rate, rate*t_eq))

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    tx = times[1:]/t_eq
    ax.semilogx(tx, t[1:], label="T")
    ax.semilogx(tx, tv(ev[1:]), label="Tᵥ")
    ax.axhline(eq, color="#344556", ls=":", label="Равновесие")
    bx.semilogx(tx, rate[1:]*t_eq, label="След якобиана × τₑ")
    bx.axhline(lam*t_eq, ls=":", label="При равновесии")
    ax.set(title="Релаксация CO", ylabel="Температура, К")
    bx.set(title="Скорость релаксации", ylabel="λ τₑ")
    for a in (ax, bx):
        a.set_xlabel("t / τₑ (лог.)")
        a.legend()
    save(fig, "fig10_relaxation")
    regions()

    ev0 = eps(eq)*(1+1e-6)
    perturbed = np.array([(energy-ev0)/CTR, ev0])
    n = np.arange(41)
    curves = []
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for m, label, style in zip(METHODS, NAMES, ("o-", ".-", "x--")):
        ev = integrate(m, perturbed, n*(100/abs(lam)))[:, 1]
        err = (tv(ev)-eq)/(tv(ev0)-eq)
        curves.append(err)
        ax.plot(n, err, style, label=label, lw=1.2)
    ax.set(xlabel="Шаг n", ylabel="(Tᵥ − Tₑ) / (Tᵥ₀ − Tₑ)", title="Отклонение при τ |λₑ| = 100")
    ax.legend(ncol=3, loc="upper right")
    save(fig, "fig12_lt_sawtooth")
    table("perturbation", "n implicit trapezoid sdirk2", zip(n, *curves))
