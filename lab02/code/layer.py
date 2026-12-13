"""Задачи Блазиуса и Фолкнера–Скэна на равномерной сетке."""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from iterations import rates, last
from output import plt, save, table, orders, slope, COLORS
from steps import thomas, euler, backward, trap

N = 144


def primitive(u, h):
    return np.r_[0., .5*h*np.cumsum(u[1:]+u[:-1])]


def shear(u, h):
    return (-3*u[0] + 4*u[1] - u[2])/(2*h)


def interior(f, u, h, a=.5, b=0.):
    return ((u[:-2] - 2*u[1:-1] + u[2:]) / h**2 +
            a*f[1:-1]*(u[2:]-u[:-2])/(2*h) + b*(1 - u[1:-1]**2))


def picard(u, h):
    path = [u]
    for _ in range(100):
        v = .25*h*primitive(u, h)[1:-1]
        rhs = np.zeros_like(v)
        rhs[-1] = -1-v[-1]
        x = thomas(1-v[1:], np.full_like(v, -2.), 1+v[:-1], rhs)
        path.append(np.r_[0., x, 1.])
        if max(abs(x-u[1:-1])) < 1e-9:
            return np.array(path)
        u = path[-1]
    raise ArithmeticError("Пикар не сошёлся")


def newton_step(f, u, h, a, b):
    # Нумерация столбцов: сначала f₀,...,fₙ, затем u₀,...,uₙ.
    n = len(u)-1
    m = n+1
    res = np.r_[f[0], f[1:]-f[:-1]-.5*h*(u[1:]+u[:-1]),
                u[0], interior(f, u, h, a, b), u[-1]-1]
    jac = lil_matrix((2*m, 2*m))
    jac[0, 0] = jac[m, m] = jac[-1, -1] = 1.
    i = np.arange(1, n+1)
    jac[i, i], jac[i, i-1] = 1., -1.
    jac[i, m+i] = jac[i, m+i-1] = -h/2
    i = i[:-1]
    jac[m+i, i] = a*(u[i+1]-u[i-1])/(2*h)
    jac[m+i, m+i-1] = 1/h**2 - a*f[i]/(2*h)
    jac[m+i, m+i] = -2/h**2 - 2*b*u[i]
    jac[m+i, m+i+1] = 1/h**2 + a*f[i]/(2*h)
    df, du = np.split(spsolve(jac.tocsr(), -res), 2)
    return f+df, u+du


def newton(u, h, beta=None, fixed=None):
    a, b = (.5, 0.) if beta is None else (1., beta)
    path, f = [u], primitive(u, h)
    for _ in range(fixed or 40):
        f, v = newton_step(f, u, h, a, b)
        path.append(v)
        if fixed is None and max(abs(v-u)) < 1e-9:
            return np.array(path)
        u = v
    if fixed is None:
        raise ArithmeticError("Ньютон не сошёлся")
    return np.array(path)


def start(n, length=10):
    u = np.tanh(np.linspace(0, length, n+1))
    u[-1] = 1.
    return u


def grid_study(result, s_ref, beta):
    runs, histories = [], []
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5))
    for j, (length, n) in enumerate([(10, 100), (10, 200), (10, 400), (10, 800),
                                     (8, 320), (15, 600)]):
        h = length/n
        u = start(n, length)
        pn, nn = picard(u, h), newton(u, h)
        for label, path, style in [("Пикар", pn, "-"), ("Ньютон", nn, "--")]:
            err = np.max(abs(path-nn[-1]), axis=1)
            p, q = rates(err)
            histories.extend((length, n, label, k, err[k], p[k], q[k]) for k in range(len(path)))
            if label == "Пикар":
                q_pic = np.median(q[np.isfinite(q)][-4:])
            if length == 10:
                ax.semilogy(np.where(err>0, err, np.nan), style, color=COLORS[j],
                            marker="os^D"[j], ms=3, label=f"{label}, {n}")
        s = shear(nn[-1], h)
        runs.append((length, n, len(pn)-1, q_pic, len(nn)-1, last(p), s))
        if length == 10 and n == 400:
            result.update(s_fd_400=s, q_picard=q_pic, n_newton_fd=len(nn)-1)
    table("grid_iterations", "length N Picard q Newton p wall", runs)
    table("grid_history", "length N method k error p q", histories)
    ns = 50 * 2**np.arange(6)
    h = 10 / ns
    vals = np.array([shear(newton(start(n), d)[-1], d) for n, d in zip(ns, h)])
    err = abs(vals-s_ref)
    result["p_fd"] = slope(h[2:], err[2:])
    table("grid_error", "N h wall error p", zip(ns, h, vals, err, orders(h, err)))
    ax.set(title="Итерации при η∞ = 10", xlabel="Итерация k", ylabel="Норма ошибки u (лог.)")
    ax.legend(ncol=2, fontsize=7.6)
    bx.loglog(h, err, "o-", label="По разности на стенке")
    bx.loglog(h, err[-1]*(h/h[-1])**2, "k--", lw=1, label="∝ h²")
    bx.set(title="Трение на стенке", xlabel="h (лог.)", ylabel="Ошибка f″(0) (лог.)")
    bx.legend()
    save(fig, "fig06_fd_convergence")
    rows = []
    for b, length in ((beta, 10), (1., 12), (1., 20)):
        n = length*40
        path = newton(start(n, length), length/n, b)
        rows.append((b, length, n, len(path)-1, shear(path[-1], length/n)))
    result["s_fd_var"] = rows[0][-1]
    table("grid_fs", "beta length N steps wall", rows)


class PseudoTime:
    """Вектор состояния содержит только внутренние скорости."""

    def __init__(self, n):
        self.h = 10/n
        self.eye = np.eye(n-1)
        self.integral = self.h*(np.tril(np.ones_like(self.eye)) - .5*self.eye)

    def g(self, x):
        u = np.r_[0., x, 1.]
        return interior(primitive(u, self.h), u, self.h)

    def jac(self, x):
        h = self.h
        u = np.r_[0., x, 1.]
        v = primitive(u, h)[1:-1]/(4*h)
        du = (u[2:]-u[:-2])/(4*h)
        return (np.diag(1/h**2-v[1:], -1) - 2/h**2*self.eye
                + np.diag(1/h**2+v[:-1], 1) + du[:, None]*self.integral)

    def linear(self, x, dt):
        return x + np.linalg.solve(self.eye/dt - self.jac(x), self.g(x))

    def solve(self, rhs, d, x):
        for _ in range(50):
            delta = np.linalg.solve(self.eye - d*self.jac(x), rhs + d*self.g(x) - x)
            x = x + delta
            if max(abs(delta)) < 1e-9:
                return x
        raise ArithmeticError("Ньютон на шаге установления не сошёлся")

    def march(self, x, scheme, dt, count=None):
        res = [np.max(abs(self.g(x)))]
        for _ in range(count or 200000):
            prev = x
            if scheme == euler:
                x = euler(self.g, x, dt)
            elif scheme == "SER":
                x = self.linear(x, dt)
            else:
                x = scheme(self.g, x, dt, self.solve)
            res.append(np.max(abs(self.g(x))))
            if not count and (res[-1] < 1e-6 or res[-1] > 1e10):
                break
            if scheme == "SER":
                dt *= res[-2]/res[-1]
        return np.array(res), prev, x


def spectrum(result):
    rows = []
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for n in (50, 100, N, 200, 400):
        model = PseudoTime(n)
        stationary = newton(start(n), 10/n)[-1, 1:-1]
        vals = np.linalg.eigvals(model.jac(stationary))
        fastest, slowest = min(vals.real), max(vals.real)
        rows.append((n, fastest, slowest, fastest/slowest, -4/model.h**2, max(abs(vals.imag))))
        if n == N:
            result.update(lam_max=fastest, lam_min=slowest)
        ax.scatter(-vals.real, np.full(n-1, n), s=8, alpha=.72, label=f"N = {n}")
    ax.set_xscale("log")
    ax.set(title="Спектр в стационарной точке", xlabel="−Re λ (лог.)", ylabel="N",
           yticks=[50, 100, N, 200, 400], ylim=(20, 480))
    ax.legend(ncol=5, loc="upper center", fontsize=8)
    save(fig, "fig07_spectrum")
    table("spectrum", "N fast slow stiffness estimate max_imag", rows)


def evolution(result):
    h = 10/N
    sys = PseudoTime(N)
    ref = newton(start(N), h, fixed=6)
    x0 = ref[0, 1:-1]
    eq = ref[-1, 1:-1]
    critical = 2/abs(result["lam_max"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    runs, histories = [], []
    trials = [(euler, .98*critical, "Явный, 0,98 τкр"), (euler, 1.02*critical, "Явный, 1,02 τкр"),
              (backward, 1, "Неявный, τ = 1"), (backward, 10, "Неявный, τ = 10"),
              (backward, 100, "Неявный, τ = 100"), (trap, 10, "Трапеции, τ = 10")]
    for j, (method, dt, label) in enumerate(trials):
        r, prev, x = sys.march(x0, method, dt, 300 if method == trap else None)
        runs.append((method.__name__, dt, len(r)-1, r[-1]))
        histories.extend((method.__name__, dt, k, v) for k, v in enumerate(r))
        ax.loglog(np.arange(1, len(r)+1), r, label=label, lw=1.2)
        if j in (0, 2, 4):
            result[{0:"n_explicit", 2:"n_ie_1", 4:"n_ie_100"}[j]] = len(r)-1
    before, after = prev-eq, x-eq
    result["q_trapz"] = (after@before)/(before@before)
    table("march", "scheme tau steps residual", runs)
    table("residual", "scheme tau k norm", histories)
    ax.set(title="Установление из tanh η", xlabel="Шаг n + 1 (лог.)", ylabel="Норма G (лог.)")
    ax.legend(fontsize=8, ncol=2)
    eta = np.linspace(0, 10, N+1)[1:-1]
    bx.plot(eta, before, label="n = 299")
    bx.plot(eta, after, "--", label="n = 300")
    bx.set(title="Трапеции при τ = 10", xlabel="η", ylabel="uⁿ − u*")
    bx.legend()
    save(fig, "fig08_pseudotime")
    x = x0
    rows = []
    for k in range(1, 7):
        x = sys.linear(x, 1e12)
        sn = shear(ref[k], h)
        st = shear(np.r_[0., x, 1.], h)
        rows.append((k, sn, st, abs(sn-st)))
    table("newton_limit", "k newton linearized difference", rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    eta = np.linspace(0, 10, N+1)
    bad = [(eta >= 5).astype(float), np.sin(np.pi*eta/20)**8]
    rows = []
    for u, ax, key, name in zip(bad, axes, ("a", "b"), ("Ступенька", "Восьмая степень синуса")):
        path = newton(u, h, fixed=40)
        rn = [max(abs(sys.g(v[1:-1]))) for v in path]
        rs, _, _ = sys.march(u[1:-1], "SER", .1)
        result["n_ser_"+key] = len(rs)-1
        for label, res in (("Ньютон", rn), ("Установление", rs)):
            rows.extend((key, label, k, r) for k, r in enumerate(res))
            ax.semilogy(res, ".-", label=label)
        ax.axhline(1e-6, ls=":", lw=1, c="black")
        ax.set(title=name, xlabel="Номер итерации", ylabel="Норма G (лог.)")
        ax.legend()
    save(fig, "fig09_globalization")
    table("initial_guesses", "case method k residual", rows)
