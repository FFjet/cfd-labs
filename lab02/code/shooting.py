"""Пристрелка. beta=None задаёт нормировку Блазиуса."""

import numpy as np

from iterations import rates, last
from output import plt, save, table, orders, slope
from steps import rk4

BETA = .2
TOL = 1e-9


def integrate(s, beta=None, length=10, h=.01, profile=False):
    a, b = (.5, 0.) if beta is None else (1., beta)

    def rhs(y):
        f, u, v, g, w, z = y
        return np.array([u, v, -a*f*v - b*(1-u*u), w, z, -a*(f*z+g*v) + 2*b*u*w])

    zero = np.zeros_like(s, dtype=float)
    y = np.array([zero, zero, s, zero, zero, zero+1])
    path = [y] if profile else None
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(1, round(length/h)+1):
            y = rk4(rhs, y, h)
            if profile:
                path.append(y)
            if y.ndim == 1 and not abs(y[1]) < 1e10:
                raise ArithmeticError(j*h)
    return np.array(path).T if profile else (y[1]-1, y[4])


def newton(start, beta=None, length=10, h=.01, delta=None, tol=TOL):
    values = [start]
    for _ in range(40):
        s = values[-1]
        try:
            phi, der = integrate(s, beta, length, h)
            if delta is not None:
                der = (integrate(s+delta, beta, length, h)[0] - phi) / delta
        except ArithmeticError:
            break
        if der == 0 or not np.isfinite(der):
            break
        values.append(s-phi/der)
        if abs(values[-1]-s) < tol:
            return np.array(values), True
    return np.array(values), False


def root(start, beta=None, length=10, h=.01):
    seq, ok = newton(start, beta, length, h, tol=1e-13)
    if not ok:
        raise ArithmeticError((start, beta, length, h))
    return seq[-1]


def secant(fun, x0, x1):
    xs = [x0, x1]
    prev = fun(x0)
    for _ in range(40):
        val = fun(xs[-1])
        step = val*(xs[-1]-xs[-2])/(val-prev)
        xs.append(xs[-1]-step)
        if abs(step) < TOL:
            return np.asarray(xs)
        prev = val
    raise ArithmeticError("Метод секущих не сошёлся")


def blasius(result):
    s_ref = root(1.)
    # phi' отличается от производной f' на нуль, масштаб округления задаёт f' ≈ 1.
    d_opt = 3*s_ref*np.sqrt(2*np.finfo(float).eps)
    series = {"Ньютон": newton(1.)[0],
              "Секущие": secant(lambda s: integrate(s)[0], 1., .9),
              "δ = 0,1": newton(1., delta=.1)[0],
              "δ = 0,01": newton(1., delta=.01)[0],
              "δ опт.": newton(1., delta=d_opt)[0]}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rows = []
    for i, (name, seq) in enumerate(series.items()):
        e = abs(seq - s_ref)
        p, q = rates(e)
        if i == 0:
            result["s_newton"] = seq[-1]
        if i == 1:
            result["p_secant"] = last(p)
        if i == 2:
            result["q_fd_1"] = last(q)
        rows.extend(zip([name]*len(seq), range(len(seq)), seq, e, p, q))
        ax.semilogy(np.where(e>0, e, np.nan), marker="os^Dv"[i], ls="--" if i==4 else "-",
                    label=name)
    ax.set(title="Подбор начального трения", xlabel="Итерация k", ylabel="|sₖ − s*| (лог.)")
    ax.legend()
    save(fig, "fig02_shooting_iterations")
    table("shooting", "method k s error p q", rows)

    end = integrate(1.)[0]+1
    crit = (3/end)**1.5
    result.update(s_invariance=end**(-1.5), s0_crit=crit)
    tests = []
    for x in (crit-.01, crit+.01, 2.):
        phi, der = integrate(x)
        s1 = x-phi/der
        stop = np.nan
        try:
            integrate(s1)
        except ArithmeticError as exc:
            stop = exc.args[0]
        tests.append((x, s1, stop))
    table("first_step", "s0 s1 breakdown_eta", tests)
    eta = np.arange(1001)*.01
    f, u, v = integrate(s_ref, profile=True)[:3]
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for arr, label in zip((f, u, v), ("f", "f′", "f″")):
        ax.plot(eta, arr, label=label)
    ax.set(xlabel="η", ylabel="Значение функции", title="Пограничный слой на пластине")
    ax.legend()
    save(fig, "fig01_blasius_profiles")

    def quad(y):
        return .005*(y[:-1]+y[1:]).sum()
    j = np.flatnonzero(u >= .99)[0]
    eta99 = eta[j-1] + .01*(.99-u[j-1])/(u[j]-u[j-1])
    table("blasius", "Fprime d_opt displacement quad_displacement momentum cf_scaled eta99",
          [(end, d_opt, 10-f[-1], quad(1-u), quad(u*(1-u)), 2*s_ref, eta99)])

    lengths = np.arange(4, 11)
    ref_l = root(.33, length=14, h=.005)
    values_l = np.array([root(.33, length=L, h=.005) for L in lengths])
    e_l = abs(values_l-ref_l)
    h = .2 * .5**np.arange(5)
    ref_h = root(.33, h=.2/128)
    values_h = np.array([root(.33, h=d) for d in h])
    e_h = abs(values_h-ref_h)
    result["p_rk4_h"] = slope(h[1:], e_h[1:])
    result.update(delta_star=10-f[-1], eta_99=eta99)
    table("shoot_length", "length s error ref", zip(lengths, values_l, e_l, [ref_l]*7))
    table("shoot_mesh", "h s error p ref", zip(h, values_h, e_h, orders(h, e_h), [ref_h]*5))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4))
    ax.semilogy(lengths, e_l, "o-", label="h = 0,005")
    bx.loglog(h, e_h, "o-", label="η∞ = 10")
    bx.plot(h, e_h[2]*(h/h[2])**4, "k--", lw=1, label="∝ h⁴")
    bx.set_xticks(h, [f"{d:g}" for d in h])
    bx.xaxis.set_minor_formatter(plt.NullFormatter())
    for a, title, xlabel in zip((ax, bx), ("Обрезание области", "Шаг РК4"), ("η∞", "h (лог.)")):
        a.set(title=title, xlabel=xlabel, ylabel="Ошибка f″(0) (лог.)")
        a.legend()
    save(fig, "fig03_shooting_errors")
    return s_ref


def basin(result, target, fold_error):
    starts = np.arange(50, 301)/100
    edges, rows = [], []
    for length in (6, 8, 10, 12, 14):
        s = starts.copy()
        active = np.ones(s.size, dtype=bool)
        count = np.zeros(s.size, dtype=int)
        # Каждая колонка блока РК4 — своя независимая пристрелка.
        for k in range(1, 41):
            idx = np.flatnonzero(active)
            if not len(idx):
                break
            phi, der = integrate(s[idx], 1., length)
            with np.errstate(invalid="ignore", divide="ignore"):
                ds = phi/der
            s[idx] -= ds
            done = abs(ds) < TOL
            count[idx[done & (abs(s[idx]-target) < 1e-5)]] = k
            active[idx] = ~done & np.isfinite(ds) & (abs(phi)<1e10)
        low = high = np.argmin(abs(starts-target))
        assert count[low] != 0
        while low and count[low-1]:
            low -= 1
        while high+1 < len(s) and count[high+1]:
            high += 1
        edges.append((length, starts[low], starts[high], np.count_nonzero(count)))
        rows.extend(zip([length]*len(s), starts, count))
        if length == 10:
            result.update(basin_lo_10=starts[low], basin_hi_10=starts[high])
    table("basin", "length lo hi converged", edges)
    table("basin_scan", "length s0 iterations_or_zero", rows)
    l, lo, hi, _ = np.array(edges).T
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    ax.fill_between(l, lo, hi, alpha=.12)
    ax.plot(l, lo, "o-", label="Нижняя граница")
    ax.plot(l, hi, "o-", label="Верхняя граница")
    ax.axhline(target, c="#344556", ls=":", label="Корень при η∞ = 10")
    ax.set(title="Сходимость к верхней ветви при β = 1", xlabel="η∞", ylabel="Начальное s₀",
           xticks=l)
    ax.legend()
    bx.semilogy(fold_error[:-1], "o-", label="Секущие при s = 0")
    bx.set(title="Поиск точки отрыва", xlabel="Итерация k", ylabel="Ошибка β (лог.)")
    bx.legend()
    save(fig, "fig05_fs_basin")


def falkner_skan(result, s_bl):
    s0 = root(np.sqrt(2)*s_bl, 0.)
    upper = []
    s = s0
    for b in np.arange(51)/50:
        seq, ok = newton(s, b)
        if not ok:
            raise ArithmeticError(b)
        s = seq[-1]
        upper.append((b, s, len(seq)-1))
    result["s_fs_var"] = upper[10][1]
    table("continuation_positive", "beta s iterations", upper)
    s = s0
    negative = []
    for b in np.r_[-np.arange(20)/100, -.195, -.198, -.1985, -.1988, -.1989]:
        seq, ok = newton(s, b)
        s = seq[-1]
        negative.append((b, s if ok else np.nan, len(seq)-1, int(ok)))
    table("continuation_negative", "beta s iterations converged", negative)
    fold = secant(lambda b: integrate(0., b)[0], -.18, -.19)
    bs = result["beta_sep"] = fold[-1]
    e = abs(fold-bs)
    p, q = rates(e)
    table("separation", "k beta error p q", zip(range(len(fold)), fold, e, p, q))
    near = []
    b = bs
    for s in np.arange(5, -15, -1)/100:
        b = secant(lambda beta: integrate(s, beta)[0], b, b+.002)[-1]
        near.append((b, s))
        if s == -.1:
            result["beta_lower"] = b
    table("fold", "beta s", near)
    # Среднее при ±s исключает нечётные члены ряда β(s).
    branches = {s: b for b, s in near}
    small = .01
    result["C_fold"] = small / np.sqrt((branches[small]+branches[-small])/2-bs)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.6))
    main = negative[-2:0:-1] + upper
    ax.plot(*np.array([row[:2] for row in main]).T, ".-", label="Продолжение по β")
    ax.plot(*np.array(near).T, ".-", label="Задано s")
    ax.scatter(bs, 0, color="black", s=18, label="Отрыв")
    ax.set(xlabel="β", ylabel="s = f″(0)", title="Две ветви решения")
    ax.legend(loc="upper left")
    inset = ax.inset_axes([.51, .12, .46, .38])
    inset.plot(*np.array([row[:2] for row in main]).T)
    inset.plot(*np.array(near).T, ".-")
    inset.set(xlim=(-.2, -.17), ylim=(-.12, .14), xticks=[-.199, -.185, -.171])
    inset.tick_params(labelsize=7)
    profiles = [(1., upper[-1][1], "β = 1"), (BETA, result["s_fs_var"], "β = 0,2"),
                (0., s0, "β = 0"), (bs, 0., "Отрыв"), (result["beta_lower"], -.1, "s = −0,1")]
    eta = .01*np.arange(1001)
    for b, s, name in profiles:
        u = integrate(s, b, profile=True)[1]
        bx.plot(eta, u, label=name)
    bx.fill_between(eta, u, 0, where=u<0, color="#B0462F", alpha=.4)
    bx.axhline(0, c="black", lw=.65)
    bx.set(xlabel="η", ylabel="f′", title="Скорость в слое")
    bx.legend()
    save(fig, "fig04_falkner_skan")
    j = np.flatnonzero(u > 0)[0]
    table("recirculation", "eta_zero min_u", [(eta[j-1]-.01*u[j-1]/(u[j]-u[j-1]), min(u))])
    basin(result, upper[-1][1], e)
