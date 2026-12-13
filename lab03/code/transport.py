"""Периодический перенос. Поток хранится с множителем τ/h."""

import numpy as np

from output import COLORS, plt, save, table, orders
from steps import bisect

A, C, N, SIGMA = 1., .56, 140, .03
T = 1/abs(A)
SCHEMES = ("upwind", "lf", "lw")
NAMES = ("Против потока", "Лакс–Фридрихс", "Лакс–Вендрофф")


def centers(n):
    return (np.arange(n)+.5)/n


def gaussian(x, width=SIGMA):
    return np.exp(-.5*((x-.5)/width)**2)


def gamma(method, c):
    return {"center": 0., "upwind": abs(c)/2, "lf": .5, "lw": c*c/2}[method]


def step(u, c, method):
    v = np.roll(u, -1, axis=-1)
    flux = .5*c*(u+v) - gamma(method, c)*(v-u)
    return u - (flux - np.roll(flux, 1, axis=-1))


def evolve(u, c, method, periods=1):
    count = len(u)*periods/abs(c)
    assert abs(count-round(count)) < 1e-8
    for _ in range(round(count)):
        u = step(u, c, method)
    return u


def symbol(phi, c, method):
    return 1 - 1j*c*np.sin(phi) - 4*gamma(method, c)*np.sin(phi/2)**2


def profiles(ax, x, exact, curves, title):
    ax.plot(x, exact, "k--", lw=1.25, label="Точно", zorder=5)
    for i, (name, u) in enumerate(zip(NAMES, curves)):
        ax.plot(x, u, color=COLORS[i], lw=1.4, label=name)
    ax.set(title=title, xlabel="x", ylabel="u")
    ax.legend(fontsize=7.6)


def smooth(result):
    x = centers(N)
    g = gaussian(x)
    checks = []
    left, right = np.roll(g, 1), np.roll(g, -1)
    for method in ("center", *SCHEMES):
        direct = g - C/2*(right-left) + gamma(method, C)*(left-2*g+right)
        checks.append((method, max(abs(step(g, C, method)-direct))))
    table("flux_check", "scheme diff", checks)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    one, ten = [], []
    rows = []
    for m in SCHEMES:
        u = evolve(g, C, m)
        v = evolve(u, C, m, 9)
        one.append(u)
        ten.append(v)
        rows.append((m, max(abs(u-g)), max(abs(v-g)), max(abs(evolve(g, 1., m, 10)-g))))
    profiles(axes[0], x, g, one, "Гауссиан через T")
    profiles(axes[1], x, g, ten, "Гауссиан через 10T")
    table("profiles", "method err_T err_10T err_10T_C1", rows)

    ns = N*2**np.arange(5)
    h = 1/ns
    columns = [ns, h]
    for m, label in zip(SCHEMES, NAMES):
        errors = []
        for n in ns:
            initial = np.sin(2*np.pi*centers(n))
            errors.append(max(abs(evolve(initial, C, m)-initial)))
        p = orders(h, errors)
        columns.extend((errors, p))
        result["p_"+m] = p[-1]
        axes[2].loglog(h, errors, "o-", label=label)
    axes[2].set(title="Синусоида через T", xlabel="h (лог.)", ylabel="Ошибка в максимуме (лог.)")
    axes[2].set_xticks(h, [f"1/{n}" for n in ns])
    axes[2].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[2].legend()
    save(fig, "fig01_profiles")
    table("order", "N h upwind p_up lf p_lf lw p_lw", zip(*columns))
    return one, ten[2]


def courant():
    x = centers(N)
    g = gaussian(x)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    rows = []
    for ax, c in zip(axes[0], (.5, .8, 1.)):
        curves = [evolve(g, c, m) for m in SCHEMES]
        profiles(ax, x, g, curves, f"Один период, C = {c:g}")
        rows.extend((m, c, round(N/c), 1., max(abs(u)), max(abs(u-g)))
                    for m, u in zip(SCHEMES, curves))
    ax, bx, cx = axes[1]
    for c in (.1, .5, .9):
        u = g
        peaks = [max(abs(u))]
        for k in range(1, round(10*N/c)+1):
            u = step(u, c, "center")
            peaks.append(max(abs(u)))
            if peaks[-1] > 10:
                break
        times = np.arange(k+1)*c/N
        ax.semilogy(times, peaks, label=f"C = {c:g}")
        rows.append(("center", c, k, times[-1], peaks[-1], max(abs(u-gaussian((x-times[-1])%1)))))
    ax.axhline(10, lw=.9, ls=":", color="k")
    ax.set(title="Центральная схема", xlabel="t / T", ylabel="max |u| (лог.)")
    c = 1.25
    for m, label in zip(SCHEMES, NAMES):
        peaks = [max(abs(g))]
        u = g
        for k in range(1, round(N/c)+1):
            u = step(u, c, m)
            peaks.append(max(abs(u)))
        bx.semilogy(np.arange(k+1)*c/N, peaks, label=label)
        rows.append((m, c, k, 1., peaks[-1], max(abs(u-g))))
        cx.semilogy(x, abs(evolve(g, 1., m, 10)-g) + 1e-30, label=label)
    bx.set(title="Превышение предела, C = 1,25", xlabel="t / T", ylabel="max |u| (лог.)")
    cx.set(title="Сдвиг на ячейку, C = 1, t = 10T", xlabel="x", ylabel="|Ошибка| + 10⁻³⁰ (лог.)")
    for a in axes[1]:
        a.legend(fontsize=7.8)
    save(fig, "fig02_courant")
    table("courant", "method C n time peak error", rows)


def variance(u):
    x = centers(len(u))
    mean = x@u/u.sum()
    return ((x-mean)**2 @ u)/u.sum()


def viscosity(result, one):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    x, h = centers(N), 1/N
    g = gaussian(x)
    rows = []
    for i, (m, label) in enumerate(zip(SCHEMES, NAMES)):
        test = (.2, .4, .5, C, .8, 1.) if m == "upwind" else (C,)
        measured = []
        for c in test:
            nu = h*abs(A)*(gamma(m, c)-.5*c*c)/abs(c)
            u = one[i] if c == C else evolve(g, c, m)
            num = (variance(u)-variance(g))/(2*T)
            measured.append(num)
            width = np.sqrt(SIGMA**2+2*nu*T)
            ad = SIGMA/width * gaussian(x, width)
            err = max(abs(u-ad))
            rows.append((m, c, nu, num, err))
            if c == C and i < 2:
                if i == 0:
                    result["err_ad_upwind"] = err
                result["nu_"+m] = num
                ax = axes[i]
                ax.plot(x, g, "k--", lw=1., label="Точный перенос")
                ax.plot(x, ad, c=COLORS[3], label="Адвекция–диффузия")
                ax.plot(x[::2], u[::2], "o", ms=3, mfc="white", color=COLORS[i], label="Схема")
                ax.set(title=label, xlabel="x", ylabel="u(x, T)", xlim=(.13, .87))
                ax.legend(fontsize=7.6)
        c_grid = np.linspace(.18, 1., 300)
        theory = (gamma(m, c_grid)-.5*c_grid**2)/c_grid
        axes[2].plot(c_grid, theory, color=COLORS[i], label=label)
        axes[2].plot(test, np.array(measured)/(h*abs(A)), "o", color=COLORS[i], mfc="white")
    axes[2].plot([], [], "ko", mfc="white", label="Измерение")
    axes[2].set(title="Схемная вязкость", xlabel="C", ylabel="νс / (|a| h)")
    axes[2].legend()
    save(fig, "fig06_modified_equation")
    table("viscosity", "method C theory measured ad_error", rows)

    # Ищем первую границу от φ = 0, даже если на коротких волнах ψ снова растёт.
    def lag(phi):
        return 1 + np.angle(symbol(phi, C, "lw"))/(C*phi)

    critical = bisect(lambda phi: lag(phi)-.01, .001, 1.)
    cells = int(np.ceil(2*np.pi/critical))
    result["ppw_lw"] = cells
    table("phase_threshold", "phi cells lag_previous lag_integer",
          [(critical, 2*np.pi/critical, lag(2*np.pi/(cells-1)), lag(2*np.pi/cells))])


def jump(result):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True, sharey=True)
    rows = []
    for k, ax in enumerate(axes.flat):
        n = N*2**k
        x = centers(n)
        u0 = ((x>.25) & (x<.75)).astype(float)
        u = evolve(u0, C, "lw")
        ax.step(x, u0, where="mid", color="k", ls="--", lw=1, label="Точно")
        ax.plot(x, u, ".-", ms=3, lw=1.2, label="Лакс–Вендрофф")
        ax.set(xlim=(.51, .88), xlabel="x", ylabel="u(x, T)", title=f"N = {n}")
        ax.legend(loc="lower left", fontsize=7.5)
        # За правым фронтом считаем ширину области, где отклонение больше 1 %.
        mask = (x > .4) & (x < .75) & (abs(u-u0) > .01)
        rows.append((n, max(u)-1, min(u), .75-min(x[mask]), x[np.argmax(u)]))
    save(fig, "fig07_lw_oscillations")
    table("jumps", "N overshoot min width peak_x", rows)
    result["lw_overshoot"] = rows[0][1]


def composite(result):
    x = centers(N)
    initial = (np.exp(-.5*((x-.15)/.02)**2) + ((x>=.3) & (x<=.4)).astype(float)
               + np.maximum(1-20*abs(x-.55), 0.) +
               np.sqrt(np.maximum(1-400*(x-.75)**2, 0.)))
    count = round(N/C)
    times = np.arange(10*count+1)/count
    fig = plt.figure(figsize=(12, 7))
    layout = fig.add_gridspec(2, 6, height_ratios=(1.15, 1))
    left, right = fig.add_subplot(layout[0, :3]), fig.add_subplot(layout[0, 3:])
    axes = [fig.add_subplot(layout[1, 2*j:2*j+2]) for j in range(3)]
    first, final, rows, series = [], [], [], []
    for m, label in zip(SCHEMES, NAMES):
        u = initial
        data = []
        for k in range(10*count+1):
            if k:
                u = step(u, C, m)
            if k == count:
                first.append(u)
            diff = u - np.roll(u, 1)
            # Плоскую вершину считаем один раз. Шум округления отбрасываем.
            signs = diff[abs(diff) > 1e-10]
            peaks = np.count_nonzero((signs>0) & (np.roll(signs, -1)<0))
            data.append((abs(diff).sum(), u.max(), u.min(), u.mean(), peaks))
        final.append(u)
        tv, hi, lo, mass, peaks = np.array(data).T
        ratio = tv/tv[0]
        rows.append((m, mass[0], max(abs(mass-mass[0])), tv[0], ratio[count], ratio[-1],
                     max(ratio), max(hi), min(lo), max(np.diff(ratio)), int(max(peaks))))
        series.extend(zip([m]*len(times), times, ratio, hi, lo, mass, peaks.astype(int)))
        for ax, y in zip(axes, (ratio, hi, lo)):
            ax.plot(times, y, label=label, lw=1.25)
        if m == "lw":
            result.update(tvmax_lw=max(ratio), max_lw=max(hi), min_lw=min(lo))
        else:
            result["tv10_"+m] = ratio[-1]
    profiles(left, x, initial, first, "Составной профиль через T")
    profiles(right, x, initial, final, "Составной профиль через 10T")
    for ax, name in zip(axes, ("TV / TV₀", "max u", "min u")):
        ax.set(xlabel="t / T", ylabel=name)
        ax.legend(fontsize=7.5)
    save(fig, "fig08_composite")
    table("composite", "method mass drift tv0 tv1 tv10 tvmax max min max_tv_increment peaks_max", rows)
    table("history", "method periods tv_ratio max min mass peaks", series)
