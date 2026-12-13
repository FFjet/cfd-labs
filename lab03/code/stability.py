"""Анализ гармоник и метод прямых для переноса."""

import numpy as np
from scipy.sparse import eye, csc_matrix
from scipy.sparse.linalg import splu

from output import COLORS, plt, save, table
from steps import euler, heun, rk4, bisect, amplification
from transport import A, C, N, SCHEMES, NAMES, centers, gaussian, gamma, step, symbol


def waves():
    phi = 2*np.pi*np.arange(1, N//2+1)/N
    modes = np.exp(1j*phi[:, None]*np.arange(N))
    return phi, modes


def harmonics(ten):
    phi, modes = waves()
    dense = np.linspace(.00001, np.pi, 601)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = []
    for i, (method, label) in enumerate(zip(SCHEMES, NAMES)):
        measured = (step(modes, C, method)/modes)[:, 1]
        theory = symbol(dense, C, method)
        error = abs(measured-symbol(phi, C, method))
        rows.extend(zip([method]*len(phi), phi, abs(measured), -np.angle(measured)/(C*phi), error))
        ax.plot(dense, abs(theory), c=COLORS[i], label=label)
        bx.plot(dense, -np.angle(theory)/(C*dense), c=COLORS[i], label=label)
        ax.plot(phi, abs(measured), "o", ms=3, mfc="white", c=COLORS[i], markevery=3)
        bx.plot(phi, -np.angle(measured)/(C*phi), "o", ms=3, mfc="white", c=COLORS[i], markevery=3)
    bx.plot(dense, 1-(1-C*C)*dense**2/6, "k--", lw=1.1, label="Квадратичная оценка ЛВ")
    for a, title, ylabel in zip((ax, bx), ("Амплитуда", "Фазовая скорость"), ("|G|", "ψ")):
        a.plot([], [], "ko", mfc="white", label="Один шаг")
        a.set(title=title, xlabel="φ, рад", ylabel=ylabel, xlim=(0, np.pi))
        a.legend(fontsize=8)
    save(fig, "fig03_amplification")
    table("harmonics", "scheme phi modulus psi error", rows)
    g = gaussian(centers(N))
    z = symbol(2*np.pi*np.fft.fftfreq(N), C, "lw")
    fft_sol = np.fft.ifft(z**round(10*N/C)*np.fft.fft(g))
    table("fourier", "max_error max_imag", [(max(abs(fft_sol-ten)), max(abs(fft_sol.imag)))])


def stability_map():
    c, g = np.linspace(0, 1.2, 241), np.linspace(0, .7, 141)
    cc, gg = np.meshgrid(c, g)
    # |G|² — квадратный трёхчлен по s = sin²(φ/2). Проверяем концы и вершину.
    b = 4*cc**2 - 8*gg
    a = 16*gg**2 - 4*cc**2
    v = np.clip(np.divide(-b, 2*a, out=np.zeros_like(a), where=a<0), 0, 1)
    peak = np.sqrt(np.maximum.reduce([np.ones_like(a), (1-4*gg)**2, 1+b*v+a*v*v]))
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.grid(False)
    mesh = ax.pcolormesh(c, g, peak, shading="auto", cmap="YlGnBu")
    fig.colorbar(mesh, ax=ax, label="Максимум |G|")
    band = c[c<=1]
    ax.fill_between(band, band/2, .5, hatch="///", facecolor="none", edgecolor="#748554",
                    lw=.5, label="Монотонность")
    ax.plot(c, c*c/2, color="#C03D23", label="γ = C² / 2")
    ax.axhline(.5, color="#66327B", label="γ = 1/2")
    ax.plot(band, band/2, color="#425431", ls="--", label="γ = C / 2")
    for i, (method, name) in enumerate(zip(("center", *SCHEMES), ("Центральная", *NAMES))):
        ax.scatter(C, gamma(method, C), s=65, marker="o^sD"[i], color=COLORS[i],
                   edgecolor="white", label=name, zorder=5, clip_on=False)
    ax.set(title="Устойчивость и монотонность", xlabel="|C|", ylabel="γ", xlim=(0, 1.2), ylim=(0, .7))
    ax.legend(loc="upper left", ncol=2, fontsize=7.7)
    save(fig, "fig04_stability_map")


def z_curve(phi, c, flow):
    if flow == "upwind":
        return -abs(c)*(1-np.exp(-1j*np.sign(c)*phi))
    return -1j*c*np.sin(phi)


def limit(method, flow):
    phi = np.linspace(0, 2*np.pi, 4097)

    def test(c):
        return np.max(abs(amplification(method, z_curve(phi, c, flow))))-1

    return bisect(test, .25, 4.)


def cn_solver(c, dtype=float):
    # Циклическая разность D u = u_{i+1} − u_{i-1}. LU общая для всех шагов.
    eye_n = eye(N, format="csc", dtype=dtype)
    j = np.arange(N)
    shift = csc_matrix((np.ones(N), (j, (j+1)%N)), shape=(N, N))
    d = (c/4)*(shift-shift.T)
    factor = splu(eye_n+d)

    def advance(u):
        return factor.solve((eye_n-d) @ u)
    return advance


def mol(result):
    x = centers(N)
    g = gaussian(x)
    phi, modes = waves()
    grid = np.linspace(0, 2*np.pi, 1025)
    re, im = np.linspace(-4, 1, 601), np.linspace(-3.5, 3.5, 841)
    z = re+1j*im[:, None]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 8.5))
    limits = []
    for ax, method, name in zip(axes[0], (euler, heun, rk4), ("Явный Эйлер", "Хойн", "РК4")):
        mod = abs(amplification(method, z))
        ax.grid(False)
        ax.contourf(re, im, mod, levels=[0, 1], colors=["#D2E9F8"])
        ax.contour(re, im, mod, levels=[1], colors=["#374859"], linewidths=1)
        for i, c in enumerate((.75, 1.25, 1.8)):
            ring = z_curve(grid, c, "upwind")
            ax.plot(ring.real, ring.imag, c=COLORS[i], label=f"ПП, C = {c:g}", lw=1.2)
        for i, c in enumerate((3., 2., 1.)):
            ax.plot([0, 0], [-c, c], color=COLORS[3+i], lw=2., label=f"Ц, C = {c:g}")
        ax.set(title=name, xlabel="Re z", ylabel="Im z", aspect="equal")
        ax.legend(loc="lower center", fontsize=6.5, ncol=2)
        limits.append((method.__name__, limit(method, "upwind"),
                       limit(method, "center") if method == rk4 else 0.))
    table("limits", "method upwind center", limits)
    result["Cmax_up_rk4"], result["Cmax_c_rk4"] = limits[-1][1:]
    rows = []
    for ax, flow, label, critical in zip(axes[1], ("upwind", "center"),
                                          ("Против потока", "Центральный поток"), limits[-1][1:]):
        def rhs(u):
            v = np.roll(u, -1)
            flux = A*u if flow == "upwind" else A*(u+v)/2
            return -N*(flux-np.roll(flux, 1))

        for scale in (.98, 1.02):
            c = critical*scale
            u = g
            peak = [max(abs(g))]
            for _ in range(4000):
                u = rk4(rhs, u, c/(N*abs(A)))
                peak.append(max(abs(u)))
            ax.semilogy(peak, label=f"C = {scale:g} Cₘₐₓ")
            rows.append((flow, scale, c, peak[-1], max(peak)))
        ax.set(title=label + " и РК4", xlabel="Шаг n", ylabel="max |u| (лог.)")
        ax.legend()
    table("rk4_check", "flow factor C final_peak max_peak", rows)
    ax = axes[1, 2]
    ax.plot(x, g, "k--", label="Точно")
    tests = []
    for c, key in zip((.5, 5.), ("err_cn_05", "err_cn_5")):
        advance = cn_solver(c)
        u = g
        for _ in range(round(N/c)):
            u = advance(u)
        result[key] = max(abs(u-g))
        ax.plot(x, u, label=f"C = {c:g}")
        measured = (cn_solver(c, complex)(modes.T)/modes.T)[1]
        tests.append((c, max(abs(abs(measured)-1)), result[key]))
    table("cn_transport", "C modulus_error error", tests)
    ax.set(title="Кранк–Николсон через T", xlabel="x", ylabel="u(x, T)")
    ax.legend()
    save(fig, "fig05_mol")
