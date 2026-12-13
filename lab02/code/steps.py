"""Одношаговые методы для автономных систем."""

import numpy as np


def euler(f, y, dt):
    return y + dt * f(y)


def heun(f, y, dt):
    k1 = f(y)
    return y + dt / 2 * (k1 + f(y + dt * k1))


def rk4(f, y, dt):
    k1 = f(y)
    k2 = f(y + dt / 2 * k1)
    k3 = f(y + dt / 2 * k2)
    k4 = f(y + dt * k3)
    return y + dt / 6 * (k1 + 2 * (k2 + k3) + k4)


def backward(f, y, dt, solve):
    # solve(b, d, x0) решает x - d f(x) = b из начальной точки x0.
    return solve(y, dt, y)


def trap(f, y, dt, solve):
    return solve(y + dt / 2 * f(y), dt / 2, y)


def sdirk2(f, y, dt, solve):
    gamma = 1 - 1/np.sqrt(2)
    first = solve(y, gamma*dt, y)
    return solve(y + (1-gamma)*dt*f(first), gamma*dt, y)


def thomas(lower, diag, upper, rhs):
    """Прогонка. Длины диагоналей равны n-1, n, n-1."""
    b, x = diag.copy(), rhs.copy()
    for i in range(1, len(x)):
        m = lower[i-1] / b[i-1]
        b[i] -= m*upper[i-1]
        x[i] -= m*x[i-1]
    x[-1] /= b[-1]
    for i in range(len(x)-2, -1, -1):
        x[i] = (x[i] - upper[i]*x[i+1]) / b[i]
    return x


def linear_step(method, y, dt, lam):
    def f(x):
        return lam * x

    if method in (euler, heun, rk4):
        return method(f, y, dt)
    return method(f, y, dt, lambda b, d, x0: b / (1 - d * lam))


def amplification(method, z):
    with np.errstate(divide="ignore", invalid="ignore"):
        return linear_step(method, 1., 1., np.asarray(z))


def bisect(fun, lo, hi):
    """Ищем переход от отрицательных к положительным значениям."""
    if fun(lo) > 0 or fun(hi) < 0:
        raise ValueError("Нет смены знака")
    for _ in range(55):
        mid = (lo + hi) / 2
        if fun(mid) <= 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2
