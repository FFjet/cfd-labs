"""Оценки скорости сходимости до выхода на уровень округления."""

import numpy as np


def rates(err):
    e = np.asarray(err)
    q = np.full(len(e), np.nan)
    p = q.copy()
    good = e > 1000*np.finfo(float).eps
    for k in range(len(e)-1):
        if good[k] and good[k+1]:
            q[k] = e[k+1]/e[k]
            if k and good[k-1] and q[k-1] != 1:
                p[k] = np.log(q[k]) / np.log(q[k-1])
    return p, q


def last(series):
    return series[np.isfinite(series)][-1]
