import numpy as np


def jaccard_ids(a, b):


    a = np.unique(np.asarray(a))
    b = np.unique(np.asarray(b))
    if a.size == 0 and b.size == 0:
        return 1.0
    if a.size == 0 or b.size == 0:
        return 0.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    union = a.size + b.size - inter
    return float(inter) / float(union)


def rowwise_jaccard(A, B):


    A = np.asarray(A).astype(np.float32, copy=False)
    B = np.asarray(B).astype(np.float32, copy=False)
    inter = (A * B).sum(axis=1)
    union = A.sum(axis=1) + B.sum(axis=1) - inter
    out = np.zeros(inter.shape, dtype=np.float64)
    both_empty = (A.sum(axis=1) == 0) & (B.sum(axis=1) == 0)
    nz = union > 0
    out[nz] = inter[nz] / union[nz]
    out[both_empty] = 1.0
    return out


def activity_frequency(A):

    A = np.asarray(A).astype(np.float32, copy=False)
    if A.shape[0] == 0:
        return np.zeros(A.shape[1], dtype=np.float64)
    return A.mean(axis=0).astype(np.float64)


def frequency_cap_mask(freq, max_freq):


    freq = np.asarray(freq, dtype=np.float64)
    return freq <= float(max_freq)


def delta_f(A0, A1):


    A0 = np.asarray(A0).astype(np.int8, copy=False)
    A1 = np.asarray(A1).astype(np.int8, copy=False)
    if A0.shape[-1] == 0:
        return np.zeros(A0.shape[:-1], dtype=np.float64)
    return np.abs(A1 - A0).mean(axis=-1).astype(np.float64)


def j_same(J0, J1):

    return 0.5 * (np.asarray(J0, dtype=np.float64) + np.asarray(J1, dtype=np.float64))


def j_flip(J0, J1):

    return 0.5 * (np.asarray(J0, dtype=np.float64) + np.asarray(J1, dtype=np.float64))


def m_sem(J_same, J_flip):
    return np.asarray(J_same, dtype=np.float64) - np.asarray(J_flip, dtype=np.float64)


def bootstrap_ci(values, n_boot=10_000, alpha=0.05, seed=42, statistic=np.mean):


    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = values.shape[0]
    if n == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = statistic(values[idx], axis=1)
    lo = float(np.percentile(boot, 100 * alpha / 2))
    hi = float(np.percentile(boot, 100 * (1 - alpha / 2)))
    return lo, hi


def bootstrap_mean_ci(values, n_boot=10_000, alpha=0.05, seed=42):
    return bootstrap_ci(values, n_boot=n_boot, alpha=alpha, seed=seed, statistic=np.mean)


def bootstrap_ci_nan(values, n_boot=10_000, alpha=0.05, seed=42):


    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    if not ok.any():
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = v.size
    idx = rng.integers(0, n, size=(n_boot, n))
    draws = np.where(ok[idx], v[idx], np.nan)
    with np.errstate(invalid="ignore"):
        boot = np.nanmean(draws, axis=1)
    boot = boot[np.isfinite(boot)]
    if boot.size == 0:
        return float("nan"), float("nan")
    return (float(np.percentile(boot, 100 * alpha / 2)),
            float(np.percentile(boot, 100 * (1 - alpha / 2))))


def bootstrap_mean_ci_nan(values, n_boot=10_000, alpha=0.05, seed=42):
    return bootstrap_ci_nan(values, n_boot=n_boot, alpha=alpha, seed=seed)


def sign_flip_test_nan(diffs, n_perm=10_000, seed=42):

    d = np.asarray(diffs, dtype=np.float64)
    d = d[np.isfinite(d)]
    return sign_flip_test(d, n_perm=n_perm, seed=seed)


def sign_flip_test(diffs, n_perm=10_000, seed=42):

    d = np.asarray(diffs, dtype=np.float64)
    n = d.size
    if n == 0:
        return float("nan"), float("nan")
    obs = d.mean()
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, size=(n_perm, n)) * 2 - 1
    null = (signs * d).mean(axis=1)
    p = float((null >= obs).mean())
    return obs, p


def macro(values_per_phenomenon):

    vals = [v for v in values_per_phenomenon if v is not None and not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")
