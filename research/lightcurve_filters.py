"""NumPy light-curve prefilters for the public evaluation harness."""


def prepare_signal(times, values, error, bands, method):
    """Replace isolated outliers only, leaving sustained events unchanged."""
    import numpy as np

    if type(method) is not int or method not in (0, 1, 2):
        raise ValueError("invalid prefilter")
    if method == 0:
        return values
    t = np.asarray(times, dtype=float)
    y = np.asarray(values, dtype=float).copy()
    err = np.broadcast_to(np.asarray(error if error is not None else 0.0, float), y.shape)
    groups = np.zeros(len(y), dtype=int) if bands is None else np.asarray(bands)
    for group in np.unique(groups):
        indexes = np.flatnonzero((groups == group) & np.isfinite(t) & np.isfinite(y))
        if len(indexes) < 9:
            continue
        ix = indexes[np.argsort(t[indexes], kind="stable")]
        z = y[ix]
        center = np.median(z)
        scatter = max(1.4826 * np.median(np.abs(z - center)), 1.0e-12)
        median = np.median(
            np.lib.stride_tricks.sliding_window_view(np.pad(z, 4, mode="edge"), 9), axis=1
        )
        noise = np.where(np.isfinite(err[ix]), np.abs(err[ix]), scatter)
        residual = np.abs(z - median)
        large = residual > np.maximum(5 * noise, 3.5 * scatter)
        # Require immediate neighbors to be ordinary and mutually consistent.
        single = large & ~np.roll(large, 1) & ~np.roll(large, -1)
        single &= np.abs(np.roll(z, 1) - np.roll(z, -1)) < 3 * scatter
        single[[0, -1]] = False
        if method == 1:
            j = np.flatnonzero(single)
            if len(j):
                a = t[ix[j - 1]]
                dt = t[ix[j + 1]] - a
                f = np.divide(t[ix[j]] - a, dt, out=np.full(len(j), 0.5), where=dt > 0)
                y[ix[j]] = (1 - f) * z[j - 1] + f * z[j + 1]
        else:
            single &= residual > np.maximum(8 * noise, 6 * scatter)
            y[ix[single]] = median[single]
    return y
