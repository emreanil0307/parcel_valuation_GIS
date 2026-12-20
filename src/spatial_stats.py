"""Global Moran's I and Local Moran's I (LISA) with permutation inference - numpy/scipy only."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def knn_neighbors(xy, k=8):
    tree = cKDTree(xy)
    _, idx = tree.query(xy, k=k + 1)
    return idx[:, 1:]                       # drop self


def morans_i(values, xy, k=8, permutations=999, seed=42):
    """Global Moran's I with row-standardised k-nearest-neighbour weights."""
    v = np.asarray(values, float)
    z = v - v.mean()
    nb = knn_neighbors(xy, k)
    lag = z[nb].mean(axis=1)
    I = float((z * lag).sum() / (z ** 2).sum())
    rng = np.random.default_rng(seed)
    sims = np.empty(permutations)
    for i in range(permutations):
        zp = rng.permutation(z)
        sims[i] = (zp * zp[nb].mean(axis=1)).sum() / (zp ** 2).sum()
    n = len(v)
    p = float((np.sum(np.abs(sims - sims.mean()) >= abs(I - sims.mean())) + 1) / (permutations + 1))
    return {"I": I, "E[I]": -1 / (n - 1), "z": float((I - sims.mean()) / sims.std()),
            "p_sim": p, "n": n, "k": k, "permutations": permutations}


def local_moran(values, xy, k=8, permutations=999, seed=42, alpha=0.05):
    """Local Moran's I (LISA) with conditional permutation; returns a DataFrame."""
    v = np.asarray(values, float)
    n = len(v)
    z = v - v.mean()
    m2 = (z ** 2).sum() / n
    nb = knn_neighbors(xy, k)
    lag = z[nb].mean(axis=1)
    Ii = z / m2 * lag
    rng = np.random.default_rng(seed)
    ar = np.arange(n)[None, :, None]
    cnt = np.zeros(n)
    chunk = 200
    for s in range(0, permutations, chunk):
        m = min(chunk, permutations - s)
        r = rng.integers(0, n - 1, size=(m, n, k))
        r = r + (r >= ar)                                  # exclude the focal observation
        sim = z[None, :] / m2 * z[r].mean(axis=2)
        cnt += (np.abs(sim - sim.mean(axis=0)) >= np.abs(Ii - sim.mean(axis=0))[None, :]).sum(axis=0)
    p = (cnt + 1) / (permutations + 1)
    quad = np.where(z >= 0, np.where(lag >= 0, "HH", "HL"), np.where(lag >= 0, "LH", "LL"))
    cluster = np.where(p < alpha, quad, "Not significant")
    return pd.DataFrame({"z": z, "lag_z": lag, "Ii": Ii, "p_sim": p, "quadrant": quad, "cluster": cluster})
