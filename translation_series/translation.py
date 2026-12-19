from itertools import combinations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, roots_hermitenorm
from scipy.stats import gamma, lognorm, norm, t


def make_margin(spec):
    family = spec["family"]
    if family == "student_t":
        df = float(spec["df"])
        if not np.isfinite(df) or df <= 2:
            raise ValueError("Student t requires df > 2 for finite variance")
        return t(df=df, scale=np.sqrt((df - 2) / df))
    if family == "gamma":
        shape, scale = float(spec["shape"]), float(spec["scale"])
        if not np.isfinite([shape, scale]).all() or min(shape, scale) <= 0:
            raise ValueError("Gamma shape and scale must be positive")
        return gamma(a=shape, scale=scale)
    if family == "lognormal":
        sigma, median = float(spec["sigma"]), float(spec["median"])
        if not np.isfinite([sigma, median]).all() or min(sigma, median) <= 0:
            raise ValueError("Lognormal sigma and median must be positive")
        return lognorm(s=sigma, scale=median)
    if family == "normal":
        mean, sd = float(spec["mean"]), float(spec["sd"])
        if not np.isfinite([mean, sd]).all() or sd <= 0:
            raise ValueError("Normal mean must be finite and SD positive")
        return norm(loc=mean, scale=sd)
    raise ValueError(f"unsupported family: {family}")


def translate(margin, latent):
    latent = np.asarray(latent)
    # Use survival probabilities above zero to keep the upper tail numerically open.
    smallest = np.finfo(float).tiny
    return np.where(
        latent <= 0,
        margin.ppf(np.maximum(ndtr(latent), smallest)),
        margin.isf(np.maximum(ndtr(-latent), smallest)),
    )


def validate_correlation(matrix, d):
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (d, d) or not np.isfinite(matrix).all():
        raise ValueError(f"expected a finite {d} by {d} correlation matrix")
    if not np.allclose(matrix, matrix.T, atol=1e-10, rtol=0):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(matrix), 1, atol=1e-10, rtol=0):
        raise ValueError("correlation matrix must have a unit diagonal")
    if np.max(np.abs(matrix)) > 1 + 1e-10 or np.linalg.eigvalsh(matrix)[0] < -1e-10:
        raise ValueError("requested correlation matrix must be positive semidefinite")
    return matrix


def _factor(matrix, label):
    values, vectors = np.linalg.eigh(matrix)
    if values[0] < -1e-9:
        raise ValueError(f"{label} is indefinite (smallest eigenvalue {values[0]:.4g})")
    return vectors * np.sqrt(np.maximum(values, 0))


def calibrate(margins, target, order=32):
    if len(margins) < 1 or order < 12:
        raise ValueError("supply at least one margin and quadrature order >= 12")
    target = validate_correlation(target, len(margins))
    x, w = roots_hermitenorm(order)
    w /= np.sqrt(2 * np.pi)
    location_scale = [margin.stats(moments="mv") for margin in margins]
    if any(not np.isfinite([mean, var]).all() or var <= 0 for mean, var in location_scale):
        raise ValueError("finite marginal means and positive finite variances are required")

    def standardized(j, latent):
        mean, var = location_scale[j]
        return (translate(margins[j], latent) - mean) / np.sqrt(var)

    result = np.eye(len(margins))
    bounds = {}
    # If the rule misses a sizable part of a heavy tail, pairwise bounds and
    # the implied latent correlation can both look plausible but be wrong.
    for j in range(len(margins)):
        if len(margins) > 1 and not np.isclose(w @ standardized(j, x) ** 2, 1, rtol=1e-6, atol=0):
            raise ValueError(f"quadrature misses variance for channel {j}; increase order")
    for i, j in combinations(range(len(margins)), 2):
        first = standardized(i, x)

        def observed(rho):
            if abs(rho) == 1:
                return float(w @ (first * standardized(j, rho * x)))
            second = rho * x[:, None] + np.sqrt(1 - rho**2) * x[None, :]
            return float((w * first) @ standardized(j, second) @ w)

        lower, upper = observed(-1), observed(1)
        if not np.isfinite([lower, upper]).all():
            raise ValueError(f"Quadrature overflow for pair {(i, j)}")
        bounds[f"{i},{j}"] = [lower, upper]
        proposed = target[i, j]
        if not lower - 1e-8 <= proposed <= upper + 1e-8:
            raise ValueError(
                f"Pair {(i, j)} target {proposed:g} outside [{lower:.5f}, {upper:.5f}]"
            )
        if abs(proposed - lower) <= 1e-8:
            rho = -1.0
        elif abs(proposed - upper) <= 1e-8:
            rho = 1.0
        else:
            rho = brentq(lambda r: observed(r) - proposed, -1, 1, xtol=1e-10)
        result[i, j] = result[j, i] = rho
    # Pairwise inversion does not guarantee a feasible joint Gaussian vector.
    _factor(result, "latent correlation")
    return result, bounds


def stationary_factors(correlation, phi):
    correlation = validate_correlation(correlation, len(correlation))
    phi = np.asarray(phi, dtype=float)
    if phi.shape != (len(correlation),) or not np.isfinite(phi).all() or np.any(np.abs(phi) >= 1):
        raise ValueError("Each channel needs one latent AR coefficient strictly between -1 and 1")
    innovation = correlation * (1 - np.outer(phi, phi))
    return _factor(correlation, "latent correlation"), _factor(innovation, "innovation covariance")


def simulate_blocks(margins, correlation, phi, size, seed, block_size=8192):
    """Yield (observations, latent states) without restarting the chain between blocks."""
    if not margins or np.shape(correlation) != (len(margins), len(margins)):
        raise ValueError("correlation must match the number of margins")
    if any(not isinstance(n, (int, np.integer)) or n < 1 for n in (size, block_size)):
        raise ValueError("size and block_size must be positive integers")
    phi = np.asarray(phi, dtype=float)
    initial, shock = stationary_factors(correlation, phi)
    rng = np.random.default_rng(seed)
    state = initial @ rng.standard_normal(len(margins))
    for start in range(0, size, block_size):
        count = min(block_size, size - start)
        latent = np.empty((count, len(margins)))
        first = int(start == 0)
        if first:
            latent[0] = state
        noise = rng.standard_normal((count - first, len(margins)))
        # Fixed reduction order keeps the random path independent of block size.
        for step, draw in enumerate(np.einsum("ij,kj->ki", shock, noise), first):
            state = phi * state + draw
            latent[step] = state
        output = np.column_stack([translate(m, latent[:, i]) for i, m in enumerate(margins)])
        yield output, latent


def simulate(margins, correlation, phi, size, seed):
    """Return the complete series for diagnostics on moderate-sized runs."""
    if size < 2:
        raise ValueError("size must exceed one")
    return next(simulate_blocks(margins, correlation, phi, size, seed, size))
