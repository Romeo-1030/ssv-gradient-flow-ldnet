"""Measure the local inverse cubic coefficient from one early reference frame.

The synthetic experiment has paired clean targets at the three observation
times. The center and background can come from noisy prefix inputs. Noise
affects which velocity levels are distinguishable; this routine does not
differentiate a noisy field or read an event label.
"""
import numpy as np


def _inverse_at(values, positions, levels):
    """Local four-point interpolation of x(u) on an increasing velocity grid."""
    interval = np.clip(np.searchsorted(values, levels) - 1, 0, len(values)-2)
    start = np.clip(interval - 1, 0, len(values)-4)
    index = start[:, None] + np.arange(4)
    v = values[index]
    weights = np.ones_like(v)
    for i in range(4):
        for j in range(4):
            if i != j:
                weights[:, i] *= (levels-v[:, j])/(v[:, i]-v[:, j])
    estimate = np.sum(weights*positions[index], axis=1)
    # Preserve the known interval for a steep or uneven inverse stencil.
    left, right = positions[interval], positions[interval + 1]
    outside = (estimate < np.minimum(left, right)) | (estimate > np.maximum(left, right))
    return np.where(outside, np.interp(levels, values, positions), estimate)


def bend_targets(x, clean_field, xc, U, observation_sigma, radius=.16):
    """Return (coefficient, eligible, diagnostic) for the cubic inverse term.

    D(d) = [x(U-d)-x(U+d)]/(2d) = b1 + b3*d² + O(d⁴). Paired
    levels remove all even inverse terms. Regressing D across levels removes
    the unknown linear coefficient b1. The target is b3 = k*s(t)² under the
    SSV model. A d⁴ nuisance term removes leading finite-window bias. A useful
    dimensionless training residual is log(k*s²) - log(b3), on valid rows.
    """
    if not np.isfinite(observation_sigma) or observation_sigma < 0 or radius <= 0:
        raise ValueError("Expected nonnegative noise SD and positive radius")
    x, clean_field = np.asarray(x, dtype=float), np.asarray(clean_field, dtype=float)
    mask = (x >= xc-radius) & (x <= xc+radius)
    X, v = x[mask], clean_field[mask]-U
    if len(X) < 10:
        return 0., False, {"reason": "few_nodes"}
    # Retain the contiguous decreasing flank that crosses the prescribed
    # background nearest the observed center. Never sort a folded flank.
    crossings = np.flatnonzero((v[:-1]>=0) & (v[1:]<=0) & (v[:-1]>v[1:]))
    if not len(crossings):
        return 0., False, {"reason": "no_crossing"}
    cross = int(crossings[np.argmin(abs((X[crossings]+X[crossings+1])*.5-xc))])
    left, right = cross, cross+1
    while left>0 and v[left-1]>v[left]:
        left -= 1
    while right+1<len(v) and v[right]>v[right+1]:
        right += 1
    if right-left+1 < 10:
        return 0., False, {"reason": "short_monotone_flank"}
    values = v[left:right+1][::-1]
    positions = X[left:right+1][::-1] - xc
    dmax = .85*min(-values[0], values[-1])
    dmin = max(.25*dmax, 3*observation_sigma)
    if dmax<=0 or dmin>=.65*dmax or dmax-dmin < 3*observation_sigma:
        return 0., False, {"reason": "unresolved_levels"}
    amplitudes = np.linspace(dmin, dmax, 7)
    norm_u = amplitudes/dmax
    locations = _inverse_at(values, positions, np.r_[-amplitudes, amplitudes])
    widths = locations[:7]-locations[7:]
    dx = np.median(np.diff(X))
    if widths[0] < 3*dx or widths[-1]-widths[0] < 4*dx:
        return 0., False, {"reason": "unresolved_positions"}
    D = widths/(2*amplitudes)
    z = norm_u**2
    fit = np.polynomial.polynomial.polyfit(z, D-D[0], 2)
    leading = fit[1]
    secant = (D[-1]-D[0])/(z[-1]-z[0])
    if not (np.isfinite(leading) and .25*secant <= leading <= 4*secant
            and leading > np.finfo(float).eps * np.max(abs(D))*128):
        return 0., False, {"reason": "unresolved_cubic"}
    return float(leading/dmax**2), True, {
        "reason": "ok", "dmin": float(dmin), "dmax": float(dmax),
        "nodes": int(right-left+1), "relative_bend": float(leading/np.mean(D)),
    }
