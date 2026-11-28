"""Fit the local, generic inviscid Burgers preshock from three sampled fields.

All bandwidths below are specified in units of the observed grid or its span.
The estimator has no knowledge of the IC family parameters or the shock clock.
Only interior compressive flanks that persist across all three frames qualify.
"""

import numpy as np
from numpy.polynomial import Polynomial


def cubic_profile(z):
    """Unique real v for z = -v - v**3, including at z = 0."""
    z = np.asarray(z, dtype=float)
    return -2 / np.sqrt(3) * np.sinh(np.arcsinh(1.5 * np.sqrt(3) * z) / 3)


def _flanks(x, u):
    dx = x[1] - x[0]
    span = x[-1] - x[0]
    # For independent observation noise the second-difference noise SD is
    # sqrt(6)*sigma. The median makes the quiet parts of the field informative.
    second = np.diff(u, n=2)
    noise = np.median(np.abs(second - np.median(second))) / (0.67449 * np.sqrt(6))
    amplitude = np.ptp(u)
    if amplitude == 0:
        return []
    noise_factor = min(1.5, np.sqrt(noise / (0.003 * amplitude)))
    radius = max(5, round(span / dx * (0.010 + 0.012 * noise_factor)))
    detect_radius = max(radius, round(span / dx * 0.018))

    # Local cubic least-squares first derivative for candidate detection.
    axis = np.linspace(-1, 1, 2 * detect_radius + 1)
    weights = np.linalg.pinv(np.polynomial.polynomial.polyvander(axis, 3))[1]
    weights /= detect_radius * dx
    gradient = np.correlate(u, weights, mode="valid")
    strongest = -np.min(gradient)
    threshold = max(0.06 * strongest, 4 * noise * np.linalg.norm(weights))
    minima = np.flatnonzero(
        (gradient[1:-1] < gradient[:-2])
        & (gradient[1:-1] <= gradient[2:])
        & (gradient[1:-1] < -threshold)
    ) + 1

    selected = []
    for i in minima[np.argsort(gradient[minima])]:
        # An intervening recovery in slope separates genuine flanks. This
        # prevents small ripples around the strongest flank being counted twice.
        distinct = True
        for j, _ in selected:
            left, right = sorted((i, j))
            rise = gradient[left:right + 1].max() - gradient[i]
            if right - left < 2 * detect_radius or rise < 0.20 * abs(gradient[i]):
                distinct = False
                break
        if not distinct:
            continue
        center = i + detect_radius
        local_x = np.linspace(-1, 1, 2 * radius + 1)
        local_u = u[center - radius:center + radius + 1]
        # Fit x(u) on the compressive flank. Its Taylor cubic is regular even
        # when u(x) gets steep. The local fifth-degree fit absorbs two higher
        # Taylor terms while leaving slope and cubic independently measurable.
        scale_u = np.ptp(local_u) / 2
        mean_u = np.mean(local_u)
        if scale_u <= 2 * noise or local_u[0] <= local_u[-1]:
            continue
        norm_u = (local_u - mean_u) / scale_u
        p = Polynomial(np.polynomial.polynomial.polyfit(norm_u, local_x, 5))
        roots = p.deriv(2).roots()
        turning = [float(r.real) for r in roots if abs(r.imag) < 1e-8
                   and norm_u.min() < r.real < norm_u.max()
                   and abs(p(r.real)) < 0.70 and p.deriv(3)(r.real) < 0]
        if not turning:
            continue
        root = min(turning, key=lambda root: abs(p(root)))
        bandwidth = radius * dx
        inverse_slope = bandwidth * p.deriv()(root) / scale_u
        if inverse_slope >= 0:
            continue
        slope = 1 / inverse_slope
        if slope >= -threshold:
            continue
        inverse_third = bandwidth * p.deriv(3)(root) / scale_u**3
        third = -inverse_third * slope**4
        measurement = (x[center] + p(root) * bandwidth, mean_u + scale_u * root,
                       slope, third)
        selected.append((i, measurement))
        if len(selected) == 2:
            break
    return [flank for _, flank in selected]


def observed_tracks(x, times, frames):
    """Detect and match compressive flanks on the supplied 2- or 3-frame prefix."""
    x, times, frames = (np.asarray(a, dtype=float) for a in (x, times, frames))
    if x.ndim != 1 or len(x) < 33 or np.any(np.diff(x) <= 0):
        raise ValueError("x must be an increasing one-dimensional grid with >=33 points")
    if not np.allclose(np.diff(x), x[1] - x[0]):
        raise ValueError("x must be uniformly spaced")
    if times.shape not in ((2,), (3,)) or np.any(np.diff(times) <= 0) or frames.shape != (len(times), len(x)):
        raise ValueError("expected two or three ordered times and matching sampled fields")
    if not all(np.all(np.isfinite(a)) for a in (x, times, frames)):
        raise ValueError("observations must be finite")

    tracks = [[f] for f in _flanks(x, frames[0])]
    for dt, frame in zip(np.diff(times), frames[1:]):
        flanks = _flanks(x, frame)
        # One-to-one matching near the forward characteristic from the previous
        # frame. Persistent branches only; never fill missing frames by guessing.
        distances = sorted(
            (abs(f[0] - (track[-1][0] + dt * track[-1][1])), i, j)
            for i, track in enumerate(tracks) for j, f in enumerate(flanks)
        )
        matched = {}
        used = set()
        for distance, i, j in distances:
            if distance > 0.035 * (x[-1] - x[0]):
                break
            if i not in matched and j not in used:
                matched[i] = tracks[i] + [flanks[j]]
                used.add(j)
        tracks = list(matched.values())

    return tracks


def fit_charts(x, times, frames):
    """Fit the physics-only comparison on three fields, ranked by predicted time."""
    times = np.asarray(times, dtype=float)
    if times.shape != (3,):
        raise ValueError("expected exactly three ordered frame times")
    tracks = observed_tracks(x, times, frames)
    charts = []
    for track in tracks:
        centers, levels, slopes, thirds = np.asarray(track).T
        # On a compressive characteristic, -1/u_x = T-t and dx/dt = U.
        T = float(np.median(times - 1 / slopes))
        if T <= times[-1]:
            continue
        U = float(np.median(levels))
        X = float(np.median(centers + (T - times) * U))
        k = float(np.median(thirds / (6 * slopes**4)))
        charts.append(dict(T=T, X=X, U=U, k=k,
                           centers=centers.tolist(), levels=levels.tolist(),
                           slopes=slopes.tolist(), thirds=thirds.tolist()))
    return sorted(charts, key=lambda chart: chart["T"])
