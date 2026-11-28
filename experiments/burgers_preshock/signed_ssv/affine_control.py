"""Literal signed-rate ablation using an affine physical-time clock.

s(t) = 1 + gamma*(t-t1), L=s**1.5 and A=s**0.5 on s>0. Gamma has
units of inverse physical time. Negative gamma implies the unique event
T=t1-1/gamma. Fixing s(t1)=1 and demanding s(T)=0 leaves one degree of
freedom: s(t)=(T-t)/(T-t1). A separate free T in that very same affine
factor is redundant. A shared signed gamma therefore predicts one event
time for every trajectory with the same observation schedule.

Dictionary scores are computed from three Eulerian observations of one
compressive branch. Select a shared clock by passing validation cases
to select_gamma, or an individual clock by passing one case. The basis
and preprocessing are fixed; no latent dynamics are involved.
"""
import numpy as np


CANDIDATES = (-8., -4., -2., -1., -.5, -.25, -.125, 0.,
              .125, .25, .5, 1., 2., 4., 8.)
RADIUS = 0.16


def _observations(x, times, frames, centers, levels):
    x, times, frames, centers, levels = [
        np.asarray(v, dtype=float) for v in (x, times, frames, centers, levels)]
    if x.ndim != 1 or len(x) < 3 or not np.all(np.diff(x) > 0):
        raise ValueError("Expected an increasing spatial grid")
    if (times.shape != (3,) or frames.shape != (3, len(x)) or
            centers.shape != (3,) or levels.shape != (3,) or not np.all(np.diff(times) > 0)):
        raise ValueError("Expected precisely three chronological observations and their local centers")
    if not all(np.all(np.isfinite(v)) for v in (x, times, frames, centers, levels)):
        raise ValueError("Observations must be finite")
    return x, times, frames, centers, levels


def _predict(x, template, center, level, query, dt, ratio, speed):
    # The sampled Gaussian total field is extended by zero beyond the input window.
    source = center + (query - (center + speed * dt)) / ratio**1.5
    key = np.interp(source, x, template, left=0., right=0.)
    return level + np.sqrt(ratio) * (key-level)


def affine_scores(x, times, frames, centers, levels):
    """Relative squared local field errors, shape [dictionary candidate, target].

    Columns independently forecast frames 2 and 3 from frame 1. Center drift
    uses only frame 1's observed velocity, including for frame 3; later observed
    centers and levels do not enter this ranking. Only the target values are
    read at the two holdout times. The denominator is residual energy about
    the first observed center level. An expired clock receives infinite loss.
    """
    x, times, frames, centers, levels = _observations(x, times, frames, centers, levels)
    offsets = np.linspace(-RADIUS, RADIUS, 81)
    errors = np.full((len(CANDIDATES), 2), np.inf)
    level, center = levels[0], centers[0]
    for col, j in enumerate((1, 2)):
        dt = times[j]-times[0]
        query = center + level*dt + offsets
        if query[0] < x[0] or query[-1] > x[-1]:
            raise ValueError("Ranking window extends outside an observed frame")
        target = np.interp(query, x, frames[j])
        norm_sq = max(np.sum((target-level)**2), 1e-24)
        for row, gamma in enumerate(CANDIDATES):
            scale = 1.+gamma*dt
            if scale > 0:
                prediction = _predict(x, frames[0], center, level, query, dt, scale, level)
                errors[row, col] = np.sum((prediction-target)**2)/norm_sq
    return errors


def select_gamma(scores, mode="all", nonnegative=False):
    """Choose a shared (stack of validation ICs) or local (one IC) clock.

    mode='third' ranks by the error on the third frame. 'second' uses only the
    first transition. 'all' averages both. Each IC carries equal weight. Ties
    prefer the clock of smaller magnitude.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim == 2:
        scores = scores[None]
    if scores.ndim != 3 or scores.shape[1:] != (len(CANDIDATES), 2) or not len(scores):
        raise ValueError("Expected a nonempty collection with 15 candidates and two target errors")
    columns = {"all": [0, 1], "second": [0], "third": [1]}
    if mode not in columns:
        raise ValueError("mode must be 'all', 'second', or 'third'")
    means = np.mean(scores[:, :, columns[mode]], axis=(0, 2))
    eligible = [(v, abs(g), g) for g, v in zip(CANDIDATES, means)
                if np.isfinite(v) and (not nonnegative or g >= 0)]
    if not eligible:
        raise ValueError("No eligible clock has a finite ranking loss")
    return min(eligible)[2]


def freeze_affine(x, times, frames, centers, levels, gamma):
    """Freeze the observed frame-3 template, its local chart and the selected gamma."""
    x, times, frames, centers, levels = _observations(x, times, frames, centers, levels)
    gamma = float(gamma)
    if gamma not in CANDIDATES:
        raise ValueError("Clock gamma must be a dictionary entry")
    if 1.+gamma*(times[-1]-times[0]) <= 0:
        raise ValueError("Cannot freeze an affine clock that expires by the observation cutoff")
    event = float(times[0]-1./gamma) if gamma < 0 else None
    # All three independent measurements estimate the constant particle velocity.
    speed = float(np.median(levels))
    return {"gamma": gamma, "T": event,
            "X": None if event is None else float(centers[-1] + (event-times[-1])*speed),
            "U": speed, "t1": float(times[0]), "t_ref": float(times[-1]),
            "center": float(centers[-1]), "level": float(levels[-1]),
            "x": x.tolist(), "template": frames[-1].tolist()}


def forecast_affine(params, x_query, t):
    """Evaluate one frozen frame-3 template; return NaNs for expired clocks."""
    query = np.asarray(x_query, dtype=float)
    if params["T"] is not None and t >= params["T"]:
        return np.full_like(query, np.nan)
    gamma = params["gamma"]
    denom = 1.+gamma*(params["t_ref"]-params["t1"])
    ratio = (1.+gamma*(t-params["t1"]))/denom
    if ratio <= 0:
        return np.full_like(query, np.nan)
    return _predict(params["x"], params["template"], params["center"], params["level"],
                    query, t-params["t_ref"], ratio, params["U"])


def affine_coverage(params, t):
    """Counts for an evaluation horizon; t may be case-specific.

    Event coverage counts finite event predictions. Forecast coverage counts
    samples with a still-positive affine clock. Expired predictions carry no
    finite profile and remain visible in the denominator.
    """
    times = np.broadcast_to(np.asarray(t, dtype=float), (len(params),))
    finite = [case["T"] is not None for case in params]
    expired = sum(has_event and horizon >= case["T"]
                  for case, horizon, has_event in zip(params, times, finite))
    return dict(total=len(params), finite_event=int(sum(finite)), expired=int(expired),
                forecast_available=int(len(params)-expired))
