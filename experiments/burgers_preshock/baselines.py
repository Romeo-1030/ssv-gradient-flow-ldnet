"""Three-frame baselines for a local Burgers pre-shock chart experiment.

The camera-ready two-Gaussian release (d2fbbc9a6a0acad41f0518c56f24c38a5087b12a)
uses global center 0, spatial and amplitude exponents 1/2, and shared gamma=4.
The "heat" control transfers this spatial and amplitude transform to Burgers,
freezing the measured shape at the observation cutoff (frame three). This
coordinate-only test substitutes the observed shape for the trained decoder's
profile at its six-label cutoff. The "heat_fitted" companion fits gamma in
[0,8] by aligning the first observed profile to frames two and three, then
freezes the third observed shape under that clock for extrapolation.

The local registration reads only three measured centers from the candidate
detector. It subtracts the field value at each center and aligns each earlier
profile to the last one using independent width and amplitude multipliers.
The logarithms of both scales continue linearly in physical time. This finite
rate continuation does not give a finite-time singularity. No exact initial
condition, event time, event location, future profile or analytic exponent
enters either baseline.
"""
from __future__ import annotations

import numpy as np


def _minimize_scalar(loss, lower, upper):
    """Keep endpoints eligible and refine the best sampled basin."""
    grid = np.linspace(lower, upper, 33)
    losses = [loss(v) for v in grid]
    i = int(np.argmin(losses))
    left, right = grid[max(0, i-1)], grid[min(len(grid)-1, i+1)]
    ratio = (np.sqrt(5.)-1.)/2.
    a, b = right-ratio*(right-left), left+ratio*(right-left)
    fa, fb = loss(a), loss(b)
    for _ in range(28):
        if fa <= fb:
            right, b, fb = b, a, fa
            a = right-ratio*(right-left)
            fa = loss(a)
        else:
            left, a, fa = a, b, fb
            b = left+ratio*(right-left)
            fb = loss(b)
    candidates = [(losses[i], grid[i]), (fa, a), (fb, b)]
    return float(min(candidates)[1])


def _heat_forecast(x, template, t_ref, gamma, x_query, t):
    width = np.sqrt((1.+gamma*t)/(1.+gamma*t_ref))
    return np.interp(x_query/width, x, template, left=0., right=0.)/width


def _spatial_grid(params):
    return params['x0'] + params['dx'] * np.arange(len(params['template']))


def _local_register(x, times, frames, centers):
    radius = 0.36
    offsets = np.linspace(-radius, radius, 81)
    levels = np.array([np.interp(c, x, f) for f, c in zip(frames, centers)])
    last = frames[-1]-levels[-1]
    c_ref = centers[-1]
    widths, amplitudes, conditions, early_errors = [], [], [], []
    for field, center, level in zip(frames[:-1], centers[:-1], levels[:-1]):
        observed = np.interp(center+offsets, x, field)-level

        def aligned(log_width):
            return np.interp(c_ref+offsets/np.exp(log_width), x, last)

        def amplitude(template):
            # At fixed width, the free amplitude is a one-parameter LS problem.
            energy = max(np.dot(template, template), 1e-24)
            return np.clip(np.dot(observed, template)/energy, .5, 2.)

        def mismatch(log_width):
            template = aligned(log_width)
            return np.mean((observed-amplitude(template)*template)**2)

        log_width = _minimize_scalar(mismatch, -np.log(2.), np.log(2.))
        shape = aligned(log_width)
        amp = amplitude(shape)
        # Log-width and log-amplitude Jacobian. A linear profile has rank one.
        dlog = 1e-3
        dwidth = amp*(aligned(log_width+dlog)-aligned(log_width-dlog))/(2.*dlog)
        singular = np.linalg.svd(np.column_stack((dwidth, amp*shape)), compute_uv=False)
        condition = float(singular[0]/singular[-1]) if singular[-1] > 0. else None
        widths.append(float(np.exp(log_width)))
        amplitudes.append(float(amp))
        early_errors.append(float(np.sqrt(mismatch(log_width))))
        conditions.append(condition)

    widths.append(1.)
    amplitudes.append(1.)
    elapsed = times-times[-1]

    def rate(relative):
        # Anchoring the intercept reproduces the last observed center and shape.
        return float(np.dot(elapsed, relative)/np.dot(elapsed, elapsed))

    return {
        'x0': float(x[0]), 'dx': float(x[1]-x[0]), 'template': last.tolist(),
        't_ref': float(times[-1]), 'center': float(c_ref), 'level': float(levels[-1]),
        'speed': rate(centers-c_ref),
        'log_width_rate': rate(np.log(widths)), 'log_amplitude_rate': rate(np.log(amplitudes)),
        'early_centers': centers.tolist(), 'early_levels': levels.tolist(),
        'early_widths': widths, 'early_amplitudes': amplitudes,
        'registration_radius': radius, 'fit_scale_bounds': [.5, 2.],
        'early_registration_rmse': early_errors,
        'log_scale_jacobian_condition': conditions,
    }


def fit_baselines(x, times, frames, chart):
    """Return JSON-serializable forecasts. The chart supplies only 'centers'."""
    x, times, frames = (np.asarray(value, dtype=float) for value in (x, times, frames))
    centers = np.asarray(chart['centers'], dtype=float)
    if times.shape != (3,) or frames.shape != (3, len(x)) or centers.shape != (3,):
        raise ValueError('Exactly three observed fields, times and centers are required')
    if (len(x) < 3 or not np.all(np.diff(times) > 0.) or times[0] < 0.
            or x[1] <= x[0] or not np.allclose(np.diff(x), x[1]-x[0])):
        raise ValueError('Ordered nonnegative times and a uniform increasing grid are required')
    if not all(np.isfinite(v).all() for v in (x, times, frames, centers)):
        raise ValueError('Baseline inputs must be finite')

    first = frames[0]
    energy = max(float(np.sum(first**2)), 1e-24)

    def heat_loss(gamma):
        total = 0.
        for t, truth in zip(times[1:], frames[1:]):
            estimate = _heat_forecast(x, first, times[0], gamma, x, t)
            total += np.sum((estimate-truth)**2)
        return total/(2.*energy)

    fitted = _minimize_scalar(heat_loss, 0., 8.)

    def heat_params(gamma):
        return {'x0': float(x[0]), 'dx': float(x[1]-x[0]), 'template': frames[-1].tolist(),
                't_ref': float(times[-1]), 'gamma': gamma, 'early_loss': float(heat_loss(gamma))}

    return {
        'heat': heat_params(4.),
        'heat_fitted': {**heat_params(fitted), 'fit_gamma_bounds': [0., 8.]},
        'background': _local_register(x, times, frames, centers),
    }


def predict_baseline(name, params, x_query, t):
    """Evaluate one frozen baseline at arbitrary locations and one physical time."""
    x_query = np.asarray(x_query, dtype=float)
    grid = _spatial_grid(params)
    template = np.asarray(params['template'])
    if name in ('heat', 'heat_fitted'):
        return _heat_forecast(grid, template, params['t_ref'], params['gamma'], x_query, t)
    if name != 'background':
        raise ValueError(f'Unknown baseline {name!r}')
    dt = t-params['t_ref']
    width = np.exp(dt*params['log_width_rate'])
    amplitude = np.exp(dt*params['log_amplitude_rate'])
    center = params['center']+dt*params['speed']
    sample = params['center']+(x_query-center)/width
    residual = np.interp(sample, grid, template, left=-params['level'], right=-params['level'])
    return params['level']+amplitude*residual
