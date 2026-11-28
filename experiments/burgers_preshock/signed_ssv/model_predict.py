"""Evaluate frozen local predictions at requested physical locations and times."""
import sys
from pathlib import Path

import numpy as np

from affine_control import forecast_affine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from chart import cubic_profile


def scales(event, t):
    """Return the physical center, halfwidth and amplitude for a valid cubic chart."""
    if event["kind"] not in ("joint", "gradient") or event["T"] is None:
        return None
    tau = event["T"] - t
    s = 1.0 + event["gamma"]*(t - event["t1"])
    k = event["k"]
    if tau <= 0 or s <= 0 or k is None or k <= 0:
        return None
    width = tau**1.5 * np.sqrt(s/k)
    amplitude = np.sqrt(tau/(k*s))
    return event["x0"] + t*event["U"], width, amplitude


def predict(event, x_query, t):
    """Evaluate one candidate; an expired clock has no pre-shock continuation."""
    query = np.asarray(x_query, dtype=float)
    if event is None:
        return np.full_like(query, np.nan)
    if event["kind"] == "affine":
        return forecast_affine(event["clock"], query, t)
    chart_scales = scales(event, t)
    if chart_scales is None:
        return np.full_like(query, np.nan)
    center, width, amplitude = chart_scales
    return event["U"] + amplitude*cubic_profile((query - center)/width)
