"""Three-frame Burgers LDNet in Eulerian coordinates or two frozen shock charts.

The prior release uses an encoder, forward-Euler latent dynamics and a
continuous Fourier decoder. Both models below learn these same three modules
from observations. The SSV version applies the shared modules to the global
field and each moving, rescaled chart, then blends the physical reconstructions.
"""
import math

import torch
from torch import nn


T_LAST = 0.16
N_OBS = 129
N_FREQ = 48
LATENT = 32
ODE_STEPS = 4


def interpolate(values, x):
    """Linear interpolation on [-6, 6]; the field extends by zero outside."""
    n = values.shape[-1]
    index = ((x + 6.0) * ((n - 1) / 12.0)).clamp(0, n - 1)
    lo = index.long().clamp_max(n - 2)
    left = values.gather(-1, lo)
    right = values.gather(-1, lo + 1)
    return torch.where(x.abs() <= 6.0, left + (index - lo) * (right - left), 0.0)


def geometry(charts, t, x):
    """Two spatial partition weights plus the uncovered background weight."""
    valid, foot, velocity, stop, k = torch.nan_to_num(charts).unbind(-1)
    present = (valid > 0) & charts.isfinite().all(-1) & (stop > T_LAST) & (k > 0)
    k = torch.where(present, k, 1.)
    stop = torch.where(present, stop, T_LAST + 1.)
    velocity = torch.where(present, velocity, 0.)
    foot = torch.where(present, foot, 0.)
    remaining = (stop - t[:, None]).clamp_min(1e-5)
    amplitude = (remaining / k).sqrt()
    width = remaining * amplitude
    displacement = x[:, None, :] - (foot + t[:, None] * velocity)[:, :, None]
    xi = displacement / width[:, :, None]
    # V + V**3 = -xi is the monotone real branch of the universal cubic.
    v = -(2.0 / math.sqrt(3.0)) * torch.sinh(torch.asinh((1.5 * math.sqrt(3.0)) * xi) / 3.0)
    cubic = velocity[:, :, None] + amplitude[:, :, None] * v
    # Exact local chart on the central physical interval, cosine taper outside.
    taper = ((displacement.abs() - .18) / .30).clamp(0., 1.)
    weights = .5 * (1. + torch.cos(math.pi * taper))
    weights = weights * (present & (t[:, None] < stop))[:, :, None]
    background = (1.0 - weights).prod(dim=1)
    denom = background + weights.sum(dim=1)
    return (foot, velocity, stop, k, remaining, amplitude, xi, v, cubic,
            weights / denom[:, None, :], background / denom)


def dual_prior(frames, charts, t, x):
    """Frozen two-candidate cubic prior with the last field as background."""
    *_, cubic, local, background = geometry(charts, t, x)
    return (local * cubic).sum(dim=1) + background * interpolate(frames[:, -1], x)


class LDNet(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ("raw", "ssv"):
            raise ValueError("arm must be 'raw' or 'ssv'")
        self.arm = arm
        self.encoder = nn.Sequential(nn.Linear(3 * N_OBS + 1, 96), nn.SiLU(),
                                     nn.Linear(96, LATENT), nn.Tanh())
        self.vector_field = nn.Sequential(nn.Linear(2 * LATENT, 64), nn.Tanh(),
                                          nn.Linear(64, LATENT), nn.Tanh())
        self.decoder = nn.Sequential(nn.Linear(2 * LATENT, 96), nn.SiLU(),
                                     nn.Linear(96, 1 + 2 * N_FREQ))
        nn.init.zeros_(self.decoder[-1].weight)
        nn.init.zeros_(self.decoder[-1].bias)
        self.register_buffer("levels", torch.linspace(-3., 3., N_OBS))
        self.register_buffer("times", torch.tensor([.04, .10, T_LAST]))
        self.register_buffer("harmonics", torch.arange(1, N_FREQ + 1).float())

    def evolve_decode(self, windows, scale, clock, phase):
        # Each row is an independent physical field or local chart. All use
        # the same weights, even when two distinct branches overlap.
        features = torch.cat((windows.flatten(1), scale.clamp_min(1e-6).log()[:, None]), dim=1)
        context = self.encoder(features)
        z = context
        step = clock[:, None] / ODE_STEPS
        for _ in range(ODE_STEPS):
            z = z + step * self.vector_field(torch.cat((z, context), dim=1))
        coeff = self.decoder(torch.cat((z, context), dim=1))
        angle = phase[:, :, None] * self.harmonics
        basis = torch.cat((angle.cos(), angle.sin()), dim=-1)
        return coeff[:, :1] + torch.bmm(basis, coeff[:, 1:, None]).squeeze(-1)

    def forward(self, frames, charts, t, x):
        peak = frames.abs().amax(dim=(-2, -1)).clamp_min(1e-4)
        samples = frames[:, :, ::8] / peak[:, None, None]
        elapsed = t - T_LAST
        phase = x * (math.pi / 7.)
        last = interpolate(frames[:, -1], x)
        if self.arm == "raw":
            return last + peak[:, None] * self.evolve_decode(samples, peak, elapsed, phase)

        (foot, velocity, stop, k, remaining, amplitude, xi, v, cubic,
         local, background) = geometry(charts, t, x)
        early_tau = stop[:, :, None] - self.times
        early_amp = (early_tau / k[:, :, None]).sqrt()
        early_width = early_tau * early_amp
        centers = foot[:, :, None] + velocity[:, :, None] * self.times
        sample_x = centers[:, :, :, None] + early_width[:, :, :, None] * self.levels
        b, branches, snapshots, n = sample_x.shape
        early = interpolate(frames[:, None, :, :].expand(-1, branches, -1, -1), sample_x)
        early = (early - velocity[:, :, None, None]) / early_amp[:, :, :, None].clamp_min(1e-5)
        r0 = stop - T_LAST
        log_clock = (r0 / remaining).clamp_min(1e-6).log()
        # Compress an unbounded similarity coordinate before Fourier evaluation.
        # The chart still resolves its center and retains the sign of either flank.
        local_phase = 2. * torch.atan(torch.asinh(xi) / 2.)
        windows = torch.cat((samples[:, None, :, :], early), dim=1).reshape(-1, snapshots, n)
        scales = torch.cat((peak[:, None], early_amp[:, :, -1]), dim=1).reshape(-1)
        clocks = torch.cat((elapsed[:, None], log_clock), dim=1).reshape(-1)
        phases = torch.cat((phase[:, None, :], local_phase), dim=1).reshape(b * (1 + branches), -1)
        learned = self.evolve_decode(windows, scales, clocks, phases).reshape(b, 1 + branches, -1)
        physical = last + peak[:, None] * learned[:, 0]
        # V grows like |xi|^(1/3) at the edges. The corresponding output scale
        # preserves a physical residual there also when the central core shrinks.
        chart = cubic + amplitude[:, :, None] * (1. + v.abs()) * learned[:, 1:]
        return background * physical + (local * chart).sum(dim=1)
