"""Use the approved Burgers LDNet with row-specific observation cutoffs.

The decoder is linear in its Fourier coefficients. Its fixed physical basis
and inputs can therefore be cached for exact full-field training.
"""
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ldnet_dual.model import LDNet as ThreeFrameLDNet
from ldnet_dual.model import ODE_STEPS, T_LAST, dual_prior, geometry, interpolate


class LDNet(ThreeFrameLDNet):
    def _observations(self, frames, observed_times):
        if observed_times is None:
            return frames, self.times.expand(len(frames), -1)
        if observed_times.shape != frames.shape[:2]:
            raise ValueError("Expected one time per supplied snapshot and trajectory")
        # A repeated time denotes padding. Always source its field from the
        # earlier observed slot, even if the caller passed an unmasked archive.
        first = frames[:, 0]
        second = torch.where((observed_times[:, 1] == observed_times[:, 0])[:, None],
                             first, frames[:, 1])
        third = torch.where((observed_times[:, 2] == observed_times[:, 1])[:, None],
                            second, frames[:, 2])
        return torch.stack((first, second, third), dim=1), observed_times

    def _geometry(self, charts, t, x, times):
        # The original geometry routine anchors its clock at T_LAST. Shift
        # time and foot together to keep both x0 + U*t and T - t invariant.
        shift = T_LAST - times[:, -1]
        valid, foot, velocity, stop, k = charts.unbind(-1)
        adjusted = torch.stack((valid, foot - velocity*shift[:, None], velocity,
                                stop + shift[:, None], k), dim=-1)
        return geometry(adjusted, t + shift, x), times + shift[:, None]

    def features(self, frames, charts, t, observed_times=None):
        frames, times = self._observations(frames, observed_times)
        peak = frames.abs().amax(dim=(-2, -1)).clamp_min(1e-4)
        windows = (frames[:, :, ::8] / peak[:, None, None])[:, None]
        scales = peak[:, None]
        clocks = (t - times[:, -1])[:, None]
        if self.arm == "raw":
            return windows, scales, clocks

        geom, shifted_times = self._geometry(charts, t, t[:, None], times)
        foot, velocity, stop, k, remaining = geom[:5]
        tau = stop[:, :, None] - shifted_times[:, None, :]
        amp = (tau / k[:, :, None]).sqrt()
        centers = foot[:, :, None] + velocity[:, :, None] * shifted_times[:, None, :]
        locations = centers[..., None] + (tau * amp)[..., None] * self.levels
        observed = frames[:, None].expand(-1, charts.shape[1], -1, -1)
        local = interpolate(observed, locations)
        local = (local - velocity[:, :, None, None]) / amp[..., None].clamp_min(1e-5)
        local_clock = (tau[:, :, -1] / remaining).clamp_min(1e-6).log()
        return (torch.cat((windows, local), dim=1),
                torch.cat((scales, amp[:, :, -1]), dim=1),
                torch.cat((clocks, local_clock), dim=1))

    def coefficients_from_features(self, windows, scales, clocks):
        batch = len(windows)
        network_input = torch.cat((windows.flatten(2), scales.clamp_min(1e-6).log()[..., None]),
                                  dim=-1).flatten(0, 1)
        context = self.encoder(network_input)
        z = context
        dt = clocks.reshape(-1, 1) / ODE_STEPS
        for _ in range(ODE_STEPS):
            z = z + dt * self.vector_field(torch.cat((z, context), dim=1))
        return self.decoder(torch.cat((z, context), dim=1)).reshape(batch, -1)

    def coefficients(self, frames, charts, t, observed_times=None):
        return self.coefficients_from_features(*self.features(frames, charts, t, observed_times))

    def _basis(self, phase):
        angle = phase[..., None] * self.harmonics
        return torch.cat((torch.ones_like(phase[..., None]), angle.cos(), angle.sin()), dim=-1)

    def design(self, frames, charts, t, x, observed_times=None):
        frames, times = self._observations(frames, observed_times)
        peak = frames.abs().amax(dim=(-2, -1)).clamp_min(1e-4)
        last = interpolate(frames[:, -1], x)
        physical = self._basis(x * (math.pi / 7.)) * peak[:, None, None]
        if self.arm == "raw":
            return last, physical

        geom, _ = self._geometry(charts, t, x, times)
        amp, xi, v, cubic, local, background = geom[5:]
        prior = (local * cubic).sum(dim=1) + background * last
        local_phase = 2. * torch.atan(torch.asinh(xi) / 2.)
        amplitude = local * amp[:, :, None] * (1. + v.abs())
        moving = self._basis(local_phase) * amplitude[..., None]
        design = torch.cat(((physical * background[..., None])[:, None], moving), dim=1)
        return prior, design.transpose(1, 2).flatten(2)

    def forward(self, frames, charts, t, x, observed_times=None):
        prior, design = self.design(frames, charts, t, x, observed_times)
        coeff = self.coefficients(frames, charts, t, observed_times)
        return prior + torch.bmm(design, coeff[..., None]).squeeze(-1)
