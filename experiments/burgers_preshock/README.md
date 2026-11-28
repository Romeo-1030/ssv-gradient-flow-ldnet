# Three-frame forecasts of inviscid Burgers before shock formation

Given three early velocity fields from a random double-Gaussian initial condition, can we locate the compressive fronts and predict their shape close to the first shock? On the 176 held-out initial conditions, a frozen two-front self-similar model reached **19.45% median local waveform error at 95% of the true shock time** with noisy observations. An LDNet trained on the same early frames improved the full field but increased the error at the first front.

## What the model sees

The equation is $u_t+u u_x=0$. The observation times are 0.04, 0.10 and 0.16. The last observation was at a median of 16% of the true first-shock time. Training uses 96 initial conditions and validation uses 32. Each has clean observations and one realization of additive Gaussian noise with standard deviation 0.2% of the first-frame peak. Training targets are the clean fields at the same early times. Model selection uses the first two frames to predict the third. Test-time inference receives all three frames.

The forward model keeps up to two compressive fronts. Each has an estimated center $x_c=x_0+Ut$, background speed $U$, prospective shock time $T$ and positive cubic coefficient $k$. With $q=x-x_c$, $w=u-U$ and $s=1+\gamma(t-0.04)$, the local model is

$$q=-(T-t)s w-k s^2 w^3.$$

A small MLP estimates $T$ and $k$ per candidate. All three training losses selected the shared dictionary coefficient $\gamma=0$. Then the spatial width is $(T-t)^{3/2}/\sqrt{k}$ and the velocity scale is $\sqrt{(T-t)/k}$. The dimensionless cubic profile and these powers are prescribed. The bend term uses symmetric velocity-level crossings to constrain the cubic coefficient when the early front is nearly linear. The released test initial-condition parameters are synthetic scoring inputs. Their exact characteristic solutions determine the true shock and the physical evaluation windows after all predictions have been frozen.

## What worked

Median percentage errors for the noisy 176-case cohort are shown below. The $k$ metric matches the true first branch to either saved candidate. The time and waveform columns use the model's own first-ranked candidate.

| Local estimator | Matched $k$ | First-shock time | First-front waveform at $0.95T_*$ |
| --- | ---: | ---: | ---: |
| Inverse-position loss | 65.23 | 1.317 | 55.67 |
| Velocity loss | 48.37 | 0.937 | 42.06 |
| Velocity + bend | 6.65 | 0.792 | 20.15 |
| Gradient / characteristics from observations | 22.56 | 0.405 | 19.14 |

The clean-input gradient baseline was especially accurate for $k$ (0.24%, versus 1.84% for velocity + bend). With noise, the bend estimator put 149/176 waveforms below 25% error, compared with 115/176 for the gradient estimator.

![Four held-out profiles in the coordinates estimated from three frames, with and without noise](formal_ssv/results/locked_collapse.png)

## What happens after attaching an LDNet

In the formal early-only experiment, each LDNet arm had four seeds and 3,000 full-batch updates per seed. LDNet weights were fitted with both three-frame reconstruction and two-to-third-frame extrapolation. Both retained SSV candidates contribute to one physical field. The local error below is measured in a window of radius 0.16 around the true first characteristic, normalized by the L2 norm of the background-subtracted reference velocity. The global relative error is evaluated on $[-6,6]$.

| Noisy input at $0.95T_*$ | Median local error | Local error at 90th percentile | Median full-field error |
| --- | ---: | ---: | ---: |
| Physical-coordinate LDNet | 90.31% | 187.10% | 71.53% |
| Two-front SSV + LDNet | 25.76% | 32.29% | 23.45% |
| Frozen two-front cubic SSV | 19.45% | 23.75% | 32.38% |

All 32 competing-front cases retained both true branches, and the bend estimator correctly ranked the first shock in 16. At $0.99T_*$ the full predictor still returns a field for every case, while 158/176 have an active matching local chart. The early-only and pilot LDNet experiments reused the same test cohort, which had already been scored in the SSV study. The pilot's **5.76%** local error at $0.95T_*$ used simulated future fields during training and validation. Its training budget also differed.

![Noisy held-out case with two competing fronts, showing the whole field and the two local forecasts](ldnet_full/results/two_fronts_noisy.png)

## Reproduce and continue

The three studies below share data and local chart utilities. The published source, numeric results, figures and frozen checkpoints are available directly in the repository.

| Study | Starting points |
| --- | --- |
| Three-frame SSV with the gradient baseline | [Protocol and results](formal_ssv/README.md) · [Bend implementation](formal_ssv/bend.py) · [Per-event estimates](formal_ssv/results/per_event.csv) |
| Early-only LDNet, the main comparison | [Protocol and results](ldnet_full/README.md) · [Model](ldnet_full/model_full.py) · [81-time error curve](ldnet_full/results/dense_curve.csv) · [Frozen results and weights](ldnet_full/results/) |
| Pilot LDNet with future supervision | [Pilot results](ldnet_dual/README.md) · [Two-front model](ldnet_dual/model.py) |

The [original three-frame proof of concept](PILOT.md) and the [signed-clock SSV pilot](signed_ssv/README.md) document how the local cubic model and its baselines were developed.

Use Python 3.12 with NumPy, PyTorch and Matplotlib. The early-only LDNet run used NumPy 2.3.5, PyTorch 2.11.0+cu128 and Matplotlib 3.11.2. The SSV-only fits used CPU PyTorch. Frozen LDNet scoring runs on CPU. To replay the early-only comparison with the supplied weights, run the following from the **repository root**. The script regenerates tables and figures in the extracted results directory.

```sh
python experiments/burgers_preshock/ldnet_full/score_full.py
```

The frozen-weight replay was checked in a clean directory. It reproduced 7,744 fixed-horizon rows for 176 initial conditions and the 81-time sweep. The resulting `scores.json` and eight CSV tables matched the archived files byte for byte.

For a fresh run on Windows, use PowerShell with the desired Python environment active. Each command writes to its own new output directory and launches an independent background job. The LDNet command loads the archived, frozen velocity + bend SSV ensemble.

```powershell
$base = '.\experiments\burgers_preshock'
$python = (Get-Command python).Source
& "$base\formal_ssv\run_background.ps1" -PythonExe $python -Out "$PWD\rerun_ssv"
& "$base\ldnet_full\run_background.ps1" -PythonExe $python -Out "$PWD\rerun_ldnet"
```

For model changes, start with [shape supervision](formal_ssv/bend.py), [the local chart and branch blending](ldnet_dual/model.py), and [the early-only learned correction](ldnet_full/model_full.py). Each study's `PROTOCOL.md` records its training and evaluation conditions. A concrete question for follow-up is whether limiting the learned correction outside the observed local-clock range preserves front accuracy while retaining the full-field gain. The training median clock increment was 0.059 and its maximum was 0.144. At $0.95T_*$ the median increment was 2.80. Any subsequent model selection using these results should be evaluated on fresh initial conditions and noise realizations.
