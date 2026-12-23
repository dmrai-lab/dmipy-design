# dmipy-design — Agent Guide

**Read this file, not the whole tree.** dmipy-design designs deliverable diffusion gradient
waveforms under scanner limits (the **gradient** layer works in the instant-pulse approximation —
ideal hard RF), and, as a first step beyond that, designs the **refocusing RF pulse itself**
(`design_refocusing_rf`). It is part of the [dmipy](https://github.com/dmrai-lab/dmipy) ecosystem
— it produces waveforms that [dmipy-sim](https://github.com/dmrai-lab/dmipy-sim) can simulate and
that export to a scanner via Pulseq.

## Scope — what belongs here (and what does not)

**Here:**
- **NOW** — the SQP gradient-waveform design oracle (`optimizers/now.py`).
- **Timing** — encoding-window budget + the derived pre/post-180 asymmetry (`optimizers/timing.py`).
- **PGSTE** — stimulated-echo diffusion encoding through NOW (`optimizers/stimulated_echo.py`).
- **Pulseq I/O** — scanner-runnable `.seq` export + offline checks (`pulseq_export.py`).
- **Scanner constraints** — hardware/time limits + the SAFE PNS model (`constraints.py`, `now.py`).
- **Refocusing RF** — `design_refocusing_rf` (`optimizers/rf_pulse.py`): a B1-robust 180° RF
  envelope (hyperbolic-secant adiabatic warm start + GRAPE refinement), scored by the crushed-echo
  refocusing efficiency through a Bloch forward. NumPy/SciPy only; can warm-start from a dmipy-sim
  `B1Pulse` constructor (`adiabatic_hs`/`bir4`/`composite`) via `warm_start=`.
- **Substrate-informed waveform design** — `replay_design.py::design_discriminating_waveform`:
  optimise a gradient waveform *through* a stored Monte-Carlo substrate by replaying a `.rpk`
  pack (`dmipy_replay.replay`), e.g. `max_g |E_cyl - E_sph|`. Closed-form gradient through the
  pack's band projection + complex mean → SciPy L-BFGS-B (no autodiff); the waveform is synthesised
  in the pack's own band basis (the window's sines, `n_basis <= K`) + PGSE warm start, on the
  scanner's gradient raster. The substrate-informed counterpart to NOW's substrate-blind b-maximiser.
- **Replay certificate** — `certify.py`: the sup of the replay error over the deliverable set
  (`DeliverableSet`, the same `WaveformProblem` NOW optimises over) within a pack's stored band,
  the pack's walk-free truncation term quoted beyond it; a window's band count is dmipy-replay's one
  derivation (`mode_count`; a scanner class's band is its `Envelope`'s, `envelope_of`).

**NOT here (still out of scope):**
- CRLB / Fisher-information optimal experiment design.
- Column-generation multishell protocol design.

Do not add the above here. RF design is limited to the refocusing-pulse layer above (the
diffusion *gradient* is still instant-pulse); it is not a general RF-pulse-design package.

## NOW is the design oracle — use it

`optimizers/now.py::design_waveform_now` maximises `b = gᵀQg` with active-set SQP (scipy SLSQP),
constraints expressed the way NOW expresses them — LINEAR matrices (per-axis slew, refocus
`q(TE)=0`, moments M1/M2), amplitude as box bounds, nonlinear b-tensor **shape** + Maxwell +
OGSE-spectral, with **analytic** objective + constraint Jacobians (NO autodiff). One solver, all
shapes: **LTE / PTE / STE** (`b_delta = 1 / -0.5 / 0`), and **OGSE** via `spectral_freq`. The full
deliverability set: slew / amplitude / M1 / M2 / shape / Maxwell / spectral / **PNS (SAFE)** /
**heat (∫g²)**. Every designer takes `limits=` (dmipy-replay's `ScannerLimits`: the cited catalogue, whose `safe_model` the PNS constraint reads) and a `timing=` budget (dmipy-replay's `SequenceTiming`; `DEFAULT_TIMING` when none is given). Returns a `NowDesign` whose `.to_sequence()` is dmipy-replay's `ScannerSequence` (`from_btensor_waveform` of the designed physical gradient, built to the budget) and `.effective_G()` its folded gradient.

**Two modes.** `design_waveform_now` maximises b at a **fixed TE**. The inverse —
`min_te_for_b` (`optimizers/min_te.py`) — gives a *required* b-value the **shortest TE** that
reaches it (the SNR-optimal design: shorter TE ⇒ less T2 decay). It is a thin wrapper that
**bisects TE around the same max-b primitive** (achievable b is monotonic in TE); it does not
add a second solver. Returns `(NowDesign, te)`.

**Why NumPy + SciPy, not JAX:** active-set SQP is sequential (bad for vmap/autodiff), and feeding
scipy a JAX-autodiff objective crosses a per-iteration numpy↔JAX bridge that dominates wall-clock.
Pure-numpy-analytic derivatives → scipy calls NumPy directly (LTE ~1 s). For scipy problems go
fully numpy-analytic; never scipy-over-autodiff. **Do not introduce a JAX dependency here.**

## Robustness constraints — ON by default

`null_M1` (velocity), `null_M2` (acceleration), `maxwell` (concomitant field) default on: a
*needed-but-off* constraint biases the measurement, while an unneeded one only costs b (SNR). Turn
one off only when its confound is absent. All indices (`m1_index`, `m2_index`, `maxwell_index`)
are always reported. Fully-constrained designs are hardest to converge — raise `n_restarts` if
`feasible=False`.

## Timing → asymmetric encoding windows (no asymmetry knob)

Asymmetry is a *consequence* of the sequence timing, not a choice. `SequenceTiming(t_excite,
t_refocus, t_readout_pre_echo, t_prep)` holds the physical budget; the 180 is pinned at TE/2 and
the encoding is OFF during the excitation lead-in, the 180, and the readout tail. Because lead-in ≠
readout-pre-echo (and partial Fourier shortens the post-180 window), the pre/post windows come out
unequal — the optimum is asymmetric as an *output*. Build from a readout
(`SequenceTiming.from_readout(..., partial_fourier=…)`) or a scanner sequence
(`SequenceTiming.from_pulseq(seq)`). `symmetric=True` gives the conventional (dead-timed) waveform.

The design grid (`NowDesign.G`, the masks, the pulse indices) starts at the excitation; `t_prep` (the time from the
sequence start to the excitation centre) only places it, once, in the reader's builder (`timing.relative()` in the masks).
`DEFAULT_TIMING.t_prep` is half its own excitation, so the finite 90 starts at the sequence start and the reader's Bloch
replay accepts the design. Never shift the gradient here.

## PGSTE (`optimizers/stimulated_echo.py`)

PGSTE reuses the NOW core unchanged (same q / b-tensor); only the layout differs (3×90 stimulated
echo, no 180), and the layout is dmipy-replay's stimulated-echo assembler read on the grid by
`optimizers/timing.py::stimulated_echo_mask` (matched transverse periods `τ₁ = τ₃` around a gradient-off
mixing time TM, `TE = 2 t_store + TM`, the sign flip at the recall). `design_stimulated_echo` hands the mask
to the NOW core; the result's `.to_sequence()` is dmipy-replay's `from_pgste_waveform` of the designed
gradient, with the three pulses and the budget. RF playback of the 3×90 is dmipy-sim's job.

## Spectral paradigm (OGSE)

OGSE and PGSE share the same (linear) b-tensor; what distinguishes OGSE is spectral content, which
the b-tensor can't see. `design_waveform_now` always reports the encoding power spectrum
(`spectral_rms`), and `spectral_freq=f` drives the RMS encoding frequency to `f`. Per
`ln S ≈ −∫ D(ω)|q̃(ω)|² dω`, `encoding_spectrum` (in `timing.py`) is the FFT-based
centroid/bandwidth/rms post-hoc quantity.

## Pulseq (`pulseq_export.py`)

`design_to_pulseq(design, scanner=…)` builds a native spin echo on real `{Gmax, slew, raster,
dead-time}` limits (from dmipy-sim's `PULSEQ_SYSTEMS`), resampling the designed gradient onto the
gradient raster and placing the 180 in the reserved TE/2 gap. `pulseq_delivery_report` /
`pulseq_pns_report` run the offline acceptance checks (timing, realized Gmax/slew, b-tensor
round-trip, SAFE PNS). Needs the `[pulseq]` extra (dmipy-sim + pypulseq).

## Module map

| File | Role |
|------|------|
| `optimizers/now.py` | `design_waveform_now`, `NowDesign` — the SQP design oracle (LTE/PTE/STE/OGSE) |
| `optimizers/min_te.py` | `min_te_for_b` — shortest TE for a target b (SNR-optimal), bisecting NOW |
| `optimizers/timing.py` | dmipy-replay's `SequenceTiming` re-exported, `DEFAULT_TIMING`, `encoding_mask` (the spin-echo windows on a grid; `symmetric=` the vanilla waveform), `stimulated_echo_mask`, `encoding_spectrum(seq)` — NumPy-only, JAX-free |
| `optimizers/stimulated_echo.py` | `design_stimulated_echo` — PGSTE via the NOW core in dmipy-replay's stimulated-echo layout |
| `optimizers/rf_pulse.py` | `design_refocusing_rf`, `RfPulseDesign` — B1-robust refocusing RF (adiabatic HS + GRAPE); `warm_start=` accepts a dmipy-replay `B1Pulse`; `to_rf_event(t_s)` puts the designed pulse in a schedule |
| `pulseq_export.py` | `.seq` export + delivery/PNS reports (needs `[pulseq]`) |
| `replay_design.py` | `design_discriminating_waveform` — substrate-informed waveform design by replaying `.rpk` packs (analytic-gradient L-BFGS-B in the packs' band basis); the result's `to_sequence()` is a self-refocusing gradient echo |
| `replay_lut.py` | `pgse_response_lut` — a pack family lowered to its PGSE response over a b-grid; `best_discriminating_pgse`, `discriminability_matrix` |
| `replay_codesign.py` | `codesign_waveform_and_b1` — the discriminating gradient and the robust refocusing pulse as one pipeline |
| `certify.py` | `DeliverableSet` / `deliverable_set` (a scanner class's deliverable waveforms, slew included), `certify`, `certify_pools`, `sup_replay_error`, `BandWalk` — Eq. (4) on a pack's stored bands over a `DeliverableSet`; a pack's physical `Envelope` is dmipy-replay's |
| `constraints.py` | `waveform_problem` / `WaveformProblem` (the deliverable-waveform set as an SLSQP problem); a scanner's limits are dmipy-replay's `ScannerLimits` |

## Tests

```bash
pytest -q                                   # NOW / timing / PGSTE (NumPy+SciPy only)
pytest -q tests/test_pulseq_export.py       # Pulseq round-trip (needs [pulseq]; skips otherwise)
```

Correctness is defined by the suite: NOW designs are feasible with machine-precision constraint
residuals; LTE reaches higher b than STE; `spectral_freq` drives `spectral_rms` to target; the
timing windows are asymmetric-by-derivation; the assembled `.seq` encodes the designed b-tensor.

The test packs are walked for an `Envelope` (`dmipy_sim.walk(..., envelope=)` has no default): a scanner class's
(`dmipy_replay.envelope_of`) or one stated field by field. A pack states the envelope of its walk, its band narrowed
to the band it stores.
