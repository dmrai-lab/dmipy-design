# dmipy-design

**Hardware-constrained diffusion-MRI gradient-waveform design** — part of the
[dmipy](https://github.com/dmrai-lab/dmipy) ecosystem (see [dmipy-sim](https://github.com/dmrai-lab/dmipy-sim)
for the forward Monte-Carlo engine and [dmipy-fit](https://github.com/dmrai-lab/dmipy-fit) for the
analytical inverse).

Design deliverable diffusion gradient waveforms under real scanner limits, in the
**instant-pulse** approximation (ideal hard RF). Given a b-tensor shape, a target echo time, and a
scanner's hardware limits, it returns the constraint-optimal gradient and can export it to a
scanner-runnable Pulseq `.seq`.

## What's here

- **NOW — the design oracle** (`design_waveform_now`). A NumPy + SciPy port of the NOW recipe
  (Sjölund et al. 2015; [jsjol/NOW](https://github.com/jsjol/NOW)): maximise `b = gᵀQg` with
  active-set SQP, constraints expressed exactly (per-axis slew and amplitude, refocus `q(TE)=0`,
  moments M1/M2, b-tensor **shape**, Maxwell, OGSE spectral, **PNS (SAFE model)**, heat `∫g²`),
  analytic objective + constraint Jacobians. One solver, all shapes — **LTE / PTE / STE**, and
  **OGSE** via a spectral-frequency constraint.
- **PGSTE** (`design_stimulated_echo`). Stimulated-echo diffusion encoding through the same NOW
  core: matched transverse periods `τ₁ = τ₃` around a long, **T1-limited** mixing time TM.
- **Timing & asymmetric windows** (`SequenceTiming`). The physical encoding-window budget. The
  pre/post-180 window **asymmetry is a derived consequence** of the scanner timing (lead-in ≠
  readout-pre-echo, partial Fourier), never a free knob; `symmetric=True` gives the conventional
  (dead-timed) waveform for comparison.
- **Pulseq I/O** (`dmipy_design.pulseq_export`). Export a design to a scanner-runnable spin-echo
  `.seq` on real vendor limits, and run the offline acceptance checks (timing, realized
  Gmax/slew, b-tensor round-trip, PNS via the SAFE model).
- **Scanner limits are data, not numbers here.** Every designer takes `limits=` -- dmipy-replay's cited
  `ScannerLimits` (`ScannerLimits.of("siemens_prisma")`, a certificate class, or an explicit `(G_max, slew)`
  envelope); the SAFE PNS *solver* lives in NOW, the coefficients it reads come with the limits. What a
  designer produces is dmipy-replay's acquisition object: `design.to_sequence()` is a `ScannerSequence` built
  to its timing budget, the thing dmipy-sim simulates, replays and exports.

**Scope (instant-pulse):** RF pulses are ideal and instantaneous. Finite-RF-pulse optimization
and CRLB/Fisher-information experiment design are **not** part of this package.

## Install

```bash
pip install dmipy-design                 # NOW + timing + PGSTE (NumPy/SciPy + dmipy-replay, the object, + dmipy-sim)
pip install "dmipy-design[pulseq]"       # + scanner-runnable .seq export (pypulseq)
```

## Quickstart

```python
from dmipy_design import design_waveform_now, ScannerLimits, SequenceTiming

# a real timing budget from a readout (partial Fourier shortens the post-180 window)
timing = SequenceTiming.from_readout(t_excite=2e-3, t_refocus=6e-3,
                                     readout_duration=30e-3, partial_fourier=0.75)
prisma = ScannerLimits.of("siemens_prisma")          # 80 mT/m, 200 T/m/s, cited

# max-b LTE waveform under Prisma limits; 161 points put TE on the scanner's 10 us gradient raster. By default it also
# compensates velocity and acceleration, which costs b-value: here 1.06 ms/um^2 with both, 2.00 with velocity alone
# (null_M2=False) and 10.07 with neither (null_M1=False too)
d = design_waveform_now(b_delta=1.0, limits=prisma, TE=0.08, n_t=161, timing=timing)
print(d.b_value, d.feasible, d.max_slew, d.refocus_residual)
seq = d.to_sequence()                                # dmipy-replay's ScannerSequence: simulate / replay / export it

# STE (isotropic) and an OGSE-like waveform at ~80 Hz
ste  = design_waveform_now(b_delta=0.0, limits=prisma, TE=0.08)
ogse = design_waveform_now(b_delta=1.0, limits=prisma, TE=0.08, spectral_freq=80.0)

# PGSTE with a long mixing time
from dmipy_design import design_stimulated_echo
pgste = design_stimulated_echo(b_delta=1.0, limits=prisma, TM=50e-3, TE=0.12)
```

### Two modes: max-b at a fixed TE, or min-TE for a target b (SNR-optimal)

`design_waveform_now` maximises b at a **fixed TE**. The mirror image — given a *required*
b-value, find the **shortest TE** that still reaches it — is the SNR-optimal design (shorter TE
⇒ less T2 decay before the echo). Because achievable b is monotonic in TE, `min_te_for_b`
bisects TE around the same max-b primitive:

```python
from dmipy_design import min_te_for_b, SequenceTiming

timing = SequenceTiming(t_excite=3e-3, t_refocus=6e-3, t_readout_pre_echo=14e-3)
design, te = min_te_for_b(b_target=1e9, b_delta=1.0, limits=prisma, timing=timing)  # 1000 s/mm²
print(f"shortest TE = {te*1e3:.1f} ms, b = {design.b_value:.2e}")
```

Export the first design above to a scanner-runnable `.seq` (needs `[pulseq]`):

```python
from dmipy_design.pulseq_export import design_to_pulseq, pulseq_delivery_report
seq = design_to_pulseq(d, scanner="siemens_prisma", filename="design.seq")
print(pulseq_delivery_report(d, seq, scanner="siemens_prisma"))
```

## Tests

```bash
pip install -e ".[dev]"
pytest -q                        # NOW / timing / PGSTE (NumPy+SciPy)
pip install -e ".[pulseq,dev]"
pytest -q tests/test_pulseq_export.py   # the Pulseq round-trip
```

## License

Dual-licensed: **GNU AGPL-3.0** ([LICENSE](LICENSE)) for open-source use, or a **commercial license** for proprietary use; see [LICENSING.md](LICENSING.md) (commercial: rutger.fick@dmrai-lab.org).
