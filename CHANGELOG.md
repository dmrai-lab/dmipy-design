# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

What a user must change:

- **`DEFAULT_TIMING` starts the sequence half an excitation before its centre** (`t_prep = t_excite / 2`, derived from the
  budget). dmipy-replay now counts the echo time from the centre of the excitation and refuses a finite 90 that begins
  before the sequence (`rf_pulse_starts_before_sequence`); with `t_prep = 0` a designed sequence could not be played by its
  Bloch replay. The design grid (`NowDesign.G`, the masks, the pulse indices) still starts at the excitation; the
  budget is handed to the reader's builder once, which places the sequence. `NowDesign.to_sequence().G` therefore
  carries leading preparation samples: read the designed waveform from `design.G` (or `design.effective_G()`, which has the
  designed length), not from the first samples of `to_sequence().G`. A budget you pass yourself keeps its own `t_prep`
  (dmipy-replay's own default is 0).
- **`RfPulseDesign.flip_deg` (180) is stated by the design.** dmipy-replay calibrates a phase-varying pulse to its stated
  flip and no longer accepts one without it. `to_b1pulse()` passes `flip_deg`, and `to_rf_event(t_s)` needs no flip argument.
  The event's `flip_deg` is 180 (it was the integrated nutation of the envelope, well above 180 for an adiabatic passage).
- **A walk made with the same seed is another walk** in dmipy-sim 4 (a placement seed is a typed draw). A test or a
  certificate that fixed a seed and a threshold can move; `certify` reads whatever walk it is given.

## [3.0.0] - 2026-11-02

dmipy-design designs deliverable diffusion-MRI acquisitions under real scanner limits.

- **Gradient waveforms.** `design_waveform_now` maximises b for any b-tensor shape (LTE, PTE, STE, OGSE) under slew,
  amplitude, moment, Maxwell, spectral, PNS (SAFE) and heat constraints; `min_te_for_b` finds the shortest TE for a
  required b; `design_stimulated_echo` designs PGSTE encoding around a T1-limited mixing time.
- **Refocusing RF.** `design_refocusing_rf` designs a B1-robust, peak-B1 and SAR-bounded 180 degree envelope over a
  transmit-inhomogeneity by off-resonance ensemble, from a built-in or a given warm start.
- **Through the substrate.** Replay packs are the model of the tissue: `design_discriminating_waveform` finds the
  deliverable gradient that separates two substrates, `pgse_response_lut` answers the PGSE case as a table lookup, and
  `codesign_waveform_and_b1` designs the gradient and the refocusing pulse together.
- **Certificates.** `certify` states the replay band K of a pack as a bandwidth, certified over a `DeliverableSet`: the
  waveforms a scanner class can play. `deliverable_set(model)` builds it from the cited catalogue, or from explicit
  `G_max` and `slew_rate_max`; a parameter that takes one is named `deliverable`. It is the set the designers
  optimise inside, and distinct from a pack's `Envelope` (dmipy-replay), which states what the pack is certified for.
  `ReplayEnvelope` and `replay_envelope` are refused by name with the new spelling.
- **Limits and output.** Every designer takes `limits=` (dmipy-replay's cited `ScannerLimits`, a catalogue name, or an
  explicit `(G_max, slew)` pair) and returns a `ScannerSequence` built to its timing budget; Pulseq export writes a
  scanner-runnable `.seq`.
- **The constants are dmipy-analytic's.** The proton gyromagnetic ratio (`GAMMA`, `GAMMA_BAR`) that the designers, the
  certificate and the Pulseq export read is [dmipy-analytic](https://github.com/dmrai-lab/dmipy-analytic)'s; dmipy-design holds no closed forms.
- **Pairs with** dmipy-replay `>=0.2,<0.3`, dmipy-analytic `>=3,<4` and dmipy-sim `>=3,<4`; the `interop` extra adds dmipy-fit `>=3,<4` for the
  design-simulate-fit tests, the `pulseq` extra pypulseq `>=1.4`. Python >= 3.10, NumPy >= 2.0, SciPy >= 1.11.
- **Licence** AGPL-3.0-only or commercial.
