# Changelog

All notable changes are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Upgrading from 3.0.0

Install the new set together: dmipy-design **4.0** pairs with dmipy-replay **0.4** (`>=0.4,<0.5`),
dmipy-sim **4.0** (`>=4,<5`) and dmipy-analytic **3**; the `interop` extra takes dmipy-fit **4.0**
(`>=4,<5`), and the umbrella is dmipy **4.0**. The 3.0 pins (`dmipy-replay>=0.2,<0.3`, `dmipy-sim>=3,<4`,
`dmipy-fit>=3,<4`) do not resolve beside the new releases. Two changes reach every design: the echo time
now counts from the centre of the excitation, so the default budget leaves half an excitation of
preparation before it, and a designed refocusing pulse states the flip it was designed for. Read
**What stops a script** first, then **Numbers that change without an error**; the dmipy-replay 0.4,
dmipy-sim 4.0 and dmipy-fit 4.0 logs list their own changes.

### What stops a script

- `flip_deg is required for a phase-varying B1Pulse` (or `flip_deg is required for a phase-varying composite
  pulse`) — dmipy-replay 0.4 calibrates a phase-varying pulse to its stated flip and refuses one without it.
  A pulse built by hand from a designed envelope, or a composite such as 90ₓ–180ᵧ–90ₓ, must state it
  (e.g. `flip_deg=180`). `RfPulseDesign.to_b1pulse()` and `to_rf_event()` now pass the design's own
  `flip_deg`, so a designed pulse needs nothing extra; design 3.0's `to_rf_event` raises this error on
  dmipy-replay 0.4 (measured: `ValueError: flip_deg is required for a phase-varying B1Pulse`).
- `rf_pulse_starts_before_sequence` — dmipy-replay 0.4 counts the echo time from the centre of the
  excitation and refuses a finite pulse that begins before the sequence start. A designed sequence whose
  budget leaves `t_prep` below half the excitation cannot be played by its Bloch replay. The new
  `DEFAULT_TIMING` derives `t_prep = t_excite / 2` (1.5 ms for the default 3 ms 90), so the 90 begins
  exactly at the sequence start (measured on the budget's own RF schedule: the 90 centred at 1.5 ms with
  its 3 ms duration starts at 0.0 ms; with `t_prep = 0` it starts at −1.5 ms). A budget you pass yourself
  keeps its own `t_prep` (the reader's default is 0) — give it at least half the excitation.
- The 3.0 pins do not resolve beside the new releases — install the set named above.

### Numbers that change without an error

The design grid (`NowDesign.G`, the masks, the pulse indices) still starts at the excitation centre; what
moves is its placement on the sequence clock and, for a budget that states a preparation, the windows the
preparation used to eat twice. Use the same budget and settings when checking the effect of this upgrade.

| What you do | Direction and size in an example | Why the new result is right | How to get the old value |
| --- | --- | --- | --- |
| Read the designed waveform from `NowDesign.to_sequence().G` | With the default budget the sequence grid now leads the design by the preparation (`t_prep` = 1.5 ms, measured): the designed waveform is the TAIL of `to_sequence().G`, and `seq.rf.refocus_time` reads `t_prep + TE/2` on the sequence clock where 3.0.0 read `TE/2` (30 ms → 31.5 ms at TE = 60 ms; the two placements are the old and new tests' records, run at TE = 80 ms, n_t = 72, n_restarts = 2, seed = 0 under `ScannerLimits.of("siemens_prisma")`). The echo time itself is unchanged — it counts from the excitation centre in both. | The budget is handed to the reader's builder once, which places the whole sequence including its preparation; the design grid never included it. | Read `design.G`, or `design.effective_G()`, which returns the designed length (the last `len(design.G)` samples of the sequence grid). |
| Design to your own budget that states a preparation (`t_prep` > 0) | Stimulated echo, TM = 20 ms, TE = 60 ms, n_t = 161 (dt = 0.375 ms), budget t_excite = 3 ms, t_refocus = 6 ms, t_readout_pre_echo = 2 ms, t_prep = 2 ms (measured, old and new code on the same stack): each transverse encoding period τ grows 13.5 → 15.5 ms (+2 ms = t_prep), the first encoding sample moves 5.25 → 3.0 ms and the mask covers 72 → 83 samples; the store and recall samples are unchanged (53, 107). Spin-echo mask, same grid, budget t_readout_pre_echo = 14 ms, t_prep = 2 ms: the pre-180 window's first on-sample moves 5.25 → 3.375 ms and holds 58 → 63 samples (computed with the preparation neutralised, which is the new code's excitation-relative reading; the test suite asserts the mask is invariant to `t_prep`). With the default budget nothing moves (measured: identical masks). | The grid starts at the excitation centre, so a preparation stated in the budget must not also shorten the encoding windows; it places the sequence once, in the reader's builder. | State the budget with `t_prep = 0` (the old code read the same windows then), or keep 3.0.0 for a design made to a budget that stated a preparation. |
| Schedule the designed refocusing pulse (`to_rf_event(t_s)`, `to_b1pulse()`) | The event's `flip_deg` is the design's stated 180 where 3.0.0 read the envelope's integrated nutation. Measured (design_refocusing_rf, rf_duration = 6 ms, dt = 100 µs, B1_max = 19 µT, n_b1 = 5, n_off_resonance = 5, n_mu = 10, refine = False; the design itself is unchanged — peak B1 18.92 µT, refocusing efficiency 0.9877 on both stacks): **506.28° → 180°**. | An adiabatic passage's integrated nutation is far above the flip it plays; the reader now calibrates a phase-varying pulse to its stated flip, and the design states the flip it was scored by (how fully it inverts +z). | Read the envelope's `total_nutation_deg` (506.28° in the example) where you consumed the old event flip; the played pulse is unchanged. |
| Certify a walk made with a fixed seed | Stored record (the test suite's certificate test: `certify(bw, e, eps=2e-2, K_grid=(2, 3, 4, 6, 8, 12, 16, 24, 32), steps=200, restarts=32)` on 600-walker free walks, seed = 5): with dmipy-sim 4 the certified bandwidth is 187.5 Hz for the T walk against 250 Hz for the 2T walk (ratio 1.33, one K-grid step); with dmipy-sim 3's draw of the same seed the long walk's sup at K = 16 is 0.0206 against eps = 0.02, so f_c is 375 Hz (ratio 2.0, two steps). | A placement seed is a typed draw in dmipy-sim 4, so the same seed can give another walk (see the dmipy-sim 4.0 log); a certificate that fixed a seed and a threshold can move across it. `certify` reads whatever walk it is given. | Keep the old walk (re-walk with the old simulator; a pack is never converted), or keep the 3.0 stack. |

### Added

- `RfPulseDesign.flip_deg` — the flip the design states (default 180: every pulse this module makes is
  scored by how fully it inverts +z). `to_b1pulse()` passes it and `to_rf_event(t_s)` schedules it, so a
  designed pulse drops into dmipy-replay 0.4's Bloch forward and slice profile with no extra argument.
- `DEFAULT_TIMING` derives its preparation from its own excitation (`t_prep = t_excite / 2`), so the
  finite 90 begins at the sequence start and the reader's Bloch replay accepts a default-budget design.
- `null_M1` and `null_M2` stand in the signatures of `design_waveform_now`, `design_stimulated_echo` and `min_te_for_b`,
  with what they cost in b-value in the documentation. The defaults are unchanged (both on).

### Fixed

- `NowDesign.effective_G()` returns the designed waveform — the last `len(design.G)` samples of the
  sequence grid. With the preparation leading the grid, the old first-sample read would have returned
  preparation zeros (the test suite asserts the designed length and the tail equality).
- The encoding masks read a budget on the excitation's clock: a stated preparation no longer shortens the
  encoding windows twice, and `stimulated_echo_mask`'s lead is the excitation rather than `t_lead`.

### Internal

- CI installs each dependency from the commit on its main that the revision was tested against (pinned
  refs), verifies the installed Git pins, and fails a required suite that collects or passes no test; the
  shared quality floor (pinned ruff and mypy, the coverage action) and test-duration reporting joined CI,
  and the bandwidth-invariance certificate test is marked `bandwidth_invariance` for scheduled CI.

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
