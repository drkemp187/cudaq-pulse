# Changelog

All notable changes to cudaq-pulse are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
the [versioning policy](CONTRIBUTING.md#versioning-and-stability): while the
major version is 0, a minor release may break the API.

Each GitHub release takes its notes from the section for its version, so
every change worth telling users about goes in the top section, the next
release's `## [X.Y.Z] - Unreleased`, in the pull request that makes it.

## [0.1.1] - Unreleased

### Added

- **A simulation scaling benchmark, `benchmarks/simulation/simulate_scaling.py`.**
  It times `pulse.simulate` on the CPU backend against the number of qudits,
  the levels per qudit, the program's rounds and the shots, at one pinned
  integration step, and prints a table per sweep or one JSON object with
  `--json`. A change that makes a simulation slower is now measurable;
  nothing is gated (#870).
- **Kernel ops for the derivative, complex factors and acquisitions, and
  operators on waveforms.** `derivative(w)`, `probe(readout_line, w)` and
  `acquire(probe, offset, weights, levels)` trace to `pulse.derivative`,
  `pulse.probe` and `pulse.acquire`; `wf_scale` takes a complex factor (a
  complex number, a float argument or arithmetic of both), lowered to
  `complex.create` and `pulse.scale`. `+`, `-`, `*`, `/` and unary `-` on
  waveforms are the waveform functions, so a DRAG pulse of any shape is
  `amp * w + 1j * beta * derivative(w)`. `acquire` takes its weights as one
  complex waveform or a pair `(weights_i, weights_q)`, and returns the
  measurement result. A kernel and the same program written as an MLIR
  definition compile to the same bytes. A derivative of a waveform without
  an exact one, or an acquisition of a probe an `if` chose, is a
  `CompilationError`. Example: `examples/33_drag_and_custom_readout.py`.
- **`pulse.probe` and `pulse.acquire`: acquisition windows anchored to a
  probe, with weights and a linear discriminator.** `pulse.probe` plays a
  probe pulse on a readout line and gives a `!pulse.probe`;
  `pulse.acquire %probe, %offset, %weights, levels(...)` makes a
  measurement over a window `offset` cycles from the probe's start (a
  negative offset starts it before the probe) as long as its weights,
  discriminated by one row `(a, b, c)` of numbers per level (the level is
  the row with the largest `a I + b Q + c`; a threshold `t` on `I` is
  `(0, 0, t)` and `(1, 0, 0)`). A window sits on no line, so windows may
  overlap one another, the probe and what the line plays next. The
  measurement completes at the window's end: scheduling holds a
  conditioned op past it and the feedback latency, keeps a probe late
  enough that its windows start at or after cycle 0, and `pulse-verify`
  refuses a window before it. A window's start and length are when the
  acquisition records, not instructions of the line: they need not fall
  on the line's timesteps. Every pass that knew `pulse.readout` makes a
  measurement knows both, through the `MeasurementProducer` op interface.
  The simulator measures at the window's end, ideally. A shot lasts past
  the last window by the new `Controller.acquisition_stop_dead_cycles`
  (default 0). `export_to_controller` refuses a program that acquires; a
  backend reads it with the new `ScheduledKernel.detail()`, typed records
  of every pulse, wait and tone change, with each window's weights and
  levels. A controller that states `detectors` refuses such a program for
  now: the checks do not count a window's detector lease yet.
- **An Example for `classical.random_index`.** Its docstring shows a kernel
  that drives a qudit when the index is 1, simulates it, and prints the two
  branches, each with probability 1/2, and the value each drew; with
  `shots_count=`, each shot draws one value instead. A test runs the Example
  as written (#896).
- **Waveform values: `load(values=)` and `rebind` take a list of floats for
  a `!pulse.waveform` value argument.** One sample per cycle, put in as
  `pulse.custom_samples`; a definition and a call take waveforms beside
  f64 and i64. A rebind with a list of the same length is a rebind, not a
  load; another length sets a length.
- **`pulse.derivative`: the exact time derivative of a waveform, and
  complex factors in Pulse MLIR.** `pulse.derivative %w` is d/dt, per
  cycle, of a square, Gaussian, flat-topped Gaussian, raised cosine or tanh
  ramp, or of sums, differences, multiples and negations of those; the
  verifier refuses samples, products, `pulse.drag` and a second
  derivative. The `complex` dialect is registered (loaded only by a module
  that uses it), so `complex.create %re, %im` makes `pulse.scale`'s complex
  factor from named values, and a definition writes a DRAG pulse of any
  shape, `w + i beta dw/dt`, as three ops. The simulator plays both
  exactly (a complex factor is two linear terms, a derivative its shape's
  own derivative); the controller export writes a `derivative` node over
  its waveform, and a complex factor as the `mul` of the waveform and a
  `square` of the factor (no new key).
- **Export and document `CallRecord` on `cudaq_pulse.runtime.simulate`.**
  `CallRecord` (the entries of `Branch.calls`) is now exported from
  `cudaq_pulse.runtime.simulate` and documented on the Simulation API page
  with descriptions for every field (`function`, `compiled_name`,
  `start_ns`, `inputs`, `answer`, and `in_time`).
- **`sample_waveform(node, n, samples_per_cycle, at=...)`: where in its
  period each sample is taken.** `at` is a fraction of the sample period,
  0 (the period's start, as before and the default) to below 1; a backend
  whose instrument samples at the middle of each period passes 0.5. A
  `pulse.cosine` sampled at `at=0.5` is IQM's CosineRiseFall pulse (rise =
  width / 2) to 3e-16, and its `pulse.derivative`, times n / pi, IQM's
  CosineRiseFallDerivative.

- **`CatModel` and the shipped cat-qubit system `cat_chain:N`.**
  `quantum_systems.cat.CatModel(cats={storage: buffer}, photons=...)`
  makes each coupling between a storage and its buffer the two-photon
  exchange `g2 (a^2 b^dagger + h.c.)` (`two_photon_exchange`), its
  `control` the pump on the pair's coupling line, and builds the code
  states: `result.code_state(storage)` gives the cat in `|+alpha>` and
  `|-alpha>`, `alpha = sqrt(photons)`. A register of at most `dense_up_to`
  levels in all (512 by default) is simulated as a density matrix, a larger
  one by trajectories. `buffer="eliminated"` leaves each buffer out of the
  simulation and gives its storage the one jump operator `sqrt(2 Gamma) B`
  and the Hamiltonian `(F^dagger B + B^dagger F) / 2` the buffer makes,
  `B = -i sum_w F_w / (Gamma + i w)`, `F_w` the pump's and the drive's
  parts that raise the buffer as it sees them turning (following the
  storage's and the buffer's tones) and Gamma its coherence decay rate,
  read from the same program at every step. It refuses a pump past
  `4 g2^2 / kappa_b^2 = 0.25`, a cat held at a storage tone moved by more
  than 0.05 Gamma, and a dephasing buffer off its resonance, and simulates a density matrix of at most
  `dense_up_to` levels without the buffers, on the CPU, stretches of
  constant pulses exactly and the rest by RK4 (at most a `dt_ns` given);
  no measurements, shots, classical calls or other integrators. A system file holds
  the model as `{"kind": "cat", "cats", "photons", "levels",
  "dense_up_to", "buffer"}` and a storage-buffer coupling as a plain
  coupling, its pump under `"controls"`, in format `cudaq-pulse.system/1`;
  a reader before this release refuses the kind by name. `cat_chain:N` is
  N cats and N - 1 transmon ancillas, each shifted by its two neighbours'
  storages to read their joint parity, with illustrative values of the
  order the public literature reports; its page,
  `docs/targets/cat_qubits/cat_chain.rst`, prints every number from the
  system, and `examples/cat/stabilized_cat.py` holds a cat on it. The
  module loads when a cat is first used: systems and files without cats
  are unchanged. A program with a coupling line, simulated, is checked once
  more for a model that keeps itself on its result, and the simulator gives
  back its kept modules of such programs at exit. A program that reaches
  a storage but not its buffer simulates the storage alone: the exchange
  has strength 0, and no line of the program reaches both its qudits, so
  it is off.

- **Examples in the `SimulationResult` and `Branch.answers` docstrings.**
  `SimulationResult.level_populations`, `SimulationResult.level_population`,
  `SimulationResult.postselect`, and `Branch.answers` now include runnable
  `Example::` blocks on the Simulation API page.
- **An idle fill may drive the coupling line of its qudit.** The fill of
  `pulse.IdleReplacement` may drive a coupling line that reaches its own
  qudit, at the line's tone (`tone=line.tone`), on the terms of a fill
  that drives another qudit's drive line: the line, and so each qudit it
  reaches, idles over the whole window, or the window is left alone and
  says why. A cat's storage keeps its pump on this way while it waits,
  with a drive of its buffer: `quantum_systems.cat.pump_fill(system,
  pump=1.0)` is that fill, its buffer drive matched to the exchange the
  pump adds (the coupling's control at `pump` less its value at 0) and to
  the buffer's drive scale, from the system's values, so that the cat stays at the model's `photons`. A fill
  that fetches another coupling line, or drives one at baseband, is a
  `CompilationError` that says so, and so is a fill that reads out and
  fetches any coupling line.

- **Each tone change in the walk's tree carries its amount.** A change of a
  tone's phase or frequency (`shift_phase`, `set_phase`, `shift_frequency`,
  `set_frequency`) in the tree a backend walks
  (`backends._program_tree`) has a 9th element: what it shifts the tone by
  or sets it to, in rad for a phase and in Hz for a frequency, with the
  call's values bound, also where the kernel computes the amount from them.
  It is None where the amount is known only when the program runs:
  computed from a readout or an answer, or carried from one round of a loop
  kept rolled to the next; and, in a function a kept call runs, where it is
  that function's argument. So a backend follows a tone's frequency from the
  tree alone, and can pad the arms of a branch on a measurement that change
  a tone. `Program.tree(values)` refuses values of another count than the
  main function's arguments it binds them to. The other nodes, the first
  eight elements of a tone change and the controller export are unchanged.
- **Unit-aware `gaussian_square` width and `Time` `sigma` error messages.**
  When `gaussian_square` width/duration or `gaussian`, `drag`, `tanh_ramp`,
  or `gaussian_square` `sigma` is given as a `Time`, compilation errors now
  name the value as written alongside its cycle count.
- **`python -m cudaq_pulse.doctor --json` prints the installation report as
  one JSON object.** It has a key for each line of the text report (version,
  Python, wheel tags, compiler, MLIR context limits, quantum systems,
  controller backends, process quantum system, kernel cache, MLIR driver, CPU
  simulation, GPU runtime, CUDA extra, GPU simulation with its error class
  and advice, result) and the exit code, and nothing else goes to standard
  output. The text and the JSON are made from the same values, and both exit
  the same way, with `--allow-no-gpu` and `--expect-no-device` too. The
  keys are listed on the Getting Started page. `--json` used to apply only to
  `--system`.
- **A concise `repr` for `EmulationResult`.** It reports shots, calls, late
  answers and wall time without expanding per-shot traces (#785).
- **Maps of a program on the Simulation page, and Examples for `simulate`,
  `simulate_map` and `KernelMap`.** A new section of
  `docs/simulation/index.rst` takes the calibrated X of
  `transmon_surface17` through `pulse.simulate_map`: its error, leakage and
  Pauli errors and how they relate, two maps composed, a map applied to a
  state, and what a map costs and refuses. `tests/test_simulation_page.py`
  runs the section and checks what it prints (#868).
- **A flux CZ for `transmon_surface17`, kept in the calibration database:
  `cudaq_pulse.quantum_systems.transmon.transmon_surface17_flux_cz()`.** It
  returns the Pulse MLIR text of one definition `@cz`: a net-zero flux pulse
  on the data qubit's coupling line and a park of the auxiliary on its own,
  each ramped up and down smoothly, both drive lines held, and a phase
  correction of each drive tone. Every amplitude, length and phase is a
  value the call passes. A quantum system has it only when given it,
  `qs.replace(mlir_definitions={"cz": transmon_surface17_flux_cz()})`, and
  the text is read only when the function is called. The example
  `examples/transmon/transmon_surface17_flux_cz.py` and the transmon tutorial
  "A Flux CZ in the Calibration Database" call it by name on X2 and D4 from a
  shot loaded with `pulse.load`, with values named `X2__D4.cz.<name>`, set
  its phase corrections, and assert its error as a CZ from
  `pulse.simulate_map`: below 1e-3 without the qubits' decay, and what the
  qubits' coherence leaves with it. `rebind` gives it new values or lengths.
  The transmon target page lists the lines a kernel takes, the flux line as
  a coupling line among them. The system's calibrated `FluxCZ` is unchanged.

- **Staggered idle replacement: `pulse.IdleReplacement(fill, stagger=True)`.**
  Coupled qudits get different colours, and each window's fill is traced as
  `fill(qudit, window, colour)`, so one compile gives neighbouring qudits
  different fills: orthogonal Walsh flip trains keep none of the ZZ between
  two coupled qudits whose windows coincide, or one flip train offset by
  colour keeps a part of it. `stagger=True` colours each qudit;
  `stagger=[(a, b), (c, d)]` gives each group one colour (its qudits flip
  alike). The colours come from the quantum system's couplings and
  `residual_zz` entries, weighted by each pair's ZZ rate, E11 - E10 - E01 +
  E00 of the pair's own Hamiltonian (three levels each under the exchange,
  eleven and twelve under a coupling's own `operator=`, kept when the two
  agree, read again when the matrix that operator gives at twelve levels
  changes, and a compiled program recoloured at its next `lower`); a pair
  under a millihertz is not coloured apart, one of unknown rate (a coupling
  with `strength_hz=None`) weighs as the largest known, and with no rate
  known every pair weighs alike. A ZZ mediated by a coupler or bus listed
  as a qudit of its own belongs in `residual_zz`. Only the qudits whose
  lines the program uses (those with idle windows) and the rule may fill
  are coloured, ties going to the more coupled qudit, then the first. Each
  window's `result` names its colour: `"filled by walsh(), colour 1 of
  2"`, and a fill with fewer patterns than colours fails with an error
  naming the colour and the count. A staggered fill takes three
  parameters, is centred (`align` other than `"center"` is an
  `InvalidValueError`), and the rule's equality, hash, repr and pickle
  carry the stagger.
- **The launcher's `--help` lists the registered quantum systems.**
  `python -m cudaq_pulse --help` ends with the names
  `available_quantum_systems()` returns, so a quantum system a plugin
  registers is there too, and with one example of a name that takes an
  argument (`transmon_lattice:4`, `atom_array:16`). A name no longer has to
  be found by giving a wrong one first (#893).
- **Idle fills that read out, and fills over several qudits.** A fill of
  `compiled.replace_idle(rule)` may now read its qudit out, `sync` its lines,
  wait on its readout line and branch on what it read (an active reset is a
  fill), where the kernel holds the qudit's readout line, and may send
  requests to classical functions. It may also drive, read out and wait on
  the lines other qudits have in the kernel, between a `sync` of its own
  drive line with them and a last one, so that one qudit's window holds a
  round over a patch (a syndrome extraction while a decoder answer is
  pending). A fill's readout is a readout of the program: results list it
  with the kernel's in the order readouts end, so a kernel readout after a
  filled window is one column later; `result.returned` is unchanged.
  Compiling reads such a fill's length from the schedule and checks that
  every operation of the kernel keeps its time, that the fill lies in its
  window, that its requests are sent there on their links, and that the
  kernel's calls are sent, due and answered as before; a window where that
  does not hold is left alone and says why, as is one where the schedule
  makes the fill longer than its window. Above 64 pairs, the check that no
  written pulse plays while its qudit is busy asks only the pairs that can
  meet, for every fill. A fill that only drives and waits, whatever names its
  code uses, compiles to the same program as before: a window next to an
  arm of a branch is left alone for it, as it was. Whether a fill reads out
  there is found by tracing it alone into such a window it could fill; the
  answer is kept by the fill, the qudit, the window's length (where the
  fill's code reads it), the colour, the alignment and the quantum system,
  and is asked again once what that trace read changes, as a compiled
  kernel's guard sees it (a global, a closure, an item or attribute it
  read; a trace that called a function whose result can change is never
  kept).
- **Several idle-replacement rules at once: `compiled.replace_idle(rule_a,
  rule_b)`.** Rules that each name their own qudits (`qudits=[...]`, no
  qudit in two) fill one program: the windows are found once, each qudit's
  are filled as its own rule says (threshold, fill, alignment, leading and
  trailing), and the filled program is checked once. A rule without a fill
  and a staggered rule are given alone.
- **A scheduled program can be weakly referenced.** `ScheduledKernel`
  and the programs that `lower`, `bind`, `rebind` and `load` give can be
  weakly referenced (`weakref.ref`), so what a backend keeps of a program
  (a cache of what it emitted) goes when the program goes. The copies the package makes of a
  program (pickling, a drifting system's view, a loaded program's values)
  have weak references of their own. A program is 16 bytes larger.
- **Example: a surface-code memory experiment as three pulse gadgets.**
  `examples/transmon/transmon_surface17_memory_gadgets.py` writes
  `prepare_zero`, `syndrome_extraction` and `measure_z_with_syndrome` as
  pulse kernels on `transmon_surface17`, each gate kind described once and
  given each qudit's pulses by a calibration argument, and chains them into
  a distance-3 memory experiment whose number of rounds (two or more) is an
  argument of the kernel.
- **A device's gates written as kernels.** `QuantumSystem.replace(
  mlir_definitions=...)` takes a `@pulse.kernel` wherever it takes a
  definition's text: `qs.replace(mlir_definitions={"x": x, "mz": mz})`. The
  kernel's `float` parameters are the definition's values and its `Qudit`
  parameters the qudits it acts on, in order; it is scheduled as it
  compiles on the quantum system, and the measurements it returns, if any,
  are the definition's results. The system keeps the kernel's Pulse MLIR
  text, the function named after the gate, which `mlir_definitions` gives
  and the system file holds as any other definition, and a shot that calls
  it loads as one that calls the same gate written as text. A kernel that
  is not a definition (a parameter neither `float` nor `Qudit`, a float it
  needs while it traces, a return other than measurements, a loop it keeps)
  is a problem at `calibrations.definitions.<name>`, listed with the
  others. A gate that gets coupling lines is written as text for now: a
  kernel that gets a coupling line and takes its qudits as `Qudit`
  parameters does not compile yet, and is a problem at its path. The file
  format and its keys are unchanged.
- **A shipped neutral-atom system, `atom_array:N`.**
  `pulse.quantum_system("atom_array:16")` (or `"atom_array:16:grid"`, and
  `cudaq_pulse.quantum_systems.neutral_atom.atom_array(16)`) is an array of
  atoms 5 um apart under `NeutralAtomModel`, each with a 2 MHz Rabi rate at
  amplitude 1, a `FluorescenceReadout`, a Rydberg lifetime of 150 us and a
  ground-Rydberg T2* of 4 us. The values are illustrative, of the order the
  public literature reports, as its `attribution` says. It ships no control
  system. Its page is `docs/targets/neutral_atoms/atom_array.rst`. The
  neutral-atom module is loaded only when the name is looked up.
- **A system file holds atoms.** `as_dict()` writes a `NeutralAtomModel`
  as `{"kind": "neutral_atom", "c6_hz_um6": ...}` and a `FluorescenceReadout` as `{"kind": "fluorescence", "error_1to0":
  ..., "error_0to1": ...}`, the keywords each is made with, and
  `QuantumSystem.from_dict` and `load` read them back equal, with the same
  fingerprint. The format stays `cudaq-pulse.system/1`: a cudaq-pulse
  before this one refuses either kind by name. A file without atoms loads
  none of the neutral-atom module.
- **Coupling lines in calibration definitions.** A definition in a system
  file's `"calibrations"` block may get coupling lines
  (`pulse.get_coupling_line` of one or more of its qudits) and drive them at
  baseband (`pulse.drive_baseband`), so a gate made by a flux pulse is one
  definition: a CZ that drives a coupler and one qudit's own tuning, turns
  both drive tones and holds both drive lines, every number a value. The
  callee takes each coupling line after every qudit's lines, in the order the
  definition gets them, and states which qudits each reaches
  (`pulse.coupling_qudits`); a call that hands it the coupling line of other
  qudits is refused, naming both. `pulse.load(..., schedule=)` places calls
  in a program that holds a coupling line, a call that takes coupling lines
  included, as it places any call: by the function's use of each line, with
  each coupling line's delay and timestep, and a pulse on one takes no lane
  under resource limits. `rebind` gives such a program new values and
  lengths, the program a fresh `load` gives. A backend that plays coupling
  lines reads each pulse on one through the walk of the scheduled program
  with its waveform and amplitude; the exports keep refusing such a program.
  A coupling line driven at a tone in a definition is refused, yet.
- **A call loaded as written runs its function timed for its numbers.**
  Without `schedule=`, a call that passes a number setting a length in the
  function it runs now runs the function timed for that number, as with
  `schedule=`, where it used to be refused (`duration_cycles is 16, but the
  operation takes 24 cycles`). A call may state its start alone
  (`<{start_cycles = 16 : i64}>`) and then lasts its function's length; one
  that states its length too must state that one, or is refused naming both.
  `rebind` of such a length loads the program again where it used to refuse
  it: every stated start is kept, and a call that runs into what follows it
  is refused. One gate definition now serves qudits whose gates differ only
  in their lengths.
- **Instructions per line, feedback routes, and programs that run back to
  back.** `Controller(max_line_instructions={"drive": 32760, "readout":
  8184})` states the instructions one line holds of a program, by its role,
  and `DriveLine(9, max_instructions=16380)` a line's own; a backend that
  writes the instructions counts them (`count_instructions(program)`, given
  what `emit` takes), else cudaq-pulse counts each line's events. A line
  past its limit is a `ControllerLimitError` that names it and, on a
  controller without loops, the instructions a round adds and the rounds
  that fit. `DriveLine(8, feedback_from=["PL-3"])` limits which readout
  lines a drive's measured branches read, and
  `Controller(max_condition_readouts=1)` the readouts one decision reads
  (nested measured `if` statements). A controller whose `Shot` states
  `programs_per_shot`, `program_gap` and `tones_across_programs` has a
  program too long for a line split into programs that each fit, run one
  after another in one shot: `ScheduledKernel.programs` and
  `program_starts`, and `summary()`'s `programs`. Each is a program of its
  own, cut by the new `pulse-program-window` pass, its tones started where
  the whole program leaves them, and cut inside a loop only where a round
  starts (`Shot(cut_at="round")`, the default; `"idle"` cuts at any idle
  cycle). With `tones_across_programs="continue"` each tone gains the phase
  of the gaps; with `"restart"` (oscillators that restart at phase 0 with
  each program) every drive moves on by the turns the frequency of its
  tone's line makes until that program starts; readouts, whose
  acquisition restarts with them, are not moved. No cut lies between two
  operations of one tone that the schedule starts out of program order, nor
  where a tone's phase depends on a measured `if`'s outcome. Without a
  fact a split needs, the program is refused, naming it. No export key changes.
- **A backend says when each readout's result is ready.** A controller
  backend may have `result_ready_cycles(program)`. Once a program is
  scheduled for a controller that names that backend (`backend=`), the
  compiler gives it the controller's part, as `emit` takes it (`/2` when
  the backend reads it, so a kept loop's readout is one event). It returns
  `{(readout event index, line index): cycle}`, the cycle on the program's
  clock from which that line may start a branch on that readout. A branch
  that starts earlier is moved to that cycle: the readout waits for that
  line alone, the program is scheduled again, and this repeats until every
  branch starts at its result. The controller's `feedback_latency_cycles`
  stays the least wait. A backend whose instrument returns some results
  later than others, such as readouts that share an acquisition trigger with
  a longer one, gives exact times this way instead of a latency that covers
  the worst case. A call scheduled again for its values or qudits is asked
  again. A program without such a backend is scheduled as before.
- **A controller holds its backend object.** `Controller(backend=...)` takes
  the backend itself, bound to what it emits for (such as a station), as
  well as an installed backend's name (a backend with no state of its own).
  Compiling asks the object the controller holds, so it answers for its own
  station; `backends.of(controller)` gives it. An object compares and
  hashes by its `name` and optional `backend_id` (by identity without one)
  and pickles with the controller; one without a `backend_id` is neither
  pickled nor written to a system file. A system file writes one with a
  `backend_id` as `{"name": ..., "id": ...}`, format
  `cudaq-pulse.system/3`, and `QuantumSystem.load(path, backends=[...])`
  (and `from_dict`) gives the object back, refusing a file that names one
  not given, at its path. An export's `limits.backend` is the backend's
  name.

- **`QuantumSystem.replace(mlir_definitions=...)`: a device's gate
  definitions built in Python.** The keyword gives a quantum system all its
  calibration definitions, each Pulse MLIR text by its name, so adding,
  replacing and removing one is a dict away:
  `qs.replace(mlir_definitions={**qs.mlir_definitions, "x": text})`. Each
  definition is checked as `QuantumSystem.load` checks a system file's
  `"calibrations"` block, against the program clock, and what that read
  would refuse is refused now, a `QuantumSystemDefinitionError` listing each
  problem at the path the file would give it (`calibrations.definitions.x`).
  Given alone, the quantum system is the same in all else, its calibration
  and registered name kept: it equals the one `QuantumSystem.from_dict`
  reads from its `as_dict()` with that block, and `as_dict()` writes the
  file (`cudaq-pulse.system/2`, as before). An empty mapping gives a system
  without the block, written as `cudaq-pulse.system/1`. With other changes,
  the definitions are checked on the variant's program clock. Given alone,
  the keyword refuses a quantum system at a drift age, which has the
  definitions of the system it drifts from: give them to that one and drift
  it. The format and its keys are unchanged.
- **`rebind` takes new lengths.** `program.rebind({"q0.flux_length": 64})`
  now gives a value that sets a length a new number, where it used to refuse
  it. The program is scheduled again, and is exactly the program a fresh
  `lower` or `load` with that number gives: the same text, schedule and
  export, under every schedule policy, with resource limits, copies, calls
  and loops kept as loops. A compiled kernel whose float value sets a wait's
  length is scheduled again with it, as `generic.bind` does. A program
  loaded with `schedule=` keeps what `load` was given. Its first length
  rebind reads the module as `load` does and keeps one parse of it, the
  length values arguments of its function; every later rebind, of it or of
  a program a rebind gave, loads a copy of that parse with the new numbers
  and does not read the module again (after a pickle, the first rebind
  reads it again). Loading itself takes no longer. A loop that states no
  period follows the new length. A program loaded without `schedule=` keeps
  the starts its writer placed, so a new length for it is still refused,
  with the reason.
- **A waveform's length is a value of a compiled kernel.** A float that
  sets the length of `square`, `gaussian`, `drag`, `cosine`, `tanh_ramp` or
  `gaussian_square` (its length and its flat top) through `+ - * /` stays a
  runtime parameter: the kernel compiles once, and a new length, from
  `lower`, `generic.bind` or `rebind({"length": 68.0})`, only schedules the
  program again, as a wait's length does. The program is the one the kernel
  with that number written in gives: the same schedule, export and
  operations, under every schedule policy, with loops kept as loops, pulses
  in the arms of an `if` on a measurement, line delays and coupling lines.
  Under a control system's limits, each call's program is checked against
  them with the call's values, as a wait's is: `lower`, `rebind` and
  `generic.bind` refuse the same calls, with the error that names the
  limit. Each call checks the length as a compile would (a whole
  number of cycles, give or take 1e-9 of a cycle, at least 1 and at most
  2**53, and gaussian_square's flat top shorter by an even number of
  cycles), and a length it refuses is an `InvalidValueError` naming the
  kernel, the waveform and the value, where it was a `CompilationError`
  from compiling again. `custom` still compiles again for each length, and
  a length that needs more than arithmetic (`length // 2`) still warns and
  compiles again, and so does every waveform length under `replace_idle`,
  which reads the program's idle windows from a schedule, and on a
  controller that spaces the updates of its buses (`space_updates`), whose
  compile spaces the schedule it makes. Before, every new length compiled
  the kernel again, with a warning.
- **What a program holds never depends on a value it is called with.** A
  float that sets an amplitude, a phase or a frequency and could fold an op
  away (a change of a tone, a scale, a square pulse) is put into the program
  after it is scheduled. Its ops, its lines and their numbers, and
  its times come from the kernel's code and its lengths only, so every call
  with the same lengths has the same schedule. Before, a call's values were
  put in first and folded: two adjacent drives whose amplitudes came out
  equal merged into one, a phase change by a value of 0 was dropped (and a
  line with nothing else on it with it, renumbering the lines after it), and
  a value of 0 could be exported as -0.0. Now those stay as written: two
  drives stay two, a change by 0 stays a change, and a zero is exported as
  0.0. Numbers written in the kernel still fold as before (two equal
  written squares still merge).
- **A call with lengths an earlier call had is not scheduled again.** A
  compiled kernel whose float values set a length (a wait's or a
  waveform's) and set other things too scheduled its module again on every
  call with new values, even when only an amplitude changed. A call is now
  scheduled with its lengths, its other values still parameters, and the
  module that gives is kept once a second call comes with those lengths,
  for the latest 64 lengths (fewer for a large program), so that a sweep
  that repeats its lengths with new amplitudes keeps one for each: a call with them and other amplitudes, phases
  or frequencies takes it unscheduled, also when two lengths take turns. Its schedule is the kept
  module's, and what needs its values (an export, its text, a simulation)
  puts them into it. `rescheduled` is now `True` for every call of a
  compiled kernel whose float values set a length and stay values, one that
  takes a kept module included (it was `False` for a call of a
  waveform-length kernel and for a call that changed only other values): what
  reads a call's program, an export or a backend, reads it with the call's
  values put in. A length the kernel is compiled for (`length // 2`,
  `custom`, `replace_idle`, `space_updates`) is no value, and a loaded
  program's call keeps `False`, as before. Such a call pickles with its
  schedule. Under a control system's limits, a call with lengths no call
  had lately is scheduled with its values and checked. When no limit reads
  the values, one within the limits makes every call with its lengths so,
  and the next ones take the kept module unchecked. Only a controller's
  clocks, op and line timings, wiring and names are known to read no
  values; any other limit it states (`max_amplitude`, `max_slew_per_ns`,
  `max_frequency_offset_hz`, of the controller or of a drive line,
  `max_frequencies_per_line`, waveform memory, `max_instructions`,
  `max_pulses`, update buses, persistent tone states, and any limit added
  later) is taken to read them, and each call is checked with its values,
  on the kept module once its lengths have come a few times. `lower`, `rebind` and `generic.bind` take one path and refuse the
  same calls.
- **A call that asap or alap place past a limit is placed by the limits.**
  Under `max_concurrent_drives` or `max_concurrent_readouts`, a call whose
  float values set a length (a wait's or a waveform's) and that asap or alap
  place past the limit was refused (`ControllerLimitError`); compiling the
  program with those lengths places it as rcp or alap_rcp do. The call is
  now placed the same way, and is that program, `options.schedule`
  included.
- **A function a call runs is timed again for another length.** A gate
  definition in a system file, or a function of a loaded module that a call
  runs, is timed at the numbers it is written with. A call that passes it
  another number for a value that sets a length (with `load(schedule=)`)
  now runs a copy of it timed for that number: each operation after that
  length starts as much later (or earlier) as the latest end of what it
  takes moved, a sync joins its lines at the latest of their ends, and the
  copy records its new length. One copy is made per function and numbers.
  Before, such a call was refused unless it passed the written number, and
  under resource limits or on a coarser grid even the written number was
  refused ("cannot determine the duration of this pulse"); it now loads.

- **Readout errors of any shape, and each shot's true levels.** A readout's
  assignment error is a matrix, `DispersiveReadout(confusion=...)`: one row
  per true level and one column per reported level, `confusion[k][r]` the
  chance that level `k` is reported `r`. Each row must be a distribution (a
  quantum system refuses one that is not, at its path), and the matrix may be
  rectangular: `[[0.98, 0.02], [0.1, 0.9], [0.25, 0.75]]` reads a third level
  with a discriminator of two outcomes. A level past the last row is reported
  as itself. Under `simulate(..., readout="model")` the state is projected on
  the true level and everything after follows the reported one, as on a
  device: a measured `if` takes the reported level's arm whatever the
  matrix's size, a classical call receives it, and `records` and `returned`
  hold it. `result.true_records` holds, row for row with `records`, the level
  each qudit was in (with `readout="ideal"` it is `records`); a seed gives
  the same rows of both. `simulate(..., readout={q: matrix})` gives qudits
  their matrices for one simulation, by index or handle, checked by name.
  A program that takes an expectation now simulates under a readout model;
  its values are those of each branch's true state. The default stays
  `readout="ideal"`.
- **How long one shot takes on the device.**
  `scheduled.shot_duration(reset=...)` gives, as a time, what one shot costs
  the device beside the program, so that a planner can budget device time:
  the program to the latest it can end (`timing.latest_end_cycles`, each wait
  known only when it runs at its highest; a wait with no highest is refused
  by name), then the reset, then the controller's own time, rounded up to its
  shot period. `reset` is 0 by default (a program that resets its qudits
  itself), a time or a number of ns, or `"relax"` with `residual=`: the wait
  after which every qudit the program uses, left wholly excited, is within
  `residual` of its thermal population p, the longest of `T1 ln((1 - p) /
  residual)` from the quantum system's T1 and thermal populations (a qudit
  that states no T1 is refused by name). A readout resonator still emptying
  when the program ends (`DispersiveReadout.depletion_ns`) counts where it
  outlasts the reset. A controller states its own part in one optional
  value, `Controller(shot=cudaq_pulse.controller.Shot(overhead=...,
  result_transfer=..., period=...))`, each a time or a number of ns: its time
  between shots, its time per readout a shot makes (each round of a loop
  counts, read without walking the rounds), and a clock its shots start on.
  Of several controllers the slowest counts, and periods that differ meet at
  their least common multiple, refused by name where that is not a whole
  number of program-clock cycles. A resonator empties after its readout's
  latest end, each round of a wait whose length is an answer before it
  counted at its highest. `as_dict()` and a system file hold the shot, as
  `"shot"`, only where it is stated; no export lists it, and a controller
  without one is made, written and exported as before.
  `print(scheduled.timing)` shows each part of a shot without a reset where a
  controller states one.

- **Qudits that move between sites.** A controller lists the lines that carry
  qudits from site to site (`Controller(move_lines=[...])`, each a
  `cudaq_pulse.controller.MoveLine` that states its own rules:
  `shortest_ns(positions, at, moving)` and `path(start, end, s)`). A kernel
  takes one with `get_move_line()` and writes `move(line, q0, q1, to=(16,
  17))`, with an optional `duration=`. The compiler follows where each qudit
  sits in the order the kernel is written, through loops (a loop stays one
  loop when each round begins where the first does) and the arms of measured
  ifs; a move shorter than its line allows is a `ControllerLimitError`. After
  scheduling it checks that nothing reaches a qudit while it is carried, that
  a site holds one qudit at a time and that one qudit's moves run as written,
  and names the `sync` that fixes a program that breaks a rule. A program that
  moves qudits compiles and is scheduled; it has no export (formats /1 and /2
  have no event for a move).
- **A drive line that reaches qudits while they move.** `DriveLine(...,
  reaches_moving=True)` says that a drive on the line reaches its qudits
  while a move line carries them, so compile takes such a drive where it
  refuses one on any other line. The line keeps every other keyword (shared,
  broadcast, the limits of its output), and a system file holds it as
  `"reaches_moving": true`. A readout line does not take it.
- **A loaded function takes its values as arguments, and a program is
  rebound by name.** `pulse.load(..., values={"amplitude": 0.25})` loads a
  function whose `f64` and `i64` arguments the module names in
  `pulse.param_names`, one name per value argument in argument order, and
  passes them on to the calls that take them, placed or placed by
  `schedule=`, so one function loads with any numbers. A value not given, a
  name the function does not take, a float for an `i64`, a number that is
  not real and finite, and a module that does not name each value argument
  once are refused by name. A value that sets a length (an `i64`, or an
  `f64` that reaches a wait's or a waveform's length or a loop's bounds, also
  through a loop that carries it or a branch that gives it) is put in when
  the function loads, before its schedule is checked, so a placed loop may
  count a value; one that sets a length known only when the program runs is
  refused, naming the value and the function; the others stay float parameters, as a compiled kernel's
  do (`program.generic.parameters`, `program.arguments`).
  `program.rebind({"amplitude": 0.3})`, on a loaded or a compiled program,
  gives the program with new numbers for some of its values and the others
  kept, sharing its module: for values that set no length nothing is
  compiled or scheduled again, every start stays, and amplitudes, phases and
  frequencies follow. A new number for a value that sets a length schedules
  the program again (see "`rebind` takes new lengths" above). The entry may have
  any name.

- **Calibrations as Pulse MLIR.** A system file's `"calibrations"` block
  (format `cudaq-pulse.calibrations/1`) holds a device's gates as Pulse MLIR:
  each definition, by name, a scheduled function of the qudits it plays on
  and of the `f64` and `i64` values it reads. `QuantumSystem.load` and
  `from_dict` check each and refuse, by its path, one that is not;
  `QuantumSystem.mlir_definitions` gives their texts by name, and `as_dict()`
  writes the block back in a file of format `cudaq-pulse.system/2` (a system
  without it is written as `cudaq-pulse.system/1`, as before; a file that
  states `/1`, or no format, and holds the block is refused). A `replace`
  that changes the program clock checks the definitions again.
  `pulse.load` runs a definition where a module calls it by name and holds no
  function of that name (a function of that name that is not the one the
  definition makes is refused). The function a call runs is made by one
  native step, `pulse::makeCallee` in the public header
  `cudaq-pulse/Transforms/Definitions.h`, so every host gets the same one:
  the definition's values, then each line its qudit's controller has with
  its tone, named after the definition and a digest of the function
  (`@x.1d093cdc`, the same on every run and platform for one MLIR), its
  length recorded; a readout definition takes its qudit's drive line too and
  syncs it with the readout line before the readout, where the qudit has a
  drive line (on a qudit with none, a drive line it only syncs is left out,
  keeping the order its syncs gave, and one it drives is refused by name).
  A host that makes many
  callees passes the module's `SymbolTable`, built once.
  `cudaq-pulse-opt --pulse-make-callees` runs the step on a module.
  The user guide's "Calibrations as Pulse MLIR" page shows the block, the
  reader and a shot of a device's gates.
- **Calls on several controllers and grids.** The schedule passes place a
  `pulse.call` on a control system of several controllers, and on lines whose
  controller starts operations less often than every program cycle (a slower
  clock or several cycles per timestep), and keep it; `pulse.load(...,
  schedule=)` was refused there. A call starts on the grids of the lines it
  has operations on, and in a branch on readouts it waits, line by line, for
  their outcomes to reach each line's controller. A definition whose own
  schedule does not fit those grids is scheduled again for them, once per
  set of grids, as a private copy beside it (`@two.grid4`, `@cx.grid4.3`;
  `.limit<d>.<r>` follows under resource limits) that states
  `pulse.scheduled_from` and `pulse.line_grids`; the definition is not
  changed, and every call that needs the copy runs it. A sync of lines on
  different grids is placed on their common grid, as in place. On one
  controller with a coarse grid a call no longer puts its definition's
  operations off the grid. Under `rcp`/`alap_rcp` on controllers whose
  starts are not known exactly, each pulse of a call keeps its controller's
  gap on a lane another controller held last, as a pulse in place does; a
  copy under the limits is scheduled on the controllers of the call's lines
  and states how far apart their starts may be (`pulse.line_spreads`,
  `.spread` in its name; `scheduled_definitions()` gives it as
  `"line_spreads"`). On lines with a delay a call keeps its scheduled start
  and runs a placed copy whose drives, readouts and waits on each line start
  that line's delay later, and whose tone changes each fall in the same gap
  of their tone as written in place: after the same drives and readouts of
  the tone, before the same next one, where a change takes effect. A change
  a call makes before its first pulse of a tone, or one written beside a
  call, may be made at another time in that gap where the call starts later
  than its tone and lines are free (a line delay, a lane gap under start
  uncertainty, as already on a coarse grid); a frequency change so moved
  changes the phase its tone gathers before that pulse. The copy is named
  `@x.delay3.3` (one number per line and tone argument) and states
  `pulse.line_delays`; `scheduled_definitions()` gives it as
  `"line_delays"`. Still refused: calls in a program with a longest
  duration.

- **`ScheduledKernel.rebind_definitions(definitions)`: a recalibrated gate in
  a loaded program.** A program loaded with `schedule=` takes new
  definitions by the names its calls run as definitions (`{"x": text}`; a
  function the module holds itself is refused, as `load` refuses one that
  is not the function its definition makes) and gives a new program, with
  its values as they are and its policy, equal to a fresh `pulse.load` with
  the new definitions (the same events, export and text) under every
  policy. The module is not read again: the first swap reads it once, the
  program and the programs its swaps and rebinds keep that read, and a swap
  makes the functions of the changed definitions alone. A definition with
  the timing of the one it replaces (a new shape, amplitude, phase or
  frequency) keeps every call where it is: nothing is scheduled again, the
  calls are written out again in the schedule a swap of the program kept.
  One that changes a length schedules the program again. A loop that
  states its period keeps it, a shorter round padded and a longer one
  refused naming the loop ("states a period of 72 cycles, and one round of
  it needs 88 with the new 'x' (16 more)"); every other loop's rounds, and
  what follows them, take the time the new definitions need, and a swap
  back gives the program again. A loop of 1e8 rounds swaps a definition
  with the work of one of 100. A program loaded without `schedule=`, and a
  compiled kernel, are refused. Two perf gate cases measure it on the
  gate's loaded shot: `rebind_definitions_same_timing` and
  `rebind_definitions_length`.

- **`ScheduledKernel.timing.loops`: what each kept loop takes.** One
  `cudaq_pulse.compiler.LoopTiming` per loop a program keeps as a loop, outer
  loops first in program order: its `trips`, the most cycles one round
  holds one line (`held_cycles`: no period below it is accepted; lanes,
  switch penalties, syncs and carried values may ask more), and for a loop
  that states its period the period (`period_cycles`, else `None`) and the
  kernel line that states it (`source_file`,
  `source_line`; `None` and 0 for a program read from MLIR text). Each loop is
  read once, so a loop of 1e8 rounds costs what one of 100 does.
  `print(program.timing)` lists the loops that state their period. A loop's
  place in the module is now the kernel line of its `pulse.round_period`, so
  a round longer than its period names that line on the native side too.
- **`pulse.round_period(duration)`: a kernel states the period of a loop.**
  Written in the body of a `for` loop the kernel keeps as a loop, with an int
  number of cycles or a time (`pulse.round_period(36 * pulse.ns)`), it gives
  the loop `pulse.period_cycles`: each round starts one period after the one
  before, and every line the loop uses leaves it once its last round is
  done with it.
  It stands once, anywhere at the top level of the body. Written in a branch,
  twice (both lines named), in a function or kernel the loop calls (named),
  outside a loop, in a loop written out round by round (a short loop, or one
  whose rounds differ: `unroll_threshold=0` keeps every loop that can be
  kept), or with a period that is not a positive whole number of cycles known
  while the kernel compiles, it is refused. A round longer than the period is
  a `CompilationError` naming the kernel line that states it. A kernel that
  does not call it traces as before: the tracer learns the function where the
  program first names it.
- **A loop can state its period.** An `scf.for` that carries
  `pulse.period_cycles = N` (cycles of the program clock) starts round k
  `N` cycles after round k - 1, under all four schedule policies, and each
  op of its body repeats every `N`. A round may run on while the next
  starts on other lines, as the rounds of a loop that states no period
  pipeline, but each line's ops of one round end before its ops of the next
  begin; each line leaves the loop once its last round is done with it, and
  a line the body does not use is not touched. The loop is scheduled as the
  same loop without a period, each op of a round starting no earlier than a
  period after it did in the round before (as late as possible: ending no
  later than a period before it does in the round after). Where the first
  rounds (as late as possible, the last) would come out closer than the
  rest, as when an op before the loop holds a line, they are placed where
  the others put them, whole periods away, so every op repeats every period
  from the first round to the last; a loop that states its period is never
  peeled or written out round by round. Under `alap` and `alap_rcp`, where
  placing each op as late as possible cannot keep the period, the schedule
  that starts each op as soon as possible stands. Under every policy the
  least period a loop accepts is the period it runs at without one: where
  that loop repeats from its first round, stating its period gives its
  schedule; where it settles only after a few rounds, the stated loop
  places those first rounds at the period too. (Under `asap` and `alap`,
  a program placed over the control system's limits is placed by `rcp`
  and `alap_rcp` instead, with or without periods: a loop that states its
  period may keep the limits under `asap` or `alap` where the loop without
  it does not, and then keeps that schedule.) Line delays move
  each line's ops alike in every round and take no time from one; a value a
  round makes and hands the next (an amplitude it updates, a counter) is
  accepted as in a loop that states no period; the cost does not grow with
  the trip count (1e8 rounds schedule in the time of 100, and the program
  holds one loop however many rounds it has). Over lines of
  several controllers, each controller holds its own rounds to the period
  on its own clock, and their rounds start within the controllers' start
  uncertainty of each other (`clock_skew_cycles`, and one cycle without a
  shared `reference_clock_ghz`): the round boundary is no `sync`. What ties
  lines in the body keeps its own check: a `sync` in the round its
  `alignment_tolerance_cycles`, a readout another controller's op depends
  on its feedback latency with both start uncertainties. A loop that states
  its period is refused, naming it ("this loop states a period of N cycles,
  and ..."), where:
  - `pulse.period_cycles` is on another op than an `scf.for`, or is not a
    positive i64;
  - its trip count is not a constant;
  - its body holds a wait whose length is known only while it runs;
  - the period is not a whole number of steps of the grid of the lines its
    body uses;
  - its rounds cannot start a period apart: what the round needs (its
    lines, lanes and switch penalty, a value one round hands the next)
    takes more: "one round of it needs 40 (24 more)" names, for each loop
    that cannot keep its period, the least period the program compiles
    with: the kernel is built again, as `compile` builds it (the controller
    check and the placement by the limits included), at other periods of
    those loops. Loops one kernel line states (a `round_period` in a Python
    loop) share their period, and the error names the least they all take.
    A kernel with list or qudit parameters, or a program read from Pulse
    MLIR, names what one round came out needing in the schedule passes.
  `pulse-verify` checks a scheduled loop against the period it states, each
  operation read before its line's delay: each repeats every period, no
  round holds a line longer, and each line and tone the body uses leaves
  the loop no earlier than its last round is done with it, so a function
  loaded as already scheduled keeps it. A program that keeps no loop as a
  loop is scheduled as before.
- **The map of a kernel, seen from the program's tones.**
  `pulse.simulate_map(kernel, *args, quantum_system=..., levels=...)` simulates
  a program from a basis of states of every simulated level and returns a
  `KernelMap`: what one run does to any state, turned from each simulated
  qudit's own reference into that of the program's tones (each qudit's drive
  tone at the end of the program, with its phase changes), so that a qudit
  moved away from its tone shows the phase it gathers against it. Its figures
  read the computational subspace: `error(ideal)` (one minus the average gate
  fidelity, leakage counted), `leakage()` and `pauli_error(ideal)` (the Pauli
  errors that follow the gate, by label, in the order `cudaq.Pauli1` and
  `cudaq.Pauli2` take them); `ideal` is a unitary or a gate of `pulse.gates`.
  `second @ first` composes maps, `m(state)` applies one. A program whose
  tones end differently on different paths of measurement outcomes, or are
  set from a value known only at run time, is refused. The
  `SimulationResult` docstring and the simulation page now say which
  reference `density_matrix` is in: an idle on a moved qudit shows no phase
  there.
- **A function a call runs may have more pulses at once than may run at
  once.** Under `rcp` and `alap_rcp` such a function was refused ("has 9
  drives at once, and 4 may run at once"). The schedule passes now schedule a
  copy of it under the limits, and its calls run the copy: a private
  function directly after it, named after it and the limits
  (`@layer.limit4.2` for four drives and two readouts at once, a switch
  penalty a third number, `.lat50` for the feedback latency a function
  that reads out is scheduled with), stating `pulse.scheduled_from` and
  `pulse.lane_limits`. Each line keeps its operations in the function's
  order; only their starts move, a readout holds its line for the latency
  as in place, and the call lasts the copy's length. All
  calls of the function share one copy, named and written alike in every
  process; the function itself is unchanged. `pulse-expand-calls` and
  `load` write the calls out from the copy. In C++,
  `pulse::CallOp::getCalledFunction()` and `getDefinition()` give the
  function a call runs and the function that one was made of. A copy for
  lines whose controller starts operations less often than every program
  cycle is not made yet: such a call is refused, naming the controller's
  step.
- **A pump at a coupling line's tone.** The coupling line of two qudits
  whose coupling's operator turns in their references (`operator=`, or the
  model's exchange) has a tone, `line.tone`, at `|p f_a + q f_b|`;
  `drive(line, waveform, tone=line.tone)` plays at it (`pulse.drive` on a
  `!pulse.coupling_line`, at a `pulse.tone` marked `pulse.coupling_tone`),
  any complex waveform, and `shift_phase` / `shift_frequency` change it. A
  phase or frequency change of either qudit's drive tone turns the pump,
  scaled by the level change the operator makes of the qudit (for
  `a^2 b^dagger`, `2 x` for the storage and `-x` for the buffer), from where
  the program places the change on the timeline (such a change is not folded
  into a later pulse); a change placed while a pump pulse plays, and
  `set_phase` and `set_frequency` on such a drive tone, are refused by name. `drive(line,
  waveform)` stays at baseband. `simulate` takes such a program in the
  rotating-wave form: of the pulse's real modulation `2 Re(G e^{-i theta})`,
  `G = control(A) - control(0)`, each part of the operator keeps the half
  that turns at `|w| - f` and drops the half at `|w| + f`. Export stays
  refused for coupling lines. A `Table`
  or `ExchangeControl` given a complex amplitude that is not real gives
  `t(|A|) e^{i arg A}`; a real one keeps its value.
- **Drift is a function from time to quantum system.** `Drift(laws, seed=5)`
  (`cudaq_pulse.quantum_systems.drift`) holds laws on named parameters and a
  seed, apart from any system; `drift(qs, age)` is `qs` at that age, which
  compiles, fingerprints and exports as `qs` and whose `true_qudits` and new
  `true_couplings` `simulate` plays. Laws are keyed as `replace` names the
  values: a qudit's fields, its `"drive"` and `"readout"` fields, and a
  coupling's `"strength_hz"` by its pair of qudits. `(seed, parameter, age)`
  fixes each value: one history per parameter, read at any age in any order
  and in any process. New laws `RandomWalk`, `ConstantRate` and `LogWalk`
  join `OrnsteinUhlenbeck` and `Telegraph`, and a law may be a plain function
  `(calibrated, seconds, w)`, `w` the parameter's own Brownian path. A
  `Drift` keeps dicts of its own (a law of one's own is held as given; `seed`
  is read-only), a
  coupling named in both orders is refused, and an age far past a law's time
  scale is quick (an hour of a millisecond process in milliseconds).
- **A reference for the MLIR dialects.** Each dialect has an overview page,
  Pulse, Classical, and the simulation dialects (`simulation`, `qop`,
  `cudm`): how its operations work together, the module attributes, timing
  and tone state, calls and the calibration definitions as `pulse.load` and
  `pulse.call` see them, and the passes that write and read it. The
  generated reference pages say what each verifier refuses and give each
  operation an example, the `simulation` dialect has its generated page, and
  a step figure on the dialects page follows a program through the dialects
  and passes. Every MLIR example of the pages and of the ODS descriptions is
  a whole program that `tests/test_docs_ir_examples.py` parses and verifies
  with `cudaq-pulse-opt`, and each overview names every operation of its
  dialect.
- **Sites and zones of a quantum system.** `pulse.quantum_system(...,
  sites=[(x, y), ...], zones={"entangling": range(16, 32)})` gives the places
  its qudits can be (positions in micrometres) and named sets of them, and
  `PhysicalQudit(..., site=i)` the site a qudit starts at, one qudit per site.
  `QuantumSystem.sites` and `QuantumSystem.zones` read them back. They are
  checked when the system is built (each problem at its path), enter its
  fingerprint, pickle, and are written to and read from system files under
  `"sites"`, `"zones"` and a qudit's `"site"`; the system-file keys `sites`
  and `zones` are no longer reserved (`moves` and `transport` stay reserved).
  The controller export is unchanged: it carries no site or zone. A system
  without sites is built as before and loads none of this code.

- **Targets in the documentation.** A new "Targets" section of Learn holds
  each kind of device the library is built for, with the same pages for each:
  a target page, a page per shipped system, the target's tutorials and its
  examples. "The Transmon Target" describes the transmon (its lines, its
  levels, its gates as pulses, one check of the surface code, how it is
  simulated, how it maps onto the library), with figures and numbers read
  from `transmon_surface17`.
- **Documentation of the cat-qubit target, in development.** Under Cat Qubits,
  "The Cat-Qubit Target" describes the device (a storage mode, a buffer, the
  nonlinear element between them and a transmon ancilla), its two-photon
  stabilization, its gates, its biased errors, the lines a kernel drives and
  how each part maps onto the library, with diagrams. One table, on that page,
  the status page and a new tutorial, "A Storage Mode and Its Ancilla", says
  which parts run today and which are planned. Four examples under
  `examples/cat/` simulate the parts that run today with `OscillatorModel`: a
  storage mode driven and counted, its single-photon loss, the dispersive shift
  of a transmon, and the photon-number parity read through an ancilla.
- **Tutorials with a tab for each type of QPU.** "Your First Pulse Program",
  "Several Qubits: Registers, Sync and Scheduling" and "Measure and React"
  show each step's code for transmons and for cat qubits, in tabs, with the
  prose they share written once. The QPU picked on one tutorial is kept on the
  others, and `?target=cat-qubits` in a link picks it. Each tab's code runs
  and prints what the page shows, and downloads as a script of its own.
- **"Your First Pulse Program" runs on neutral atoms.** Its Neutral Atoms
  tab drives one atom to its Rydberg level under `NeutralAtomModel`, images
  it with a `FluorescenceReadout` and reads the schedule, with a script of
  its own; the neutral-atom target's index links it.
- **Neutral atoms are simulated.**
  `cudaq_pulse.quantum_systems.neutral_atom.NeutralAtomModel(c6_hz_um6=...)`
  simulates atoms of two levels, ground and Rydberg, that interact as
  C6 / r^6 when both are in the Rydberg level, with r read from the
  system's sites. A drive on a broadcast line is the global laser and a
  tone offset its detuning; the pair terms are added only while a program
  is simulated, an `expectation` it takes and a pulse on a coupling line
  included, so compiling and exporting are unchanged. It runs on the
  CPU, refuses more than two levels, the GPU and atoms without sites by
  name, and is checked against an independent numpy propagation: the
  blockade and the sqrt(2) faster collective Rabi oscillation.
- **A qudit read by fluorescence imaging.**
  `cudaq_pulse.quantum_systems.neutral_atom.FluorescenceReadout(error_1to0=...,
  error_0to1=...)` is the readout of an atom whose bright state scatters
  photons onto a camera. `readout="model"` reports through its two
  assignment errors as it does a `DispersiveReadout`'s, and
  `"model_with_decay"` adds relaxation during the readout window. It has no
  resonator: IQ points and readout crosstalk from it are refused by name.
  The module is loaded only by code that imports it, or by a system file
  that holds one of its types.
- **A drive line states how fast its output may change and how far its tone
  may move.** `DriveLine(0, max_slew_per_ns=0.2)` lets a drive's envelope
  change by at most 0.2 of full scale per ns on that line, and
  `max_frequency_offset_hz=2.0e7` keeps every tone it plays within 20 MHz of
  the line's frequency (its qudit's 0-1 drive frequency, or a broadcast
  line's `frequency_hz`). `Controller(max_slew_per_ns=...,
  max_frequency_offset_hz=...)` states them for each of its drive lines that
  states none. The slew is read from the samples the line plays, at the
  controller's `sample_rate_ghz` (else one per cycle of its clock), for every
  kind of waveform alike, the steps from idle into a drive and back to idle
  included (a square of amplitude A steps by A times the sample rate);
  drives that touch on one tone at one phase (or a phase turned by whole
  turns) are read as one envelope; where the phase changes between them the
  step is the change the line plays, the later drive's first sample turned
  by that change less the earlier one's last, and where the tone's frequency
  changes, or a phase is known only at run time, the step counts the sum of
  the two samples. On a line that
  several qudits share, whose output is the sum of their tones, drives of
  two or more of them that step at one instant step it by the sum of their
  steps' sizes: exact for tones in phase, the most it can be otherwise. Each
  arm of a branch and each round of a loop, rolled or written out, meets
  what plays beside it; a kept loop is read from five of its rounds,
  whatever its count, unless its rounds change a tone other than by a
  phase turn right before a drive or a branch in it reads its own
  measurement. A drive past a limit is a
  `ControllerLimitError` naming the line, the limit, whether the line or its
  controller states it, the drive and its time, and `exceeded` lists it
  under `"max_slew_per_ns"` or `"max_frequency_offset_hz"`; an amplitude, a
  scale or a frequency that is a float argument of the kernel is checked
  with each call's values, and an envelope or frequency computed while the
  program runs is refused on a line with the limit, since it cannot be read
  before it plays. `as_dict()` and system files hold the limits where they
  are stated; no export lists them, so exports are unchanged, and the
  quantum system's fingerprint does not depend on them. A `ReadoutLine`
  states neither, and `DriveLine(0, max_slew_per_ns=math.inf)` states that a
  line under its controller's limit has none; `as_dict()` and system files
  write it `"inf"`, which stays JSON. A control system that states
  neither runs no new check, also in a process where another one does.
- **`expectation(q, operator)`: a kernel statement a simulation answers, and
  `result.code_state(qudit)`.**
  `n = expectation(q, number)`, with `number` a function such as
  `def number(a): return a.conj().T @ a` defined outside the kernel, takes the
  expectation value of an operator on a qudit at that point of the program, and
  `pulse.simulate(...).returned` gives it where the kernel returns it: a float,
  or a complex number where the operator is not Hermitian. The operator is a
  function of the qudit's lowering operator, so one program is simulated at any
  number of levels; of several qudits, `expectation((q0, q1), zz)` takes a
  function of one lowering operator each, on their joint space in the order
  named. The statement takes no time: no pulse moves, and the value is taken at
  the latest of the times the qudit's lines have reached. After a measurement
  each branch has its own value (`result.branches[i].values`) and the mean is
  over the branches, weighted by their probability; `result.errors` states
  each mean's error (0.0 from the density matrix; from trajectories, a bound at
  the confidence of four standard errors) and `result.counts` the shots, or
  the probability, it is over. `result.code_state(qudit)` gives the qubit a
  qudit encodes: its density matrix in levels 0 and 1, normalised, and the
  leakage outside them. A statement the kernel does not return is simulated
  too, its values in `branches[i].values` only. Hardware runs nothing for the
  statement: the schedule and the exports are those of the program without it,
  two drives the passes join being joined across it (the statement then reads
  the joined drive where the first one ended); an expectation of a qudit whose
  lines only statements take is refused when the kernel compiles. In MLIR it is
  `simulation.expectation`, in a dialect of its own that is loaded only for a
  program that holds one, so programs without it compile, schedule, simulate
  and export as before. A statement in a loop or an arm of an if, the GPU
  backend, `branches="sampled"` and classical calls are refused by name for
  now. The name is not yet in `ops.__all__`: a kernel
  imports it (`from cudaq_pulse.ops import expectation`). The T-state
  injection tutorial's helper that reads `<Z>` from the branches is now named
  `bloch_component`.
- **`pulse.load` schedules a function that is not scheduled, when asked.**
  `pulse.load(module, entry="shot", qudits=qudits, schedule="asap")` schedules
  the entry under one of `compile`'s policies (`"asap"`, `"alap"`, `"rcp"`,
  `"alap_rcp"`; the two with resource limits take them from the control
  system), where a compiled program is scheduled: on its qudits, with the
  control system's clocks on it. The module is assembly or bytecode. Only
  the entry is scheduled: a function it calls is kept as it is, a call in
  the entry that states no start is placed by the function it runs, and a
  call of a function that is not scheduled is refused. Without `schedule=`
  a function that is not scheduled is refused as before, and the error now
  names the argument. The classical functions the entry calls are scheduled
  as a compiled kernel's are, with the latencies, links and controllers of
  the control system. `schedule=` for a function that is scheduled already
  is refused, and a `pulse.call` on a control system of several controllers
  is refused by the schedule passes.
- **`pulse.load` on a control system with line delays.** `load` refused any
  control system with line delays ("load() keeps the function's schedule,
  and this control system has line delays, which move it", and with
  `schedule=` "load() does not schedule a function on a control system with
  line delays yet"). With `schedule=` the entry is now scheduled as a
  compiled kernel is and the passes then start each delayed line's
  operations its delay later; a call on a delayed line runs the passes' copy
  moved by the delays (`@x.delay3.3`), which `load` writes out. The program
  is the kernel compiled on that control system: its schedule, export, fine
  delays (`program.fine_delays`, `fine_delay_ns`) and simulation, in place
  and with calls, under `asap`, `alap`, `rcp` and `alap_rcp`. Without
  `schedule=` the schedule as written is in scheduled time (`timed`): `load`
  writes its calls out, applies the control system's delays to every drive,
  readout and wait, places the tone changes again where `compile` places
  them after the delays, and verifies the program, now `placed`, so
  a branch that starts before a delayed readout ends is refused. A function
  whose delays are applied already (`placed`, as a compiled program's
  module on delayed lines is), as the entry or as a function a call runs,
  is refused by name: which delays it holds is not known. A fine delay the
  controller does not add is refused as `compile` refuses it.
- **`pulse.load` of a function that holds a coupling line.** `load` refused
  any function that fetches a coupling line ("load does not load a function
  that holds a coupling line yet"). A module that says it holds one
  (`pulse.coupling_lines`) now loads, and each line gets what `compile`
  gives a line a kernel fetches: from the control system the controller
  that drives it, its delay (`CouplingLine.delay_ns`) and its own timestep;
  for a line driven at its tone (a `pulse.tone` driven on that line alone),
  the tone's frequency and its following of the qudits' drive tones
  (`pulse.coupling_tone`) from the quantum system, as a drive line's tone
  gets its qudit's frequency. What the module states of those, and its marks
  of the changes the tone follows, are not read. The program is the kernel
  compiled on that control system: its schedule, lines, check, the starts of
  its pulses and tone changes, and its simulation, with and without
  `schedule=` under `asap`, `alap`, `rcp` and `alap_rcp`, in place, in kept
  loops and in measured ifs, on control systems with and without line
  delays, a delay of the coupling line itself among them, and on two
  controllers. Without `schedule=` a pulse on a coupling line starts its own
  line's delay later, and placed calls are written out first; as for any
  function loaded as written, a branch on a delayed readout keeps the start
  the schedule gives it where it still verifies. What `compile` refuses of
  a coupling line `load` refuses in the same words: a line the control
  system does not have, a delay off the line's timestep, a `set_phase` or
  `set_frequency` on a drive tone the line's tone follows, a call handed
  such a tone, and beside a coupling line a classical call and a value a
  measurement selects while the program runs (through an `if`'s result, a
  loop's carried value or a call's argument too). A schedule block or a
  select whose condition no measurement gives and is not a constant beside
  a coupling line, and a pulse on a
  coupling line at another line's tone or at a second tone of its line,
  are refused by name. Its exports are
  refused as a compiled program's are. The lines and tones are followed
  back once for each value, so a function loads in time linear in its
  pulses.
- **`simulate_map` of a program that holds a coupling line.** It refused
  such a program, as it read the drive lines' tones from the export, which
  holds no pulse on a coupling line. It now reads them from the program's
  lines: the map is the program's simulation of each state, seen from the
  tone of each qudit's drive line as it ends (the frequency each line
  states for its tone, a broadcast line's or a transition's, found by the
  line itself as the export finds it); a coupling line's tone is no
  qudit's reference.
- **A program without its coupling lines, for a backend's export.**
  `backends._without_coupling_lines(program)`, private and supported beside
  `backends._coupling_pulses`, gives a program that holds coupling lines
  with every operation on one erased, which `export_to_controller()`
  exports in format `/1` or `/2` as a program without them: no new export
  key, and no second kernel written by hand without the coupling lines.
  It is a copy of the program's module with its values in, and nothing is
  scheduled again: every other operation keeps its start, phase, frequency
  and amplitude, and a coupling line's delay moves none of them. Its lines
  are the program's other lines, numbered from 0 in the same order; its
  loops stay rolled with the program's trip counts and round periods, the
  `trips` that `_coupling_pulses` gives; a measured `if` keeps both arms; a
  sync keeps its other lines (one left with fewer than two goes); a kept
  call loses the coupling lines it takes and gives back; the tone of a
  coupling line goes with it. Its export numbers its tones and their
  updates among its own, as its lines. It is a program of its own: a
  pickle gives it back as it is, its `generic` is itself, and it has no
  float values to `rebind`; a program whose float values are not bound is
  an `UnsupportedError`. The program's limits, its coupling lines'
  included, stay checked where it compiles. A program without coupling
  lines is returned as it is.
- **`pulse.load` on a controller with a longest program or an instruction
  memory.** `load` refused any controller with `max_program_duration` or
  `max_instructions` ("load() does not check a controller's max_instructions
  or max_program_duration yet"). It now holds the loaded program to both as
  `compile` holds a compiled one, and a program past either is refused with
  the error `compile` gives for the same program. The longest program is the
  schedule, as written or as `schedule=` makes it, to the end of its last
  operation on the controller's lines, with the lines' delays and the
  feedback latency a measured branch waits, every round of a kept loop, and
  the operations of every call, placed in the module or by the schedule,
  calls of the calibration database among them; a wait whose length an
  answer sets counts at its highest length.
- **`max_instructions` counts what the controller holds, and `compile`'s
  count changed.** `compile` counted the operations the kernel traced
  (line fetches and waveform constructors among them) and stopped tracing
  past the limit, naming the loop that unrolled it. It now counts, as
  `load` does, the events the controller's export lists: each drive,
  readout, wait, sync, submission and answer the controller takes part in,
  and each change of a tone the export lists apart from a drive (it folds
  most into the next drive), every execution of each. A controller
  that runs loops holds a rolled loop's body once, as `max_pulses` counts it.
  The count is made on the walk that keeps loops rolled, a loop's body
  times its rounds, so a kept loop of any length is counted at once; a
  program that holds a coupling line, which has no export, counts the same
  events of its check's walk, its tone changes included.
  A program with more is a `ControllerLimitError`, like the controller's
  other limits (`12 instructions, a rolled loop's body counted once; the
  controller holds at most 10`), and `summary(...)["exceeded"]` lists it.
  The count is made on the scheduled program; the trace has its own limit,
  below.
- **A trace holds at most 100,000,000 operations.** A kernel that traces
  more, a loop unrolled for a very large number of rounds, is a
  `CompilationError` that names the loop, about how many operations the
  trace comes to in all, and how to keep it rolled: `the loop over
  range(0, 1000000000000000) traces more than 100,000,000 operations (about
  1,000,000,000,000,001 in all: ...); keep it rolled (...), or raise
  compile(max_traced_operations=...)`. A `range()` loop of many rounds whose body is
  plain (no `break` or `return`, no Python-level `if`, no attribute or
  method, no call into a function of the kernel's own) and whose rounds,
  watched a few at a time once the trace has grown to a few thousand
  operations, each trace as many operations is refused as soon as those
  are traced, where its rounds would pass the limit; any other kernel when
  its trace reaches it. A trace that stays small runs none of this. It holds whatever the control system;
  `compile(..., max_traced_operations=n)` sets another limit. A loop that
  stays rolled traces its body once, whatever its rounds.
- **A program past its controller's longest program is refused in one set
  of words.** `compile` refused a program whose operations, summed one after
  the other on every line it takes, passed the limit while it built the
  module, with "the program lasts more than 1000 cycles, the longest program
  of the controller (Controller.max_program_duration)" and the code
  `wrong_argument`. Its schedule now refuses it, with the length it lasts
  and the code `limit_exceeded`, as for any program past the limit:
  `kernel 'shot' lasts 1004 cycles, more than controllers[0]'s
  max_program_duration of 500 ns (1000 cycles); ...`. So is a call whose
  float wait lengths take it past the limit (an `InvalidValueError` at the
  call, in the same words), where it said "with these wait lengths the
  program lasts more than ... op after op". A program past 2**60 cycles, which no schedule
  counts, names the controller's longest program as well.
- **`OscillatorModel`: a simulation model that is not named for one device.**
  `cudaq_pulse.quantum_systems.OscillatorModel` simulates qudits as weakly
  nonlinear oscillators coupled by exchange, the physics `TransmonModel`
  simulates, and `TransmonModel` is now its subclass. A qudit that gives no
  `anharmonicity_hz` is a linear mode (a resonator, a storage cavity) with as
  many levels as the model gives it, where `TransmonModel` refuses it above two
  levels. `OscillatorModel` is immutable, as `SimulationModel` and
  `TransmonModel` are. Systems, programs and results on `TransmonModel` are
  unchanged. A system file names the models `transmon` and `generic` only, so
  `QuantumSystem.as_dict()` refuses a system on `OscillatorModel`, as it
  refuses any other model.
- **A static pair term between named levels: `ResidualZZ(..., levels=(i, j))`.**
  `ResidualZZ((a, b), rate_hz=V, levels=(2, 2))` adds 2 pi V |2><2| (x)
  |2><2| to the simulated Hamiltonian: the pair state |2, 2> rises by h V
  and no other state moves, as for two atoms that interact only when both
  are in a Rydberg level, or two transmons whose |2, 2> a coupler pushes.
  The levels name one level of each qudit in the order of `qudits`. A pair
  may have one entry without `levels` and one for each pair of levels, and
  their terms add; two entries for the same levels are refused by name. A
  simulation that keeps fewer levels of a qudit than its entry names is
  refused, naming the entry and the `levels=` that keeps it. A system file
  holds the entry's `"levels": [2, 2]`. The IR term is
  `#pulse.static_term<zz, qudits = [a, b], levels = [2, 2], rate_hz = V>`,
  lowered to the product of two projectors on the CPU and GPU paths. An
  entry without `levels` is the term V n_a n_b as before: it is built,
  compared, printed, pickled and written to a system file as before, and
  its system's fingerprint is unchanged. On two-level qudits `levels=(1, 1)`
  lowers to the same operator as the entry without `levels`. Example
  `31_pair_level_shift.py`.
- **A qudit without a ladder has a carrier per transition.** On
  `TransmonModel`, a qudit of three or more levels that gives neither a
  frequency nor an anharmonicity (`PhysicalQudit(i, None, t1, t2)`) was refused
  ("gives no anharmonicity_hz, which a transmon of 3 levels needs"). It is now a
  qudit whose transitions each have a carrier of their own, as on a control stack
  with a source per transition: `line.tones[(i, j)]` starts at 0 Hz from
  transition (i, j)'s carrier and drives that transition alone, with matrix
  element 1 at the qudit's drive scale (no sqrt(j) of a ladder, no drive of
  another transition), so a calibration's derived amplitude is the same pi on
  every transition; every level sits at 0 Hz rotating with its carriers and
  `qs.transition_freq` gives 0 for each transition. No keyword is added. On such
  a qudit simulated with more than two levels, T1 and T2 given as numbers (the
  refusal points to stating them per transition, below), a thermal population,
  a `residual_zz` entry and a `readout_crosstalk` entry that shifts it are
  refused (each counts levels as a ladder's excitations), and `export_to_controller`
  refuses a program that plays a tone other than `line.tone` on it, since an
  exported tone carries its frequency alone. A qudit that gives a frequency or
  an anharmonicity, a qudit of two levels, and `OscillatorModel` are unchanged.
- **Decay stated per transition.** A qudit may give `t1_us` and `t2_star_us`
  (and `t2_echo_us`) as mappings instead of numbers:
  `t1_us={(1, 0): 50.0, (2, 1): 100.0}` gives each transition `(from, to)` its
  time (the collapse operator `sqrt(1 / T) |to><from|`; an upward rate is an
  entry like any other), and `t2_star_us={(0, 1): 30.0, (1, 2): 20.0}` gives each
  level pair `(lower, upper)` the T2* of its coherence, its pure part being
  1 / T2* less half the decay rates out of its two levels. Each stated pair is
  independent noise in its splitting, so a pair that is not stated dephases at
  the sum of the stated pairs that set its levels apart. A group of levels
  that states every pair among them is shared noise (a ladder's flux noise:
  `(0, 2)` at four times `(0, 1)`), which the simulator decomposes into
  diagonal operators; rates that no noise in the levels' energies gives are
  refused, naming the pair that breaks the square-root triangle or the
  levels. The idle exposure report, the readout model's decay window, IQ
  points and the default reset wait read the stated transitions; a T1 drift
  is refused on such a qudit. The simulator applies
  exactly what is stated, on any qudit, and nothing of a ladder; this is how a
  qudit with a carrier per transition states its decay, whose numbers are
  refused as before. Refused by name: a field given one way and the other as
  the other, a T2* longer than its levels' decays allow, a set of pairs that
  joins two levels twice without stating every pair among them, a thermal population beside the mappings, and a decay
  from a simulated level to one that is not simulated (simulate that level).
  System files hold a mapping as `{"(1, 0)": 50.0}`. Qudits with numbers are
  unchanged.
- **A coupling states its own operator: `Coupling(..., operator=...)`.** A
  coupling's process was the model's, the exchange g (a^dagger b + h.c.) of
  `OscillatorModel` and `TransmonModel`. `operator=` gives the coupling its
  own: a callable of the two qudits' lowering operators, in the order the
  coupling names them, that gives the operator O of the term g (O + O^dagger),
  with `strength_hz` g / 2 pi; the simulator adds the Hermitian conjugate.
  `Coupling((0, 1), 2.0e6, operator=lambda a, b: a @ a @ b.conj().T)` is the
  two-photon exchange of a storage mode and a buffer mode. The conjugate is
  added also to a Hermitian O, which so counts twice: the cross-Kerr
  `operator=lambda a, b: a.conj().T @ a @ b.conj().T @ b` is the term
  2 g n_a n_b. The simulator calls the callable with numpy arrays at the
  levels it simulates, at each simulation, so one coupling serves every
  truncation and a callable that reads a parameter gives the value it has
  then, and gives each part of the operator the rotation it
  has in the qudits' rotating references: a part that changes the levels of
  the two qudits by (m, n) turns at m f_a + n f_b, and is static where that is
  zero. `Coupling.operator` gives the callable, `None` for a coupling with the
  model's operator. Such a coupling does not dress its qudits' tones;
  `QuantumSystem.as_dict()` refuses it, naming `couplings[i].operator`, since
  a system file holds no functions; a pickle holds it when the callable is a
  function defined at the top level of a module; the fingerprint takes the
  callable's module, qualified name and the order in which the process first
  met it. A simulation refuses, by name, a program that has a line on only
  one of such a coupling's qudits (the other would be left out with the
  term), an operator that gives no matrix of the simulated levels, in a
  system whose frequencies are offsets from a shared reference an operator
  with a part that changes the qudits' total level (it turns at a frequency
  that takes the reference), and the GPU path, which has not been run with these terms yet. Not yet possible: a
  pulse that drives such a coupling (it is on at `strength_hz` throughout),
  and so no pumped process and no cat-qubit target. Couplings given no
  operator, and every system, program and result without one, are unchanged.
- **A fill drives other qudits' idle drive lines.** An `IdleReplacement` fill
  may drive and wait on other qudits' drive lines, each at its own tone, when
  each of those lines is idle over the whole window: every line it plays on
  starts and ends the window with the qudit's own. A window is left alone,
  and its `result` says why, when such a line is busy in it, when the fills
  of two windows drive one line in one of its idle stretches, or when it is
  that line's own window. Programs without idle replacement compile as they
  did.
- **A kernel names a qudit it was not given.** A qudit handle a kernel reads
  from a global or a closure (`qs.qudits[2]`) is that qudit, and a dict keyed
  by qudit handles may be read with one of the kernel's qudits
  (`BUFFER[q]`). A kernel whose qudits are runtime (annotated `Qudit` or
  `Register`) still names qudits by its parameters only. Programs that compiled
  before compile as they did.
- **Named lines, and lines that state their transition, Rabi rate and
  calibrations.** `DriveLine(..., name="ef")` and `ReadoutLine(...,
  name="feed")` name a line, and a kernel takes it by name:
  `get_drive_line(q, line="ef")`, `get_readout_line(q, line="feed")`, or the
  whole line without a qudit, `get_drive_line(line="raman")` (of a line with
  a tone per qudit, a tuple of its qudits' lines), so a kernel with no qudit
  parameters can drive a broadcast line. Two lines of a role may now reach
  one qudit (on one controller, with one delay), where `Controller` raised
  "lists a carrier twice" or "choosing between lines is not supported yet":
  at most one of them unnamed, the qudit's own, which `get_drive_line(q)`
  takes; where all are named, `get_drive_line(q)` is a `CompilationError`
  naming them. Of lines that reach other qudits too, only broadcast lines
  over the same qudits may share a qudit (a named broadcast line beside a
  shared line over the same qudits is refused), and an update bus may not
  list a qudit that two lines of its role reach. A drive line's
  `transition=(1, 2)` puts its tone at that
  transition's frequency, `amplitude_scale_rad_per_ns=` is the Rabi rate of
  that transition, which the simulator uses in place of the qudit's `Drive`
  (a simulation model with `_drives_one_transition = True` drives that
  transition alone), and `calibrations={pulse.gates.X90: DragPulse(...)}`
  are what `line.get_calibration(gate)` gives, also on a broadcast line,
  where it was refused; the qudit's calibrations are the fallback, and on a
  broadcast line its qudits' when they all publish the same one. A readout
  line's `transition=` says which levels its probe distinguishes. Each drive
  line has its own output limits: a limit one line states is not its
  qudit's other line's, two lines of one qudit are two outputs, a line's
  tone offset is measured from its own transition's frequency, and a named
  line may state `max_slew_per_ns=` and `max_frequency_offset_hz=` too. On a
  qudit with a carrier per transition, a tone that names no transition
  drives the one its line states, at the line's Rabi rate with matrix
  element 1. Lines with none of these are the objects they were; the
  controller exports gain no key, and a system file writes what a line
  states. Idle replacement gives no fill to a qudit that two of the
  program's drive lines reach. Example `32_qutrit_second_line.py`.
- **Glossary page.** A glossary page in the documentation lists words with a
  specific meaning in CUDA-Q Pulse and links to the user guide pages that
  explain them in full.
- **Visuals page.** A Visuals page under Reference has a card for every
  animated figure in the documentation, grouped by the part of the docs it
  is in, and one for every interactive figure (the figures where you pick an
  option, and the waveform explorer) under Interactive figures. Each card shows the
  figure's still in both themes and links the section the figure is in.
  The figure script of the instruction-set limits tutorial now also draws
  the stills of its decoder animation and its two memory gauges. A test
  fails when a figure has no card in its group, or a card links a section
  without its figure or shows another figure's still.
- **Reference for an oscillator of many levels.** The API reference's
  "An oscillator of many levels" lists, for `OscillatorModel`, every field of
  a qudit and coupling the simulator reads, its unit and what the simulator
  does with it, and shows how to choose the levels and check them, with the
  real output of the new example `examples/33_driven_oscillator_with_loss.py`:
  a linear mode driven on resonance while it loses photons, whose photon
  number and level populations follow the closed form. The simulation page
  has a subsection "An Oscillator of Many Levels" (choosing the levels, the
  closed forms the physics tests check, the entries of the density matrix as
  the levels grow), and the glossary the words the oscillator and cat-qubit
  pages use (storage mode, buffer, two-photon exchange, photon-number
  parity, truncation and others).
- **An `if` tests a number that several measurement results chose.** A number the arms of measurement-conditioned ifs or conditional expressions set (`lo = 1 if s0 else 0`, `hi = 2 if s1 else 0`) already took part in arithmetic and in pulse ops, and an `if` on it compiled where one result alone decided it; a test that depends on two or more results, such as `if lo + hi == 2:`, raised `CompilationError` ("would depend on more than one measurement"). It now compiles: the test is evaluated while the kernel traces for each combination of outcomes, and the `if` is traced as the nested ifs on the results that the same condition written on them gives (`if not s0 and s1:`), with the same IR, schedule and export for a single test. A result is not tested where the test comes out the same whichever way it went, given the results tested before it (`lo + hi >= 2` tests `s1` alone). An `if` / `elif` chain or a `match` on such a number tests each result once on the way to an arm: eight arms on a register of three results are eight conditional arms of three tests each. The controller export gains no term: every condition is `is_set` of one readout, as before. What such a number takes is what Python computes on each of its values: `+`, `-`, `*`, `/`, `//`, `%`, `**`, unary minus, `abs`, `min`, `max`, `int`, `float`, `round`, `divmod`, `str`, `isinstance`, pure functions such as `math.sqrt`, methods of the values, the six comparisons and `is`, on ints and floats; `&`, `|`, `^`, `~`, `<<` and `>>` on ints and bools (`if (lo + hi) & 2:`), which raised `CompilationError` or a `TypeError`; `in` and `not in` against a tuple, list, set, frozenset, dict or range of numbers known when the kernel traces (`if lo + hi in (1, 2):`), which raised a `CompilationError` that printed internal names; `and`, `or` and conditional expressions of such numbers; and a test kept in a name, negated, or combined with `and`, `or` and `not`. What Python raises for, for any combination of outcomes, is a `CompilationError` that names the kernel line and the combination by the readouts' numbers, where a bare `ZeroDivisionError`, `OverflowError` or `ValueError` escaped: a division by zero, an overflow, `int()` of a NaN; so are a float in a bitwise operation, a negative shift count, `~` of a bool, and an integer of more than 4,194,304 bits from `**`, `pow()` or `<<`. Such a number has no hash and no text while the kernel traces: as a member of a set or a key of a dict, in a lookup in one, in an f-string or under `%s`, and under `type()`, it gave a constant answer about the tracer's own value (`1 in {lo, hi}` and `str(n) == "2"` were always false) and is now a `CompilationError`, except `str(n)` and `format(n)`, which are the text of each value. The limit of 64 combinations of outcomes per number is unchanged (six results where every combination counts), one operation on three or more such numbers is evaluated for at most 4,096 combinations of their values, and a test that also depends on the answer of a classical call is refused as before. Numbers chosen in two loops that are not one inside the other do not combine, also where a tuple, a list or a conditional expression holds them: that is a `CompilationError`, where an amplitude made from both failed in lowering with a `RuntimeError`.
- **`summary(program)` and `summary(compiled, *args)`: what a schedule
  takes of each resource, as plain data.** `from cudaq_pulse.summary import
  summary`; `summary(program)` of a scheduled kernel returns a `dict` with the
  program's length in clock cycles, its pulses, the most drives and readouts
  at once by kind against the control system's (`lanes`), and per resource a
  tuple of small dicts: `lines` (ordered by qudit and role, each with its
  `line` number: pulses, busy and idle cycles, tones, waveform samples),
  `detectors`, `links` (calls, slots held at once, least slack of an answer)
  and `loops` (trips, period, and each line's period and busy cycles in a
  round; a loop stays one entry however often it runs). Two schedules of a
  kernel compare with `==` or a comprehension. The length, whether the timing
  can move, and the links' figures are read from `duration`, `timing`,
  `controller_usage` and `classical_report()`. `summary(compiled, *args)` is
  `summary(compiled.lower(*args))`, and where the control system refuses the
  schedule and `lower` raises `ControllerLimitError`, it is the refused
  schedule's summary; `lower` raises as before.
- **`ControllerLimitError.exceeded`: the limits a schedule is past, as
  data.** One dict per limit, place and line (`where`, `limit`, `line`), with
  how many violations it has (`count`), the `value` furthest past its `bound`
  in `unit`, and the first `cycle`; a rolled loop's entries are counted from
  its body, so there are as many however many rounds it plays. The entries
  are read from the texts of the violations the first time `exceeded` is
  asked for, and kept: a `lower()` that refuses a program makes none, and an
  error pickled before that read reads the same entries; entries set on
  `exceeded` are kept in place of those read. `where` is `controllers[i]`
  for a controller's limit, and `controllers[i] (model)` for a controller
  with a model in a control system of several, as its violations name it
  (the one controller of a system is `controllers[0]`, with or without a
  model); `line` and `cycle` are those the texts name (`None` for a
  detector's, a shared line's or a clock's line; a line off its
  controller's clock steps is named by qudit only, so its entry has `where`
  `None`, one entry per line). A text no entry reads, such as one made by
  hand, still counts, in an entry whose fields are `None` but `count`. The
  summary's `exceeded` is the same, and its `violation_count` the number of
  violations, the sum of the counts (of a refused schedule, the length of
  `ControllerLimitError.violations`). The texts of
  `ControllerLimitError.violations`, `UsageReport.violations` and
  `controller.check()` are plain strings, as before. Importing the package,
  and compiling, lowering, exporting or checking a program, within its limits
  or refused, load neither `cudaq_pulse.summary` nor the module that reads
  the entries.
- **`scheduled.timing`: where a compiled program's timing is exact and where
  it can move.** A wait whose length is the answer of a classical call, and
  an answer of a `latency_mode="blocking"` function, let what follows them
  start later while the program runs. `ScheduledKernel.timing` lists each
  such point once per kernel line (`timing.breaks`, of
  `cudaq_pulse.compiler.TimingBreak`): its source file and line, what decides it,
  its bounds, how far it moves what follows, the lines it holds back (which
  move together and stay exact relative to each other), the lines with
  later operations that it does not hold (which keep their scheduled time),
  how often it runs and where it is first scheduled. `timing.exact` is
  whether there is none, `timing.reserved` the time the schedule keeps for
  each classical function's answers, and `timing.latest_end_cycles` the
  latest the program can end: the latest any of its lines can, each later
  by what the points that hold it back add. `print(scheduled.timing)` shows
  all of it. A loop is one row with its trips, read from the rolled
  program: the work does not grow with the trip count. The kernel lines are
  kept with the compiled program and pickle with it; a program read from
  MLIR text, and an answer waited for as long as it takes, have none, and
  such points are one row per function and the lines they hold. Programs
  without such a point are
  compiled, printed and pickled as before.

- **Simulation initial states.** `pulse.simulate` refuses non-finite or unnormalised state vectors and density matrices whose trace is not one.
- **Readout crosstalk.** `qs.replace(readout_crosstalk=[ReadoutCrosstalk(
  resonator_of=14, qudit=4, chi_hz=-20e3)])` states that a readout of qudit
  14 shifts qudit 4 by `chi_hz` per photon in qudit 14's resonator (level j
  of qudit 4 by j times that); a tuple gives the shift by qudit 14's level.
  `pulse.simulate` adds the shift while the readout plays and as its
  resonator rings down, with the photons the resonator's equation gives for
  each level of the qudit read out at the tone and amplitude played. A
  resonator without a stated `frequency_hz` sits at the tone its readout
  line starts the program at. An entry whose qudit read out has no
  `DispersiveReadout` with its `dispersive_shift_hz` and `linewidth_hz` is
  refused when the program reads that qudit out, and lowers nothing when it
  does not. The entries are checked, are part of the fingerprint, pickle and
  go in the system file. A system without any lowers and simulates as
  before.
- **`pulse.call`, a placed call of a function scheduled on its own.** In MLIR,
  `pulse.call @f(args) <{start_cycles = s, duration_cycles = d}>` runs `@f`
  at one start time, every timed op of `@f` keeping its start relative to
  the call's. Lines, tones, measurements and links cross as with
  `pulse.schedule_block`, and `f64` and `i64` arguments are values at the
  call. The callee records its length in `pulse.length_cycles`; a call lasts
  at least that long, and a call that lasts longer holds every line the
  callee plays on until its end. `pulse-verify` checks a module with placed
  calls, as IR another compiler writes, by writing the calls out: no call
  runs back into itself, a callee takes its lines and links as arguments and
  returns each line, tone and link in the order it takes them, a recorded
  length is where its last operation ends, and the written-out program
  passes every check a flat program does (an error inside a call is
  reported at the callee's operation). `pulse-expand-calls` writes placed
  calls out. The schedule passes do not place calls yet and refuse them with
  a message naming the callee; kernels with their own `schedule=` compile as
  before.
- **`pulse.leave_if`, the place where a loop is left at run time.** In MLIR,
  `pulse.leave_if %flag, %values... : types` stands directly in the body of
  an `scf.for`, anywhere in the round. When the `i1` flag is set the loop
  ends there and its results are the op's operands, one per value the loop
  carries, in their order; when it is not, the op gives the same values
  back and the rest of the round runs. The loop's constant bounds stay the
  most rounds it runs, and a loop holds at most one. The op round-trips in
  the custom and generic forms and in bytecode, and its verifier names what
  is wrong with one that is not directly in a loop, does not match the
  values its loop carries, is the second of its loop or takes time. Nothing
  schedules or runs it yet: the schedule passes,
  `pulse-unroll-classical-loops`, `pulse-simplify-control-flow`,
  `pulse-verify`, the lowering to the simulator and `pulse.load` each refuse
  a function that holds one, by name. No kernel emits it, and a program
  without it compiles as before.
- **`break` on a value known only when the program runs.** In a kernel,
  `if flag: break` directly in `for _ in range(budget)`, where `flag` is a
  measurement result or a boolean answer of a classical call, with or
  without `not`, traces to one loop of at most `budget` rounds with
  `pulse.leave_if` at the `if`: the flag, and each value the loop carries as
  it is there, which is what the names hold after the loop when it is left.
  The `break` may be anywhere directly in the round. The interpreter writes
  a `break` that nothing follows as a `return`, so a `return` that is the
  same instructions leaves the loop too. Refused, each by name: a loop
  short enough to be written out round by round (under the unroll
  threshold; `unroll_threshold=0` keeps every loop one loop), an arm that
  does more than leave the loop, a `return` that skips code after the loop,
  `for ... else`, a condition of several values (`and`, `or`, an `if`
  inside an `if`), a second `break` in the loop, a loop that cannot stay
  one loop (it reads its variable, changes a Python value from round to
  round, or runs over a list), the loop variable read after the loop, and a
  name first assigned after the `break` read after the loop. Compiling one
  is refused where its trace meets the `if`, unless the compilation says
  what to do with it (`loop_exit=`, below). A kernel is traced once: where the
  trace of a loop's round as one loop comes to such an `if`, that trace of
  the round is undone and the round is traced again as a loop that is left
  there; nothing outside the round is traced again. A kernel without such
  an `if` decodes and traces as before, a `break` on a Python value
  included: what handles one is loaded only when a trace comes to one.
- **What the kernel returned, for all shots.** A simulation with
  `shots_count` now holds what the kernel returned, `result.returned`,
  shaped as the kernel's `return` with a NumPy array of one entry per shot
  in place of each number: a tuple or dict the kernel returned stays a tuple
  or dict (`first, second = result.returned`), a list of numbers is one
  array with a row per shot, and a number known at compile time is the array
  that repeats it. A call of the kernel returns one shot's values as before.
  `returned` is worked out from `records` when read: nothing is computed or
  kept for it while the package is imported or a program is exported or
  simulated, and it is `None` for a kernel that returns nothing and without
  `shots_count`. A simulation whose window (`t_end`) ends before a
  measurement the kernel returns, or that chooses a returned number, raises
  `ExecutionError` naming that measurement when `returned` is read.
  `postselect` gives it for the shots it keeps, and pickled
  results and programs keep it. A kernel may now also return a number that
  measurements made at its top level chose (`n = (1 if a else 0) + (1 if b
  else 0)`; it was refused as "computed from a float parameter"), and a
  dict of measurements (a call handed back the trace's values under its
  keys). Not part of this: `emulation.emulate`, and a measurement or a
  count made in a loop or branch.
- **The -1 entries of `records`.** `records` holds -1 wherever a shot took
  no measurement: a round after it left a loop, an arm of an `if` it did
  not take. The kernels guide says so and gives the NumPy lines that read
  around them (`records != -1`, `np.ma.masked_equal(records, -1)`,
  `row[row != -1]`).
- **`loop_exit="run_out"`.** A loop that is left when the program runs
  needs a control system that can leave a counted loop early, and none can
  yet, so such a kernel is refused ("this loop is left when the program
  runs (line N), and the control system cannot leave a counted loop early")
  unless the compilation says what to do instead: `pulse.compile(kernel,
  loop_exit=...)`, or `@pulse.kernel(loop_exit=...)` for every compilation
  of the kernel that does not give its own. With `"run_out"` the loop runs
  its whole budget: once it is left, the rounds that remain do nothing and
  take the time they would have taken, so the program always lasts as long
  and what follows the loop starts at one time. The names hold after the
  loop what they held at the `break`, and a readout of a round that did not
  run has no outcome (-1 in the simulation's records, as for a readout in
  an arm of an `if` the program did not take). In MLIR this is
  `pulse-run-out-loops`: the `pulse.leave_if` becomes a bit the loop
  carries, false as the loop begins and set where the flag is set, with
  everything the loop does under it. The simulation follows a bit that a
  loop carries. `"host"` is named and not available yet. A compilation
  with `loop_exit=` keeps every loop of the kernel one loop, as
  `unroll_threshold=0` does, so a short loop is left too, at any budget;
  another `unroll_threshold=` with it is refused. A short loop elsewhere in
  the kernel is then listed as a loop where it was written out round by
  round: the program lasts as long and simulates the same. The choice is
  the first of the compilation's passes, so `replace_idle` and unit
  warnings keep it. `pulse.compile` runs two more bytecodes for the
  keyword.
- **`python -m cudaq_pulse --version`.** Prints `cudaq-pulse <version>`
  using `cudaq_pulse.__version__` and exits with status 0 without requiring
  `--quantum-system`, and lists `--version` in `--help`.
- **Challenges.** A `challenges/` folder with three starter problems, each with a
  statement, a scorer and reference solutions: find a pi pulse of half the
  calibrated length, measure a hidden qubit's T1 from shots, and find a
  pulse's error by randomized benchmarking. A scorer loads a submission in a
  process of its own and plays the pulses it reports itself, so the rules,
  the tally and any hidden value stay out of a submission's process. The
  folder is not part of the package or the built pages.
- **Three more challenges.** `challenges/` gains three starter problems:
  make a five-qubit parity check finish sooner without changing its
  circuit, on a control system that plays two readouts at once; find the
  five mistakes in a kernel, scored on what it plays for cases the scorer
  draws; and bring a qubit in an unknown state to its ground state within
  1200 ns with a measurement and a conditional pulse, scored on states only
  the scorer knows. As for the first three, a submission is loaded in a
  process of its own, and the scorer checks and plays the pulses it reports.
  All six scorers now share one exchange with that process: it runs in a
  session of its own with a time limit, what a submission prints or raises
  is shown on marked lines, a scorer loads and uses all it needs before it
  starts a submission, and a seed that is not a whole number gets the usage
  line. `challenges/README.rst` says what a scorer reads and what it cannot
  check.
- **Idle replacement.** `pulse.compile(k).replace_idle(pulse.IdleReplacement(fill,
  threshold=100 * pulse.ns))` is the compiled kernel with the kernel
  `fill(qudit, window)` written into each idle window of its schedules: a
  stretch of at least the threshold in which a qudit's drive line has no
  operation, none of its tones plays and its own readout does not run, such
  as the time a data qudit spends idle while an ancilla is read out (a
  kernel's own `wait()` is an operation, not a window). A fill shorter than its
  window is centered with waits (`align=`), a longer one is an error; windows
  in loops are filled in every round and the loop stays rolled. Every
  operation of the kernel keeps its start and the program its length under
  every schedule policy, which compiling checks; under `rcp` and `alap_rcp`
  a window whose fill would move another operation for lack of a drive lane
  is left unfilled. `ScheduledKernel.idle_windows` lists each window with
  what was done there or why it was left alone, and
  `IdleReplacement(None, threshold=...)` only lists them. In this version a
  fill drives and waits on its own qudit's drive line. A kernel whose idle
  windows are not replaced compiles exactly as before.
- **Exposure.** `ScheduledKernel.exposure` reports what a schedule does to
  each qudit over time: per qudit and per outermost loop, the cycles of one
  round in which the qudit is driven, read out and idle, the number of
  rounds, and the decay and dephasing probability of one round's idle time
  at the qudit's T1 and T2 star. Loops stay rolled, so it costs the same for
  two rounds as for a million, and it reads a program from `pulse.load` as
  it reads a compiled one. A row is marked where the schedule does not fix
  its figures. Programs that do not read it are unchanged and load none of
  it.
- **Error codes.** Every `CompilationError` has a `code`, a
  `pulse.ErrorCode` (`unknown_name`, `wrong_argument`, `runtime_value`,
  `invalid_duration` and the others listed under Errors), so a program or
  tool can act on the kind of error without reading the message. `fix`
  holds what the message says to write instead, `did_you_mean` the name to
  write in place of a misspelled op or line method (`drve` names `drive`,
  `get_calibraton` names `get_calibration`), and `location`, for an error
  raised while a kernel is traced, the kernel line: a `Problem` with its
  `file`, `line`, `source` (new: the line's text), function and, for a
  misspelling, the misspelled name as `value`. Messages read as before; a
  few that gave no fix now give one (`drive(q, ...)` says to pass
  `get_drive_line(q)`, `shift_phase(line, ...)` to pass `line.tone`).
- **Unit warnings.** `pulse.compile(k, unit_warnings=True)` issues a
  `pulse.UnitWarning` at each kernel line that gives a duration, wait,
  `sigma`, DRAG `beta` or flat-top `width` as a bare number (clock cycles:
  `square(20, a)` is 10 ns at 2 GHz), or a frequency far below the quantum
  system's carriers (`shift_frequency(tone, 5)` is 5 Hz). Times with
  units, `0`, `round_duration` counts and calibrated pulses are not
  warned. It is off by default, does not change the program, and a
  compilation without it checks nothing.
- **Minimum pulse length.** `Controller(min_pulse_cycles=...)` states the
  shortest drive or readout a controller plays, in its own cycles, as some
  instruments require a minimum pulse length. Compiling checks it like the
  other limits: a shorter pulse is a `ControllerLimitError` naming its line,
  start and length, also in rolled loops and on each controller of a
  control system. The default, 0, is no limit, and the export lists the key
  among the limits only when it is set, so existing programs and exports
  are unchanged.
- **Maximum pulse length.** `Controller(max_pulse_cycles=...)` states the
  longest drive or readout a controller plays, in its own cycles, as some
  instruments cap a pulse's length. It is checked wherever the minimum is:
  a longer pulse is a `ControllerLimitError` naming its line, start and
  length, also in rolled loops and on each controller of a control system.
  The default, `None`, is no limit, it may not be below `min_pulse_cycles`,
  and the export lists it among the limits only when it is set, so existing
  programs and exports are unchanged.
- **Reading calibrations.** `PhysicalQudit.calibrations` and
  `Coupling.calibrations` give the calibrations a qudit or coupling
  publishes, read-only and keyed as `calibrations=` takes them (by
  `pulse.gates.Gate`, or `(gate, transition)`), so a calibration step can
  change one and keep the rest: `q.replace(calibrations={**q.calibrations,
  pulse.gates.X: tuned})`. `get_calibration` still derives what is not
  published.
- **Conventions page.** The user guide's Conventions page states the
  units, time bases and signs a program depends on: bare numbers are clock
  cycles and frequencies Hz, the drive axis of a complex amplitude,
  `shift_phase(+phi)` as a virtual `Rz(+phi)` that turns later pulses by
  `-phi`, the frame of a simulated state, which way a virtual detuning
  moves Ramsey fringes (`|D - v|`), and that an exported `phase_rad`
  multiplies the samples by `exp(-i phase_rad)`. Each rule has a snippet
  that shows it; `tests/test_conventions.py` runs the snippets, checks what
  they print, and checks each rule.
- **Update buses.** `Controller(update_buses=[UpdateBus(drive_lines=[0, 1],
  cycles_per_update=8)])` (`cudaq_pulse.controller.UpdateBus`) states that
  a group of lines is retuned over one shared bus, one update at a time.
  An update is a frame update, or a drive or readout whose frequency, or
  whose phase other than as its tone runs on, differs from the one before
  it on its line. Compiling checks that updates on one bus start at least
  `cycles_per_update` apart, naming the bus, the lines and the times, on
  each controller of a control system; on one clock a rolled loop is
  checked at its first three iterations and its last two, which stand for
  every iteration. With `Controller(space_updates=True)` compiling spaces
  the updates instead: it holds the first update that clashes back on its
  line as little as it must and schedules again, until none clashes, and
  the checks, the export and the simulator all read the spaced program.
  The buses are wiring, given when a description is loaded. There are
  none by default and spacing is off, and the export lists both only when
  set, so existing programs and exports are unchanged.
- **An error code for kernels with their own schedule.**
  `ErrorCode.SCHEDULE_BLOCK` (`"schedule_block"`) is the code of the
  `CompilationError` that `schedule="rcp"` or `"alap_rcp"` raises for a
  program calling kernels with their own `schedule=`, and of the one
  `flatten_schedules=True` raises for a called kernel's
  `max_duration_cycles`. A tool that compiles programs it did not write
  retries with `flatten_schedules=True` on the code instead of matching
  the message. The messages read as before; `fix` holds their fix.
- **Phase gates.** `pulse.gates.Z`, `S` and `T` are virtual Z rotations by
  pi, pi / 2 and pi / 4. `get_calibration` gives each as a `VirtualZ`
  (`cudaq_pulse.quantum_systems.VirtualZ(phase_rad=...)`), derived on every
  transition where a quantum system publishes none, and `drive(line, it)`
  plays it as `shift_phase(line.tone, phase_rad)`: no pulse and no time.
  The operations guide's new "Phase frames and virtual Z gates" section
  gives the sign convention and why a simulated state is in the frame.
- **Qudit tunings and coupling controls.** A qudit and a coupling say what
  a baseband control does to them, as fields:
  `PhysicalQudit(..., tuning=f)` and `Coupling(..., control=g)`, where `f`
  and `g` are any callables of the amplitude of a pulse on the coupling
  line (an offset from the idle point, signed); by position, a qudit's
  tuning is its fifth argument (`PhysicalQudit(0, 5.0e9, 50.0, 30.0, f)`)
  and a coupling's control and charge coupling follow its operator
  (`Coupling((0, 1), 4.0e6, {}, None, g)`); the arguments taken by position
  before keep their places. A coupling given `operator=` takes a control
  too (`Coupling((0, 1), 0.0, operator=f, control=g)`): a pulse on its
  coupling line adds `2 pi (g(A) - g(0)) (O + O^dagger)` at baseband, each
  part of `O` turning in the qudits' references as its static term does; it
  takes no charge coupling. A tuning gives the
  qudit's 0-1 frequency in Hz, or the frequency and the anharmonicity as a pair; a
  control gives the pair's exchange in Hz, and at amplitude 0 the
  coupling's `strength_hz`, which the system checks when it is built
  (within 1 Hz; a `QuantumSystemDefinitionError` at `couplings[i].control`).
  `Coupling(..., charge_coupling_hz=g_c)` is a pair coupled through
  charge, whose exchange its qudits' tunings make, so both have a tuning;
  a coupling has a control or a charge coupling, not both. A callable that
  takes an array is called with a pulse's samples at once, one that takes
  a number at each sample. The ready-made callables are in
  `cudaq_pulse.quantum_systems.tuning`: `FluxTuning` (a flux-tuned
  transmon; called, it gives the frequency and the anharmonicity, and
  `frequency_at`, `anharmonicity_at` and `amplitude_for` read it),
  `ExchangeControl` (an exchange tabulated against the amplitude; `at`
  gives a `CouplingPoint`) and `Table` (any value tabulated against the
  amplitude), each checked when it is given and naming its `source`. A
  qudit or a coupling given one is of a class made from `PhysicalQudit` or
  `Coupling` when that value is first given; one given none is built,
  compared, printed and pickled by the code it always was. Two systems are
  equal when their tunings and controls are the same objects, or
  ready-made ones of equal values. A system whose qudits give an `Offset`
  or no frequency has tunings and controls too and keeps its
  `frequency_frame`; it has no charge couplings, which are made through
  the qudits' frequencies in Hz. `frames="bare"` carries through. System
  files list the ready-made callables under `tunings`, `controls` and
  `interactions` (charge couplings); `as_dict()` refuses a function,
  naming its path (`qudits[0].tuning`) and what to do, and a pickle
  refuses a function it cannot name (a lambda, a function made in another
  function). A calibration gives its qudits their tunings: a system built
  with a calibration (`pulse.quantum_system(..., calibration=...)`,
  `transmon_surface17(calibration=...)`) gives each qudit whose circuit the
  calibration holds the `FluxTuning` of that circuit, and each pair it
  calibrates of such qudits its g_c as `charge_coupling_hz`, so a kernel
  that drives their coupling lines uses the calibration's circuits. They
  are made when first read: such a qudit or coupling holds which
  calibration made it and is otherwise built as before, and a system built
  again with the same calibration takes what it built before. What a
  calibration gives stays with the qudit and the coupling: a variant
  (`replace(layout=)`, `clock_ghz=`, `control_system=`), a system built
  from the qudits and a relabelled qudit keep the calibration's circuit,
  and a pickle and a system file hold the tuning and g_c themselves (a
  system file under `"calibrated"`, with the calibration's fingerprint), so
  they read back equal, with the same fingerprint, without the
  calibration. The circuits and g_c a system's qudits and couplings read
  are part of its fingerprint: systems whose qudits read other circuits
  are unequal. On `transmon_surface17` with its shipped calibration the
  system, its fingerprint, its pickles and its system file are what they
  were; a qudit of the same values at its index has the same tuning,
  whatever its label and metadata, and a qudit changed in any other value
  has none unless a calibration gives it one; the true qudits and couplings
  of a system at a drift age keep the calibrated ones' tunings, controls
  and g_c. Nothing
  compiles, schedules, exports or simulates differently.
- **Coupling lines in a kernel.** `get_coupling_line(*qudits)` fetches the
  line of a control of the quantum system, of one qudit the line that tunes
  it and of two the control of their coupling, and `drive(line, waveform)`
  plays a real waveform on it at baseband, with no tone:
  `drive(get_coupling_line(a), square(60 * pulse.ns, amplitude))`. The
  amplitude is what the control receives (flux quanta from the idle point
  for a `FluxTuning`), signed. `wait` and `sync` take the line, and every
  schedule (`asap`, `alap`, `rcp`, `alap_rcp`) treats it as a line of its
  own, in rolled loops and measurement-conditioned branches too. The line
  must exist (the line of a qudit that a call binds, a parameter
  annotated `Qudit`, is refused in a kernel with no control system, where
  nothing checks it when the qudit is bound): the quantum system has
  the control of exactly those qudits (the qudit's `tuning`, the coupling's `control`), and a control
  system, when one is given, has a `CouplingLine` that acts on exactly
  them; the error names what is missing and the lines that reach the
  qudits. In the IR
  it is a `!pulse.coupling_line` from `pulse.get_coupling_line`, and
  a pulse on it is a `pulse.drive_baseband`, which has no tone (a kernel
  still writes `drive`, and `pulse.drive` is unchanged); a module that
  holds a coupling line says so with the unit attribute
  `pulse.coupling_lines`, which the passes ask once; a waveform that may
  have an
  imaginary part is a `CompilationError`, at the kernel's line where the
  kernel says so and from `pulse-verify` otherwise. A tone on it,
  `line.tone`, a phase or frequency change of a tone, a readout or a
  calibrated pulse on it are
  errors that say so. `lowered.lines` lists a compiled kernel's lines in
  the order `ScheduledEvent.line` numbers them, each a
  `cudaq_pulse.compiler.Line`: its `index`, `role` (`"drive"`,
  `"readout"`, `"coupling"`) and `qudits`, the `controller` that plays it
  with the `output_qudits` its output reaches (every qudit of a shared
  `DriveLine([0, 1], ...)`) and its `delay_ns` (`None` without a control
  system; the repr leaves out what is `None`), and for a
  coupling line the `component` it reaches (the qudit's `tuning` or the
  coupling's `control`) and the `amplitude_per_volt` and
  `max_volts` its `CouplingLine` declares. The table is made when it is
  asked for; a program whose lines are never asked for does nothing for
  it. The row of a broadcast drive line names the lowest of the line's
  qudits, as its events do, and `output_qudits` lists them all.
  `lowered.exposure` counts a pulse on a coupling line as
  `coupling_cycles` of each qudit the line reaches, in a `coupling`
  column of its own that the table shows where a row has some: it is not
  drive time and not idle time. A program that holds a coupling line
  compiles for a control system (see "Coupling lines of a controller") and
  is not exported: `export_to_controller` (formats 1 and 2) and
  `export_to_emulator` raise an `UnsupportedError` that says a backend is
  to read it through the typed walk of the scheduled program.
  Not yet
  either: its emulation (`classical.emulation.emulate`
  raises `UnsupportedError`), its operator forms (`lowered.mlir("qop")`,
  `"cudm"`, `"llvm"`, which `simulate` does not need for it), its
  `summary()`, which says so in its own words, and the
  calibrated gate of a coupling as one call, and, in the same program as
  a coupling line, a classical call, a kernel with its own `schedule=`
  (compile with `flatten_schedules=True`) and a value a measurement
  selects at run time (each an `UnsupportedError` that says so, even
  when the line is never used). A placed
  call (`pulse.call`) may stand beside a coupling line of its caller. A
  coupling line does not cross a call (the call's own check refuses it
  as an argument and as a result), and a function that a call runs
  fetches and plays on none yet (an error of `pulse-verify`). Idle
  replacement (`replace_idle`) counts a pulse on a coupling line as each
  qudit the line reaches being busy, as the qudit's own readout is: an
  idle window ends where the pulse starts, and the rest is filled; a
  fill itself plays on its qudit's drive line only, and one that fetches
  a coupling line is a `CompilationError`. Beside none of those, a coupling line that
  is fetched and never used is dropped as any unused line. Programs without coupling lines compile, schedule
  and export as before.
- **Simulating a pulse on a coupling line.** `simulate` plays a pulse on
  a coupling line with what the simulated quantum system says of the
  control: on the line of one qudit, its tuning moves the qudit's
  frequency and anharmonicity at each cycle of the pulse; on the line of
  a pair, its control changes the pair's exchange. The integrator's step
  is shortened where a pulse moves a frequency fast. On the CPU backend;
  the GPU backend and a qudit that a call binds are `UnsupportedError`
  for now. The schedulers place a pulse on a
  coupling line on its controller's grid among several controllers, or on
  the line's own timestep, and its `delay_ns` later.
- **Coupling lines of a controller.**
  `controller.with_coupling_lines([...])`, or
  `pulse.Controller(..., coupling_lines=[...])` as it is made, gives a
  controller the outputs that play a baseband waveform on a control of the
  quantum system, each a `cudaq_pulse.controller.CouplingLine` named by the
  set of qudits it acts on, in any order: `CouplingLine(0)` is the line of
  qudit 0's own tuning and `CouplingLine((1, 2))` that of the control of
  the coupling of qudits 1 and 2. `amplitude_per_volt` converts volts at
  the output to the amplitude at the device, `max_volts` is the most the
  output plays, `max_volts_per_ns` the most it changes in one ns (either
  of the two needs `amplitude_per_volt`, else an `InvalidValueError`), and
  `delay_ns` is the line's delay. A quantum system
  refuses a line that reaches a qudit with no tuning, a pair with no
  control of its own (for a pair coupled through charge, naming the lines
  that reach its qudits), three or more qudits, or what
  another line already reaches, naming the line and the fix. The result
  is a `Controller`, of a class made from `Controller` that holds the
  lines (`controller.coupling_lines`); `Controller(...)` itself takes no
  such argument, and a controller without lines builds, prints, pickles
  and exports as before. System files keep the lines, and `as_dict()` of
  a controller that has lines lists them under `coupling_lines`. The
  `limits` of an export hold none: an export for a controller that has
  coupling lines is, byte for byte, the export for the controller without
  them.
  A controller checks its lines where it is built (each a `CouplingLine`,
  no two on the same qudits); they are a set, kept in the order of their
  qudits.
- **A program that holds a coupling line compiles for a control system.**
  The controller that declares the line schedules it, with its delay, and
  checks it against its limits as it checks a drive line: its timestep and
  sample rate, instruction spacing and `min_idle_cycles`,
  `min_pulse_cycles` and `max_pulse_cycles`, its waveform memory, and with
  its other lines `max_pulses`, `max_instructions`, `max_program_duration`
  and `feedback_latency_cycles`. A `CouplingLine` may state its own
  `sample_rate_ghz`, `cycles_per_timestep` (the line is then scheduled on
  it), `min_idle_cycles` (`0` for pulses back to back),
  `min_pulse_cycles`, `max_pulse_cycles` and `waveform_memory_samples`, in
  place of its controller's; system files keep them.
  `Controller.max_amplitude`, `Controller.max_slew_per_ns` and the limits
  of a tone never bind a coupling line, and a pulse on one takes none of
  the drives a control system plays at once. The line's own `max_volts`
  and `max_volts_per_ns` are checked through `amplitude_per_volt`; an
  amplitude a float argument sets, with each call's values. A program past
  a limit is a `ControllerLimitError` naming the line
  (`line 0 (coupling of qudit 0): the drive at 0 reaches 0.596154 V; the
  line plays at most 0.5 V (CouplingLine(0).max_volts; 0.31 at 0.52 per
  volt)`), and `controller.check` checks it. `lowered.lines` shows the
  line's `controller`, `output_qudits`, `delay_ns`, `amplitude_per_volt`
  and `max_volts`. A controller's `supports` is asked of a pulse or wait
  on a coupling line. Still refused, by name: its exports, and, compiled
  for a control system, a qudit that a call binds beside a coupling line,
  a controller with `update_buses` that plays the program, any controller
  of the system with `space_updates=True` (spacing runs before the check
  and walks the whole program), and, where its check walks every
  execution (below), a program of more than 2,000,000 pulses, readouts,
  waits, syncs and tone changes, each loop round and both arms of a
  measured `if` counted.
  Programs without coupling lines compile, check and export as before.
- **A long kept loop beside a coupling line is checked from a few of its
  rounds.** The check of a program that holds a coupling line reads a
  rolled loop whose rounds repeat as the check of any other program does:
  its events once, each limit of the coupling lines (volts and volts per
  ns across pulses and the loop's back edge, the line's timestep, sample
  rate, spacing and pulse lengths, waveform memory, `max_pulses`, a shared
  memory, `max_program_duration`, feedback latency and `supports`) from
  its first round, its second standing for every round between the first
  and the last, and its last, every round counted. A loop of 1e8 rounds
  with pulses on a coupling line in a measured `if` compiles and is
  checked in milliseconds and a few tens of MB, where its walk of every
  round took about 22 us and 2.5 KB a round and was refused past 2,000,000
  records; violations past 10,000 are built when read, as for any program.
  The check walks every execution, up to the 2,000,000 records above,
  where the check of the other limits does (as the slew check of a drive
  line does for a loop that changes a tone), and where the coupling lines'
  rounds cannot be read from a few of them: a loop's rounds overlap in time
  on a coupling line, another pulse on the line plays while its later
  rounds run, a loop moves a coupling line by other than whole timesteps or
  controller cycles, a later round is checked otherwise than the second, a
  pulse on a coupling line in a loop has no start yet, or a measurement
  read on another controller must be compared with more than 10,000
  violations of the rest of the check. The refusal says which.
- **Post-selection.** `SimulationResult.postselect(keep)` is the result
  over the branches the test `keep` accepts (a function of a `Branch`, as
  `lambda b: b.answers("herald")[-1]`): their state, normalized, their
  probabilities divided by the kept total, which is the new result's
  `acceptance`, and the shots that took them in `records`. Every other
  result has an `acceptance` of 1.0.
- **Validating controllers with long minimum pulses.** `backends.validate`
  makes every pulse and wait of its corpus the fewest whole times as long
  that the controller plays: no shorter than its `min_pulse_cycles`, and
  on its lines' timestep and sample rate. A controller whose shortest pulse
  is 64 cycles had 14 of the 16 programs skipped; it now has them all
  checked, with 16-cycle pulses lasting 64. On a controller that plays the
  corpus as written, the corpus, its exports and every report are as
  before.
- **Validating branches on slow feedback.** `backends.validate` runs the
  corpus's `branch` program on a controller with a feedback latency
  (`feedback_latency_cycles`) instead of skipping it: the pulse on the
  readout's outcome waits for the latency, as every schedule now does.

- **Where exported samples are taken, and what `phase_rad` counts.** The
  controller backends guide states that sample `k` of a shape is its
  envelope at the start of that sample, and a `custom()` envelope's at its
  middle, so a backend whose instrument evaluates shapes at the middle of
  each sample knows to delay them by half a sample. The Conventions page
  states that an event's `phase_rad` is the tone's phase in the frame that
  turns at the line's own frequency from the start of the shot, so it
  includes the phase a detuned tone gains, not only the phase shifts
  before it. Nothing changes in the export.
- **Waveform explorer.** The operations guide has an interactive plot of
  the built-in waveforms next to its waveform table: sliders for each
  constructor's arguments, the `wf_*` combinations, an optional modulated
  drive in the qudit's frame after `shift_frequency` and `shift_phase`, and
  DRAG's suggested `beta = -1 / alpha`. It prints the call that makes the
  plot, in clock cycles with the ns beside them; a test compiles every
  call it prints and checks its samples against `sample_waveform`. Readers
  without JavaScript see a static figure. The new example
  `29_waveform_envelopes.py` prints and plots the samples of every
  built-in envelope.
- **Native line frequencies in the controller export.** Each line of
  `export_to_controller()` now has `native_frequency_hz` (format `/1`) or
  `native_frequencies_hz`, one per qudit (format `/2`): the frequency of
  the line's own tone, at which every shot starts its frame and from which
  a retuned tone's `phase_rad` advances. A backend whose line plays several
  frequencies no longer needs the quantum system to find it. The key is new
  within both formats, so the format names are unchanged; `unroll` carries
  it, and a kernel with qudit parameters gives it as the slot's symbols
  instead, as before.
- **Animated tutorial figures.** T-State Injection plays its tomography
  axes one at a time, its heralded loop once per answer with a playhead,
  and the branches post-selection keeps one readout at a time. Adaptive
  Calibration moves its estimator's distribution from the prior to where
  a readout of 1, or of 0, takes it, and Simulating on a GPU steps through
  its program's lowering one stage at a time. Each plays
  once while it is in view, with Pause and step buttons, and its data
  comes from what the page compiles and simulates. Readers without
  JavaScript, or who ask for reduced motion, see the still frame.
- **Whether a program was scheduled again.** `ScheduledKernel.rescheduled`
  says whether a call's float values set a wait length, so its times come
  from scheduling the module again with them bound; it is `False` for a
  call whose values move no op, which keeps the module's times.
  `ScheduledKernel.rescheduled_for_line_delays` says whether the module was
  compiled again with only other line delays, scheduling its kernel's
  earlier trace again instead of tracing it, and holds for its calls too. A
  call of such a module whose values set a wait length is both. A loop that
  compiles each round, as after a line-delay calibration, can check which
  path each round took. Both are read-only, reading them does no work, and
  copies and pickles keep them.

- `UdpChannel` and `InProcess` print what they're set up with:
  `UdpChannel(('127.0.0.1', 50123), slot_bytes=65536, timeout_s=2.0)` and
  `<InProcess serving decode, estimate>`.
- **Doctor lists the controller backends.** `python -m cudaq_pulse.doctor`
  prints the installed controller backends next to the quantum systems
  (`none` when there are none), so the advice in `--system` to run the
  doctor for them is true.
- **Control systems compared, and a page for the built-in chip.** A new
  tutorial, One QPU, Several Control Systems, puts five control systems
  under `transmon_surface17`, each defined on the page: one controller with
  fast or slow feedback, a controller per readout feedline, separate drive
  and readout modules (refused without a shared reference clock, with the
  compiler's message), and a limit of six drives at once. It compares the
  length of an active reset and of one surface-code round, the reset's
  ground-state population, and the error a data qubit picks up while it
  waits for a round; `examples/30_control_systems_compared.py` is the same
  comparison as one file. A new user guide page, The transmon_surface17
  Quantum System, shows the chip's layout and couplings, its frequency
  plan, its readout feedlines, its coherence, its calibrated gates and what
  the simulator models of each, and one error correction cycle. Its
  numbers, tables and figures are written from the system by a script, and
  a test fails when the page and the system differ.
- **A shared drive line in the validation corpus.** `backends.validate` runs
  two more programs: both qudits driven at once with the same envelope on
  one drive line reaching both (`DriveLine([0, 1], max_concurrent_tones=2)`
  in place of the controller's drive lines), then read out on the
  controller's own readout lines. `shared_drive_line_two_tones` runs on the
  corpus's system, whose qudits differ in frequency, so the line plays two
  tones; `shared_drive_line_one_tone` runs on a system whose two qudits
  share a frequency, so a backend whose line plays one tone for all its
  qudits has a program it can emit. A backend with a drive line per qudit
  refuses both, which counts as before. Every backend's report has two
  more lines per format it reads.
- **A drive of no stated modality.** `Drive(amplitude_scale_rad_per_ns=...)`
  states the Rabi rate of a pulse of amplitude 1 for a qudit whose drive is
  not a microwave one, or whose modality the system leaves unsaid: the
  field moved from `MicrowaveDrive` to its base, `Drive`, which can now be
  given as a qudit's `drive`. The simulator and the derived calibrations
  read it as they read a `MicrowaveDrive`'s, which keeps working unchanged,
  and a system file holds it as `{"kind": "drive", ...}`. A subclass of
  `Drive` the simulator has no model for is refused, as before; one with
  fields of its own now states them in `_fields`.
- **Loading a scheduled function.** `pulse.load(module, entry=..., qudits=...)`
  turns a scheduled function of a Pulse-dialect module that another compiler
  wrote (assembly or bytecode) into a `ScheduledKernel`, as `kernel.lower(...)`
  returns. The schedule is kept as written, verified on its qudits and
  control system and checked against what the controllers can play (a
  control system with line delays or program limits is refused for now);
  `qudits` gives the qudit of each argument and the lines
  get that quantum system's frequencies. A loaded function may hold loops,
  branches and calls of classical functions: these are read from the module's
  `classical.callable` declarations, travel on the control system's links
  (found by the name the module gives them, or by `links=`), take the
  control system's dispatch keys as for `compile`, and are checked against
  their latencies, and `classical=` gives declared
  functions for them, whose types must agree and whose latency and
  implementation replace the module's. CUDA-Q QEC's decoder messages in a
  module (`enqueue_syndromes__3_2`, `get_corrections__3_1`) are read as a
  kernel's calls of them are compiled. A placed `pulse.call` of another
  function of the module is written in place.
  kernel's calls of them are compiled. A call of another function of the
  module that states its start (`pulse.start_cycles`, provisional) is written
  in place.
- **Bytecode states the dialect source it was written with, and `pulse.load`
  refuses one written with another.** MLIR bytecode holds an operation's
  properties by position, in the shape the writer's copy of the dialect
  gives them, so bytecode read with dialects of another shape can be misread
  without an error: a start read as a duration. The bytecode this package
  writes (a pickled program's module) and the bytecode of
  `cudaq-pulse-opt --emit-bytecode` now state the source of the Pulse and
  Classical dialects in their producer string, as
  `cudaq-pulse-dialects=<source>`
  (`cudaq-pulse cudaq-pulse-dialects=22.1.8-cf2faa24b237fcb9`): the LLVM
  version and a digest of the two dialects' definition files. `pulse.load`
  reads the producer string before anything else of the module and refuses
  bytecode that states another source than its own, naming both: give that
  module as assembly, which holds properties by name. Two sources are the
  same when their digests are equal and their LLVM versions have the same
  major and minor: bytecode from a writer built with another patch release
  of the same LLVM minor and the same dialect files is read, and a stated
  source that cannot be read as a version and a digest is refused. Assembly
  states no source, and bytecode that states none is read as before. A writer outside
  this repository states the source the same way: it runs
  `cmake -DROOT=<checkout> -DLLVM_VERSION=<version> -DOUTPUT=<file> -P
  cmake/write_dialect_source.cmake` on the checkout it is built from, with
  the version of the LLVM it is built with (`LLVM_PACKAGE_VERSION`), which
  writes the source as a C++ string, and puts
  `cudaq-pulse-dialects=<source>` in the producer string of its
  `mlir::BytecodeWriterConfig`, after its own name and a space.
- **Broadcast drive lines.** A drive line whose one tone reaches several
  qudits at once, as one antenna or beam over several, is declared on the line:
  `DriveLine([0, 1, 2], broadcast=True)`. A kernel gets it with
  `get_drive_line(q)` of any of its qudits or with `get_drive_line(a, b, c)`
  of all of them, and a drive on it drives every one; the line has one
  tone, so `shift_phase(line.tone, ...)` turns all of them. The tone is at
  the frequency the line states (`frequency_hz=`), which may be left out
  when its qudits share one; each qudit is driven off resonance by the
  difference from its own. The IR names the line by all its qudits
  (`pulse.get_drive_line %q0, %q1, %q2`), the simulator drives each of
  them, and both export formats write the line once, with `"broadcast":
  true` and its `qudits`, and one event per drive with those `qudits`. A
  backend must drive every qudit an event lists. A runtime qudit that takes
  a drive line cannot be bound to a qudit of a broadcast line (checked when
  it is bound), and `controller.unroll` and `load` do not take such a
  program or control system yet. `export_to_emulator` lists the line's
  `qudits` on its drives.
  Programs and control systems without a broadcast line are unchanged. See
  "Broadcast lines" in the controller backends guide.
- **Systems that do not state their frequencies.** A qudit may give its
  frequency as an offset from a reference the system's qudits share,
  `PhysicalQudit(1, Offset(1.5e8), t1, t2)` (`Offset` is a `float` that says
  what it is measured from), or leave it out, `PhysicalQudit(0, None, t1,
  t2)`, for a control stack that owns the carriers. With offsets, couplings
  and drives at another qudit's tone compute on the offsets, and every
  frequency of the system's programs is an offset from the shared
  reference. Without any, each tone's frequency is an offset from its own
  qudit's carrier (a line's tone is at 0 Hz), the system declares no
  couplings (an interaction is a `ResidualZZ`), and a drive at another
  qudit's tone is an error. `qs.frequency_frame` says which a system is:
  `"absolute"`, `"shared_reference"` or `"own_carrier"`; the exports' keys
  are unchanged. A system's qudits give their frequencies all one way,
  0 Hz is still refused, and a system file holds an offset as
  `{"offset_hz": ...}` and a missing frequency as `null`. Either kind of
  program compiles, exports and simulates as the same system with
  frequencies does, less the reference. What needs a frequency such a
  system does not state is an error that says so: a readout's
  `frequency_hz`, `simulate(program, quantum_system=other)` on a system of
  another `frequency_frame`, a `Calibration` of its couplings and parameter
  drift; a readout's `frequency_hz` is an `Offset` from the same reference
  with offsets, and not taken without frequencies. Without frequencies a
  line several qudits share counts each qudit's tones apart
  (`max_frequencies_per_line`). An `Offset` equals and is ordered against
  another `Offset` only. A system whose qudits give their frequencies does
  no more work than before.
- **A transition's frequency is the upper level's energy less the lower's.**
  `SimulationModel.transitions_hz` and `qs.transition_freq` no longer take
  its absolute value. For
  levels that ascend, which every shipped model's do, nothing changes; where
  frequencies are offsets, a qudit's 1-2 tone is its anharmonicity below
  its 0-1 tone, as it must be, and no longer above.
- **`controller.shape_known`.** `shape_known(waveform)` says whether every
  shape parameter of an exported waveform is known while the program
  compiles: what `shape_key(waveform) is not None` says, without building
  the key. A backend that refuses a waveform known only at run time asks it
  of each event. A list of samples that are all floats is not read one by one, so
  4,096 of them cost what 16 do, where the key takes the magnitude of each,
  divides each and rounds each. A waveform that has a key, or that is known
  only at run time, never costs more than its key in bytecodes, Python
  calls or calls of built-in functions. The answer, and the error for a
  waveform that is not well formed, are the key's.
- **CUDA-Q QEC 0.9 decoder calls.** `pulse.classical` and `pulse.load` take
  `cudaq_qec.qec.enqueue_syndromes_mapped` and `get_logical_measurements`,
  which cudaq-qec 0.9.0 released, so a kernel can end a shot with a FINAL
  syndrome mapping row and read a task-graph decoder's logical
  measurements. Simulation and emulation answer them through the 0.9
  simulation library. With an older one the other three calls work as
  before, and a logical read, or a mapped enqueue with a mapping id other
  than 0, says it needs cudaq-qec 0.9.0.
- **A qudit of many levels with no anharmonicity is checked as an
  oscillator.** Physics tests compare such a qudit with closed forms: a
  resonant drive takes the vacuum to a coherent state, `t1_us` is the loss
  of one photon at a time, an exchange coupling to a transmon gives the
  dispersive shift, a `residual_zz` entry with a two-level qudit reads the
  photon-number parity, and a resonant coupling to a qubit gives the vacuum
  Rabi oscillation of each photon number. The simulation page says what is
  checked, and what the library does not do for such oscillators. The
  simulator is unchanged.

### Changed

- **One `cudaq-pulse` wheel per CPython version: 3.12, 3.13, 3.14 and 3.15.**
  They replace the one abi3 wheel per platform, so the extension is built
  against the full C API and reads lists and tuples in place, which a
  kernel's call guard does on every warm call. The free-threaded 3.14t
  wheels are unchanged.
- **`Link` and `Processor` print only what is not a default.** A `Link` with
  one field set printed all seven, and a `Processor` with two fields set
  printed all fifteen, again inside every `controller.usage(...)`. A `Link`
  now reads `Link(fixed_ns=4)` and a `Processor`
  `Processor(links=('controller',), clock_ghz=0.25)`: the fields whose value
  differs from the default (or from what the field's `default_factory`
  makes), in field order, and for a `Processor` always `links`. It is built
  from the dataclass fields when called, as the `Controller` and
  `ControlSystem` reprs are, so a field added later is covered, and
  `eval(repr(x)) == x` holds where the fields' own reprs allow. Equality,
  hashing and pickling are unchanged (#892).
- **`qs.qudits` prints a readable repr.** It reads `<17 qudits of
  transmon_surface17>` (`<0 qudits>` for a system with none), one line for any
  number of qudits, in place of Python's default `object at` text.
- **A small job's first run in a process does less work.** An idle
  replacement with no control system no longer imports the control
  systems' module. Each operation an idle replacement's trace records reads
  where the innermost kernel is, not every frame being traced, so traces
  that fill idle windows (and the compiles that run them) take less time.
  What every program, schedule, export and error says is unchanged. The perf
  gate counts a new case, `first_idle_replacement`: a small job's first
  idle replacement in a process, never warmed.
- **`examples/03_t1_t2_dissipator.py` asserts what it prints.** Each T1
  population is within 0.01 of the decay it prints beside it, the Ramsey
  populations fall towards 0.5 without crossing it and the echo populations
  rise towards it, so a change that broke the dissipator fails
  `tests/test_examples.py` instead of only changing the numbers (#900).
- **An idle replacement traces each fill once per qudit and window length.**
  A fill not aligned at its window's start was traced twice in each window,
  once to learn its length and once to write it, and a window of a length
  the same qudit had already been filled at was traced again. The calls a
  fill's trace gives the program are now recorded, and written again for
  the next window of that qudit and length (and, for a staggered rule, its
  colour) in the same trace. A fill that drives or waits on another
  qudit's line, calls something that may give another result each time
  (`next()`, a list's methods, a function of its own), reads a global or
  captured value that can change (a list, a dict), sets one, or does
  anything but give the program those calls is traced each time, as
  before; and after the program calls a function of its own (which may
  rebind what a fill reads), every fill is traced again. Every program is
  the one tracing the fill each time gives.
- **`examples/04_hahn_echo.py` asserts that each echo is scheduled for the
  duration it works out.** It printed the expected and the scheduled length of
  the Hahn and CPMG-4 echoes side by side and checked neither, so a scheduler
  change that added a gap still passed `tests/test_examples.py` (#901).
- **`compile()` and `@pulse.kernel` raise `InvalidTypeError` for an option of
  the wrong type.** A `passes` entry that is not a `str`, a non-`int` or
  `bool` `unroll_threshold` or `max_traced_operations`, a `loop_exit` that is
  not a `str`, and a `flatten_schedules` or `unit_warnings` that is not a
  `bool` were an `InvalidValueError` or, for the last two, accepted (`"no"`
  counted as `True`). A value of the right type out of range is still an
  `InvalidValueError`, and the messages are unchanged.
- **Compiling costs the same on any machine from 4 hardware threads up.**
  Each MLIR context the compiler makes ran its passes on threads of its own,
  one per hardware thread, and its first compile copied the pass pipeline
  once per thread: 128 copies on a 128-thread machine, made again each time
  a context is replaced (every 256 modules by default). Every shared compile
  context now runs its passes on one pool of at most 4 threads, shared by
  the whole process and kept for the contexts that come after, so the first
  compile does the same work on any machine with 4 or more hardware
  threads, and a module of many functions is still scheduled on several
  threads. A forked child runs on a pool of its own. The JIT and the text
  lowerings to QOp and cuDensityMat, whose passes each work on one thread,
  run in a context of the calling thread's own with no threads at all.
- **`pulse.load` reads its module once, on the thread that loads.** It parsed
  the module once for its classical functions, once for its link names and
  once for the function, and a module that calls a calibration database's
  definitions was first parsed in a context of its own, resolved and printed
  back to text with its types and locations: it is now parsed once, and its
  calls of definitions are resolved in place; a rebind of a length loads a
  copy of that one read. A loaded module holds its entry and the functions its
  calls run, which MLIR verified and scheduled side by side on the compile
  contexts' threads; a load now runs that work in order on the thread that
  calls it, so that it does the same work in every run. What `load` accepts,
  refuses and returns is unchanged.
- **`SimulationResult.level_populations` and `level_population` raise
  `pulse.InvalidTypeError` for a qudit or a level of the wrong type.** A
  string, a float, a bool or any other value that is neither an integer
  (Python or NumPy) nor a qudit handle was an `InvalidValueError`, like a
  qudit the result does not model; code that catches `ValueError` for "this
  qudit is not simulated" could not tell the two apart. A qudit or level of
  the right type that the result does not have stays an `InvalidValueError`,
  and every message still names the result's qudits or levels (#886).
- **`register_quantum_system` refuses a factory that cannot take the text
  after the colon, with `pulse.InvalidTypeError`.** A factory of no arguments
  was accepted and failed only when the system was first asked for, with
  Python's own `TypeError` naming neither the system nor the rule. A factory
  whose signature cannot be read is still accepted, and a `TypeError` that a
  factory raises itself is not rewrapped. Its docstring now says that
  registering a taken name, a shipped one included, replaces it, and has an
  Example (#872).
- The bytecode decoder skips source-position records for CPython's inline
  caches, reducing peak memory while compiling large kernels. Source spans
  for instructions are preserved.
- **`simulate` and `simulate_map` check each option before the program is
  lowered.** An `integrator` other than `"rk4"` on the CPU backend, which
  integrates with RK4 and ignored it, raises `InvalidValueError` that says
  it applies to `backend="gpu"`. A `handlers` that is not a mapping and a
  `latency_branching` that is not a bool, which ran, raise
  `InvalidTypeError`, as does an `integrator`, `backend`, `dephasing` or
  `branches` that is not a string, naming the choices. A negative `seed`
  raises `InvalidValueError` (it raised `InvalidTypeError`). `simulate_map`
  checks `backend`, `integrator` and `dephasing` the same way before it
  lowers the program and runs its simulations (#867).
- **`backends.get()` and `backends.register()` error messages include actionable
  hints.** `BackendNotFoundError` suggests a close registered or installed
  backend name (`did you mean ...?`) and mentions calling
  `backends.register(name, factory)` in-process alongside entry-point
  installation. Passing a non-callable instance to `backends.register()`
  advises passing the backend's class or a factory function such as
  `lambda: backend`.
- **`DispersiveReadout(confusion=...)` replaces `error_1to0` and
  `error_0to1`.** The two assignment errors of a qubit are the matrix
  `[[1 - error_0to1, error_0to1], [error_1to0, 1 - error_1to0]]`; the
  shipped `transmon_surface17` states its calibrated errors so, and a qudit
  with no assignment error has no matrix (`None`). A system file written
  with the two errors reads them as that matrix, with no new format; one
  that states both forms is refused. A system with a `DispersiveReadout`
  takes a new fingerprint, of its matrix. The estimators of
  `cudaq_pulse.classical.calibration` still take the two errors as numbers.
  `model_with_decay` reads a `|1>` that decays during the window as 0, as
  before, now as a mixture of row 1 and a certain 0.

- **`qs.qudit()` rejects non-string arguments with `InvalidTypeError`.** Passing
  an integer index points to `qs.qudits[i]`, passing a `Qudit` handle notes that
  it is already a handle, and any other non-`str` value names its type instead of
  searching for it as a label.
- **A `transmon_lattice` name with a qudit count that is not a whole number
  says what it got.** `pulse.quantum_system("transmon_lattice:-1")`, `:4.0`
  or `:four` said the system needs a qudit count; it now says
  `quantum system 'transmon_lattice' takes a qudit count of 1 or more, got
  '-1'; e.g. transmon_lattice:4 or transmon_lattice:4:ring`. A name without
  a count keeps its message, and so do `--quantum-system` and
  `CUDAQ_PULSE_QUANTUM_SYSTEM`, which read the same names.
- **Arms of a measurement-conditioned `if` may return values of their
  own.** `if result: return 0` then `return 1`, an `if`/`else` with a
  `return` of its own in each arm, nested such `if`s, `return 0 if result
  else 1`, and helpers written so, were refused (`a function returns one
  value whichever arm runs`). The function now returns the number the
  measurement chose, as a name set in each arm is chosen, and the kernel
  compiles to the program of the one that sets a number in each arm and
  returns it once after the `if`; a simulation returns it for every shot.
  Arms that return values an `if` cannot choose between (a tuple, a string,
  a measurement made in an arm, a different measurement in each arm),
  a value in one arm and none in the other, and a return inside a `for`
  loop are refused with the reason, and the message says why: which arm
  runs is known only when the program runs, so the function must return
  one value whichever arm runs. The fix for a return in a loop is the loop
  that keeps the value of the first round whose test holds in a name, in
  the kernel's own words where its source has them. An error about a
  number a helper's arms returned names it by the call: `the value pick()
  returns from the measurement-conditioned if at line 3`. Kernels without
  such arms trace as before, and do no more work.
- **`Controller`, `ControlSystem`, and `CompileMetrics` print concise reprs.**
  `Controller` and `ControlSystem` list only fields whose values differ from
  their defaults (in field order, with `MappingProxyType` shown as `dict` so
  plain instances round-trip through `eval`), and `CompileMetrics` prints a
  single-line summary with two-decimal timings.
- **A `SimulationResult` prints on one line.** Its `repr` printed the whole
  density matrix, every measurement, every branch and the records, 3,244
  characters over 45 lines for two qudits of three levels. It now prints
  what the result is, in the style of the other public objects:
  `<SimulationResult qudits (0, 1), dims (3, 3), 0 measurements, 1 branch,
  no records, 0.0 to 16.0 ns>`, with `acceptance` added after a
  `postselect` that dropped branches. The fields and equality are
  unchanged.
- **Dividing a time by zero names the expression.** `10 * pulse.ns / 0`
  said `Fraction(1, 0)`, and `//`, `%` and `divmod` by a zero time spoke of
  integers; each now raises `ZeroDivisionError` that names what was
  divided, as `10 ns / 0 divides a time by zero` and `10 ns // 0 ns divides
  a time by a zero time`. A division by anything else is unchanged.
- **A program's schedule and exports make their events faster.** A
  `ScheduledEvent` sets its fields without looking up `__setattr__` for
  each one, as the generated `__init__` of a frozen dataclass does; each
  event's fields and behaviour are unchanged.
- **Drift has no clock** (see Added). Removed, with what replaces each:
  `pulse.quantum_system(parameter_drift=..., parameter_drift_seed=...)` and
  `qs.replace(parameter_drift=..., parameter_drift_seed=...)`: `drift =
  Drift({i: ParameterDrift() for i in qs.physical_qudits}, seed=5)` (or laws
  of your own) and `drift(qs, age)`; `qs.advance(duration)` and
  `qs.parameter_drift_time`: an age you keep (`age += duration`) and
  `drift(qs, age)`; `qs.parameter_drift`: `drift.laws`; `simulate(...,
  reset_time=)`, which only moved the drift clock: the caller adds a call's
  shots to its age (`simulate` moves no time); `ParameterDriftModel` (`start`
  and `advance`): a law that is a plain function `(calibrated, seconds, w)`;
  `TelegraphT1`: `Telegraph`, on any parameter; `ParameterDrift.start`,
  `advance` and `correlation_time`: `ParameterDrift` is one qudit's typical
  laws. A call no longer splits its shots into chunks of a correlation time.
  The same seed gives other values than before.
- **`compile()`, `@kernel` and kernel arguments raise library errors.** A
  `compile()` of something that is not a kernel, `@kernel` on something that
  is not a function, and a float argument that is not a real number now raise
  `pulse.InvalidTypeError`; a `cache_size` or `CUDAQ_PULSE_CACHE_SIZE` that is
  not a positive integer raises `pulse.InvalidValueError`. The messages are
  unchanged, and `except TypeError` and `except ValueError` still catch them,
  so `except pulse.PulseError` now does too.
- **`Controller.max_fine_delay_ns` and `alignment_tolerance_cycles` errors
  name the value.** A value that is not a number, or a bool, now raises
  `pulse.InvalidTypeError`, and a NaN, an infinity or a negative number
  `pulse.InvalidValueError`; both messages end with what was given, as
  `Controller.alignment_tolerance_cycles must be a finite number >= 0, got
  '2'`. Every value that built a controller before builds the same one.
- **The schedule passes place a `pulse.call`.** A call that states no start
  was refused by `cudaq-pulse-opt --pulse-schedule-asap`, `-alap` and `-rcp`.
  It is now placed by the schedule of the function it runs, on each line: a
  line that function first uses at its cycle 40 is free for the caller until
  then, so two calls may overlap where their lines do not. The call stays a
  call and lasts the function's length. The function it runs is scheduled
  already and records its length (`pulse.length_cycles`), takes lines, tones,
  `f64` and `i64`, returns the lines and tones it takes, and holds drives,
  readouts, waits of a fixed length, syncs and changes of a tone's phase or
  frequency; any other is refused where it is called, as is every call on a
  control system of several controllers, on lines with a delay, or in a
  program with a longest duration. In a module with calls the passes leave
  a function that a call of the module runs as it is; a module without
  calls is scheduled as before. Under `-rcp` a call takes a lane for every
  pulse of the function it runs at one start, and a function with more
  drives or readouts at once than may run at once is refused where it is
  called: "the function this call runs has 2 drives at once, and 1 may run
  at once; a function a call runs keeps the resource limits by itself".
  Under `-rcp` with `alap` the schedule placed from the end may need time
  before zero, and the pass then keeps the schedule placed from the start.
  A loop inside a loop now tells the outer loop where its operations start
  in the rounds the pass does not simulate, so that such a start before
  zero is seen in the outer loop's rounds too: a call in rounds of rounds
  was written with a start of -8 cycles. Should a round the pass did not
  simulate still come out before time zero, the pass fails instead of
  writing it: "the schedule pass placed this operation before time zero:
  start -8; the schedule that starts every operation as late as possible
  does not fit here, and the pass did not keep the one that starts each as
  soon as possible, which does".
  The same telling, each start told with its controller on several
  controllers, places a loop of loops in a measured arm under `alap`,
  without calls or limits, as its rounds written out, where an outer round
  also holds a line the inner loop leaves alone; on one controller the
  readout was placed later than written out (8 cycles in the program that
  shows it), and on a controller with a feedback latency the kept form was
  refused: "the drive at 36 depends on the readout ending at 24".
  To place calls the pass reads the functions they run, so
  `--pulse-schedule-asap`, `-alap` and `-rcp` now run on the module (they
  schedule its functions on the tool's threads as before). Nested under
  `func.func` in a `--pass-pipeline` they run on one function as before and
  refuse a function that holds a call: "the schedule pass was run on this
  function alone and places no pulse.call (@x); run it on the module, which
  holds the function the call runs".
- **A measurement leaves a placed `pulse.call`.** A call of a function that
  returns a `!pulse.measurement` was refused by the schedule passes and by
  `pulse.load(..., schedule=...)`: "calls @read, which returns a
  '!pulse.measurement'; the schedule passes place a call whose definition
  returns the lines and tones it takes, and nothing else". A function a
  call runs may now return the measurements its readouts make, beside the
  lines and tones it takes, so a readout is a gate of a calibration
  database as a drive is. The call is placed and kept, and whatever reads
  the measurement (a branch, a classical function's argument, a value a
  loop carries, a branch after the loop on its last round's measurement)
  waits for it as for the readout written in place: its end, then the
  feedback latency, and on a readout line with a fine delay that line's
  delay. A loop whose rounds hold such calls stays rolled. A change of a
  tone in a branch on the measurement is placed where it is with the
  readout written in place. A readout of a qudit takes both its lines and
  syncs them before it reads out: the sync is what orders it after the
  qudit's gates, and one without it starts beside them. Still refused: a
  function that takes a measurement, and one that returns a measurement
  none of its readouts makes ("calls @either, which returns a measurement
  that none of its readouts makes; a function a call runs returns the
  measurements its own readouts make"). Under `"rcp"` and `"alap_rcp"`
  with a feedback latency, a readout call, whether it returns its
  measurement or not, now holds its readout line for the latency after its
  readout ends, as the readout written in place does; before, the next
  readout on the line could start up to the latency earlier than in place
  (three rounds with a latency of 37 cycles: readouts at 40, 140 and 240,
  now 40, 177 and 314, as in place). Any other program that does not
  return a measurement from a call is scheduled as before.
- **A shared line names its controller's model, as the controller's own
  violations do.** In a control system of several controllers, the texts
  that name a line several qudits share named its controller by its place
  only, `the readout line of qudits 2..3 (controllers[1].readout_lines[0])`,
  where the same controller's own violations say `controllers[1] (B): ...`.
  They now say `(controllers[1] (B).readout_lines[0])` where the controller
  has a model: the violations of its tone frequencies, waveform memory and
  tones at once, and the `UnsupportedError` of a format /1 export that finds
  no tone slots of the line for every path. A controller without a model,
  and the one controller of a system, are named as before. On a system of
  one controller with a model, a capability the controller lacks
  (`supports`) is worded `controllers[0]: ... needs 'sync', ...`, where it
  was `controllers[0] (model): ...`: the controller's other violations there
  name no model.
- **The transmon pages moved under Targets.** The transmon_surface17 page and
  10 tutorials that run on it moved under Learn > Targets > Transmons.
  Their old addresses lead to the new ones, anchors included, and each
  tutorial is still listed under its use case. The tutorials with a tab for
  each type of QPU stay at their addresses.
- **The guide says what a line's `native_frequency_hz` is on a system with
  couplings.** The backend program page called it the qudit's 0-1 frequency.
  It is the frequency the qudit's 0-1 drive tone plays at, the qudit's
  `dressed_frequency_hz`: with couplings that differs from `frequency_hz`,
  and a readout line whose readout states no frequency starts there too.
  The page now says so, with the export of two coupled qudits beside both
  values and what `frames="bare"` changes; the conventions and operations
  pages and two docstrings say the same, and the page on writing backends
  says to set a line's carrier from `native_frequency_hz`, not from the
  bare `frequency_hz`. No behaviour changes.

- **Errors about a point where timing can move name the kernel line.** A wait
  whose length is the answer of a classical call inside one arm of a branch
  on a measurement, or inside a kernel called with its own `schedule=`, was
  a plain `RuntimeError` that showed the operation as MLIR. It is now a
  `CompilationError` (`code` `"runtime_value"` or `"schedule_block"`) that
  gives the file and line of the wait and what to write instead; the same
  for an answer of a `latency_mode="blocking"` function waited for in those
  places, which names the function, and for the schedule's own refusal of
  either inside a kernel with its own `schedule=` when a compile runs no
  pass (`passes=()`). Such a wait without a highest length
  under `Controller(max_program_duration=...)` or `max_duration_cycles`
  names its line too. A `CompilationError` is a `RuntimeError`, so code that
  catches the old error still does. The wait's op carries its number among
  the kernel's such waits as a `pulse.break_site` attribute, and the line is
  found when an error names the wait, by tracing the kernel again. That is
  done only for a kernel whose code, read whole with every function it
  names, has nothing but what a short list allows: kernel operations,
  other such kernels and functions, classical calls, `math`, a few
  builtins that only compute, numbers, strings and plain tuples, lists
  and dicts of its module (read, not changed), and lists and dicts it
  builds itself. Of any other kernel (one that calls a method of an
  object, uses NumPy, holds a nested function or a lambda, takes from an
  iterator, or changes a list of its module) the error has its text
  without the line. Tracing a kernel does no more work
  than before, and programs without such a wait are unchanged.
- **The `"wait"` capability is documented as what it checks.** A controller
  whose `supports` leaves out `"wait"` refuses every wait, of a fixed length
  as of one computed while the QPU runs; the documentation said only the
  latter. A capability a controller lacks is now reported once per answer
  (an answer a branch tests was listed twice), with the function's name as
  the kernel calls it.
- **A new guide page, "Where Timing Is Exact and Where It Can Move"**, puts
  the waits and answers of a program side by side: which leave its schedule
  exact, which let it move, which lines move together, and how to read that
  from `segments()` and the controller export.

- **The first compile in a process loads less of the tracer.** The error
  for a program past its controller's `max_instructions` and the note of
  kernel source lines an error carries are loaded with the tracer's other
  errors, when one is raised, and no longer with the tracer itself. Every
  program, error and note is as before; a test now bounds the size of
  each module a first compile imports.
- **`simulate` checks a plain seed in place.** A seed that is a plain
  `int` of zero or more is accepted without a call, and a program compiled
  already is simulated without importing the kernel classes it is not
  compared with. Seeds are accepted and refused as before.
- **Breaking: a controller that plays after another controller's run-time
  wait starts once it can know the wait ended, and the waiting controller
  must state its `peer_latency_cycles`.** A wait whose end only a run
  tells (an answer taken when it comes, `latency_mode="blocking"`, or a
  wait whose length is an answer, `wait(line, value, bounds=...)`) holds
  the lines of its timeline; what follows on them moves with it in a run.
  When a pulse or a readout of another controller follows it there, that
  controller has to learn when the wait ended. The schedule did not count
  that: the pulse was placed at the cycle the lines were free, whatever
  the system said of the time between the controllers. It is now placed
  no earlier than the wait's end plus the waiting controller's
  `peer_latency_cycles` to it and both controllers' start uncertainty
  (the time a readout outcome already takes between them), under every
  schedule, in loops kept and written out, over a shared link and over a
  link with an instance per controller. The lines of a `sync` after the
  wait leave it together, at the latest of those times. Under `alap` and
  `alap_rcp` the late schedule is kept only where it holds these
  distances, and a pulse of another controller that follows a run-time
  wait is no longer started before the wait ends: such a program keeps
  the early schedule.

  `Controller.peer_latency_cycles` now defaults to `None`: not stated. A
  readout outcome that crosses controllers counts it as 0, as before. A
  program in which a controller plays a pulse or a readout after a
  run-time wait on a controller that states no latency to it no longer
  compiles. For example, on two controllers that state none:

  ```python
  m = readout(ra, square(40, 0.1))  # first controller
  wait(da, 100.0 * length.submit([m]).result(), bounds=(0, 100))
  sync(da, db)
  drive(db, square(8, 0.1))  # second controller
  ```

  fails with a `CompilationError` (`code` `control_system`):
  "controllers[1] plays after a wait on controllers[0] whose end only a
  run tells (a wait whose length is computed, placed to end at cycle
  460), and controllers[0] states no peer_latency_cycles to
  controllers[1]; state it (Controller(peer_latency_cycles=...), 0 if
  controllers[1] learns the end at once), or keep its lines apart from
  the lines that wait: a sync, a value computed on them or a branch on
  the answer joins them here". The fix is one argument on the waiting
  controller: `Controller(..., peer_latency_cycles=0)` where the other
  controller learns of the wait at once (with a shared reference clock
  and no clock skew the program then compiles to the schedule it had,
  but for the `alap` case above), or the number of the controller's
  cycles it takes. The error names why the two controllers share a
  timeline and what else keeps them apart: lines joined by a `sync`, a
  value or a branch; calls that share a slot of a link (give the link a
  slot for each line that calls over it); more lines than lanes under
  `rcp` and `alap_rcp` (`asap` and `alap` keep the lines apart); an
  answer taken when it comes that nothing uses, or a controller that
  blocks on calls. A loop kept as a loop joins its lines to the wait's
  through a value it carries from before it (a name bound before the
  loop on the waiting line and bound again in it), where the loop
  written out does not: it then needs the latency stated, and the error
  says so. A `sync` with another controller's line, or a wait on it, that
  no pulse or readout of that controller follows needs no latency.
  Programs on one controller and programs without a run-time wait are
  scheduled as before; so are programs in which no other controller
  plays after a run-time wait on its timeline.

  A mapping states the latency to the receivers it lists only. A
  receiver it does not list is not stated: `{1: 4}` on the first of three
  controllers compiles a program in which the second plays after its
  wait and refuses one in which the third does, naming `controllers[2]`.
  An empty mapping states nothing: `Controller(peer_latency_cycles={})`
  has `peer_latency_cycles` `None`.

  The `limits` of a controller export are listed as before: they list
  `"peer_latency_cycles": 0` for a controller that states none, the
  latency an outcome counts, so a program's export is the same on a
  system that states none and on one that states 0.
  `Controller.as_dict()` and system files hold `peer_latency_cycles`
  only when it is stated, 0 included, so a controller and a system read
  back as they were built, and a controller read back from its data
  still refuses a program that needs the latency; they
  held `0` for a controller that stated none. The module attribute prints
  the latency only when it is stated
  (`#pulse.controller<peer_latency_cycles = 0>` for a stated 0,
  `#pulse.controller<>` for none).
  A module in assembly records nothing about its writer, so in one
  written before this change, which printed `#pulse.controller<>` for a
  stated 0 too, an absent latency is not stated: scheduling it again with
  `cudaq-pulse-opt` refuses a program that needs the latency, and the fix
  is `peer_latency_cycles = 0` in its `#pulse.controller<...>`. Loading a
  scheduled module does not schedule it again and gives the same export.

  A system file written by a release before this one holds
  `"peer_latency_cycles": 0` for a controller that stated none, which
  cannot be told from a stated 0, so that 0 is read as not stated: the
  system loads as the one built in code, and a program that needs the
  latency is refused with the same error, which adds "the system file
  was written before a peer latency could be left unstated, so its 0 for
  this controller is read as not stated: state it and save the system
  again". The file's `written_by` tells: a release below 0.1.1 wrote
  every latency. A development build records the release it leads to
  (`0.1.1.dev40+g1a2b3c4`) and its files are taken as written, as are
  those of a build without a version (`0.0.0+unknown`) and files without
  `written_by`. The format stays `cudaq-pulse.system/1`.

  A request over a shared link that carries no readout outcome is on no
  controller: the first controller to play after its answer took it, and
  the others wait for that one. Over a link with an instance per
  controller the controller that runs the call waits.

  An answer taken with a timeout (`result(timeout=...)`,
  `latency_mode="timeout"`) is placed at the end of its timeout, a cycle
  known when compiling, so nothing has to be learned: over a link with an
  instance per controller it now counts as an answer due at a known
  cycle, and a `sync` of its line with another controller's compiles. An
  answer taken when it comes over such a link, followed by such a `sync`
  after which the other controller plays, compiles too, with the call on
  the controller its answer decides a pulse on; it was refused as a call
  of two controllers (with nothing of the other controller after the
  `sync` it compiled before, and does). The budget of an answer taken
  when it comes that decides a pulse counts the start uncertainty
  between the sending controller and the controllers it decides pulses
  on, no longer a controller that only waited for it, so on controllers
  with clock skew the `due_cycles` of such a call can be earlier by the
  start uncertainties of the sender and of that controller together, or
  by the difference of two such pairs. An answer that decides no pulse
  (an arm that only syncs, or shifts a tone nothing drives afterwards) is
  budgeted over a shared link with the lines that waited for it, as
  before; over a link with an instance per controller it reaches only the
  controller that runs its call, so its budget counts no controller that
  only waited for it. Over such a link a call that sends no measurement
  and decides no pulse runs on the controller whose lines waited for it,
  when they are of one, as before; a call that sends a measurement runs
  on the controller that sends it.

- **A readout resonator without a stated frequency sits at the tone its
  line starts at.** The IQ points of a readout whose `DispersiveReadout`
  gives no `frequency_hz` were drawn with the resonator at whatever tone the
  readout played, so a `shift_frequency` of the readout line's tone never
  detuned it. The resonator now sits at the tone the line starts the
  program at (on a system whose qudits give no frequencies, its carrier),
  and a later frequency change detunes the readout as it does one with a
  stated frequency. A program that never changes its readout tone's
  frequency draws the same points. A readout whose tone the readout model
  cannot compute, on a line whose starting tone it can, or the other way
  round, is now an error, as an unknown tone is for a resonator with a
  stated frequency.
- **A run-time expression of the controller export names a term that
  several terms use, and no expression is too deep to export.** A value the
  program computes at run time from a term it uses twice, forty times over,
  was written with every use written out (2^40 copies), so its export and
  its check did not finish; and a value more than 65 operations deep was
  refused. An expression may now have `"terms": [...]` beside its `op`,
  `type` and `of`, and `{"term": n}` where term `n` is used. A term is
  named there when the expression uses it more than once, or when the
  text would otherwise nest more than 65 terms deep, so an expression of
  any size exports, in text that grows with its operations and never
  nests deeper than it could before (65 terms, and up to three more for a
  length converted to a controller's own cycles). `evaluate_expression` computes a named term once.
  An expression that shares no term and is not that deep is written as
  before, in format /1 and /2 alike, and both formats keep their names; a
  reader that does not know `{"term": n}` fails on it, as on any leaf it
  does not know. A backend that evaluates through `evaluate_expression`
  needs no change; one that walks `of` itself must follow `{"term": n}`
  into `terms`. The `id` of a format /2 waveform whose parameter is such
  an expression changes with its text.
- **Coupled qudits are driven at their dressed frequencies.** In a quantum
  system with couplings, each qudit's drive tone now plays at its 0-1
  frequency with the couplings included (`qs.qudits[i].dressed_frequency_hz`,
  computed exactly from the qudit frequencies and coupling strengths) instead
  of its bare `frequency_hz`. Simulations of coupled qudits no longer show a
  spurious offset of J^2/Delta per neighbour: up to 66 kHz on
  `transmon_surface17` and 0.94 MHz on `transmon_lattice:9:grid`. A
  simulation of some of a system's qudits keeps the share of that shift
  their left-out neighbours give them. Systems without couplings are
  unchanged. `pulse.quantum_system(..., frames="bare")` and
  `qs.replace(frames="bare")` keep the old behaviour.

  What 0.1.0 users see:
  - Simulations of coupled qudits change. An idling or Ramsey-measured qudit
    no longer drifts at its neighbours' shift (D5 of `transmon_surface17`
    by 63 kHz); calibrated gates come out closer to their target; two-qudit
    experiments show the physical ZZ instead of the ZZ plus that drift. The
    `several_qubits` tutorial's Ramsey next to an excited neighbour now shows
    the ZZ alone.
  - Compiled programs and controller exports of coupled systems carry
    different drive tone frequencies, and a coupled system's frames are part
    of what it is: one with `frames="bare"` has another fingerprint.
  - `frequency_hz`, `qudit_freq`, `transition_freq` and the Hamiltonian keep
    the bare values.
  - Where the qudits give their frequencies as `Offset`s from a shared
    reference, the couplings dress the offsets the same way, and
    `dressed_frequency_hz` is an `Offset`; where they give none, there are
    no couplings to dress and it is `None`.
  - The 1-2 and higher tones of a coupled qudit's drive line are dressed
    too, each the difference of two of its dressed levels.
  - A simulation of some of a coupled system's qudits at three levels or
    more also gives each kept qudit the 1-2 transition it has on the whole
    system (worked out once per system and set of qudits). Where kept
    qudits are too near resonance to be given their dressed frequencies
    without a left-out neighbour, a `RuntimeWarning` (a `PulseWarning`)
    says how far off they are simulated and which qudits to add.

- **asap and alap place a program over a concurrency limit as rcp does.**
  On a control system with controllers that declares
  `max_concurrent_drives` or `max_concurrent_readouts`, a program that
  `asap` places past one of them is placed as `rcp` places it, and one that
  `alap` places past one as `alap_rcp` does, when that keeps to every limit;
  `options.schedule` names the policy that placed it. A program `asap` or
  `alap` places within its limits keeps its schedule exactly and costs
  nothing more to compile. Such a program failed to compile before, with a
  `ControllerLimitError`; it still does when the rcp placement does not keep
  to every limit either, or when the values a call binds place its pulses
  past a limit.
- **Controllers in the printed MLIR carry what they were given.** In
  `pulse.control_system`, each `#pulse.controller` of a system of several
  controllers gives the controller's own facts, in its own cycles, where it
  listed its outcome latency to and start spread from every controller and
  its start uncertainty in ns: `clock_ratio` (its cycles per program cycle,
  an exact fraction), `feedback_latency_cycles`, `peer_latency_cycles` (one
  value, or by controller index) and `start_uncertainty_cycles` (its clock
  skew, plus one cycle without a shared reference clock), each left out at
  its default. The scheduler derives the latencies and spreads from them as
  before, so programs schedule as before, and the attribute grows with the
  number of controllers where it grew with its square: compiling for 1,921
  controllers no longer prints and parses 7.4 million numbers. For
  `Controller(feedback_latency_cycles=6, peer_latency_cycles={1: 10})`, the
  first of three controllers without a reference clock, where `mlir()`
  printed

  ```
  #pulse.controller<outcome_latency_cycles = [6, 18, 8], spread_cycles = [0, 2, 2], uncertainty_ns = 5.000000e-01>
  ```

  it now prints

  ```
  #pulse.controller<feedback_latency_cycles = 6, peer_latency_cycles = {1 = 10}, start_uncertainty_cycles = 1>
  ```

  MLIR text with `outcome_latency_cycles`, `spread_cycles` or
  `uncertainty_ns` no longer parses. In hand-written MLIR, a control system
  of several controllers that give none of these facts is now scheduled as
  several controllers whose latencies and spreads are 0, where without
  tables it was scheduled as if on one controller (the compiler always wrote
  the tables). `Controller.feedback_latency_cycles` must be a whole number
  of cycles, like the other `*_cycles` fields: a whole value of another
  type (`6.0`, `Fraction(6)`, `Decimal(6)`, numpy's `int64(6)`) is 6 as
  before, while `2.5`, `inf` and `nan`, which it accepted (`inf` then failed
  to compile), now raise `InvalidValueError`, and `True` and numpy's
  `True_` raise `InvalidTypeError`. A system whose latency between two
  controllers exceeds 2**63 - 1 program cycles, which failed with an
  unreadable MLIR error, now raises `InvalidValueError` naming the two
  controllers.
- **Faster compiles of branches beside long lists of lines.** Tracing a
  measurement-conditioned `if` in a kernel that keeps many lines or tones
  in a list costs less; the programs compiled are unchanged.
- **A kernel of many comprehensions and no `try` or `with` block is
  decoded in linear time.** Reading a kernel's bytecode looked, for the
  exception-table entry of each inlined comprehension, through every entry
  of the kernel, so a kernel with a thousand comprehensions ran 16 million
  bytecodes there the first time it was compiled, most of that compile's
  Python work. A kernel without a `try` or `with` block no longer looks:
  it has no handler to find. One with such a block is read as before. The
  programs compiled are unchanged.
- **A list of lines held under several names costs a branch once.** A
  measurement-conditioned `if` kept a record of a list of lines or tones for
  every local name that held it (a further variable, or a called kernel
  given the list as several arguments) and put the list back between its
  arms once for each name, so a kernel with many names of one list spent
  most of its compile there. The `if` keeps one record of each list and
  puts it back once, and a further name of a list of lines costs it what a
  further name of any other list does. Programs and errors are as before.
- **`alap` and `alap_rcp` end a program at its last operation.** They placed
  every line as late as the forward schedule's end, and that end could come
  after the last operation: under `rcp` a readout holds its line for the
  feedback latency after it ends, and a sync in a branch arm waits for the
  outcome, though neither plays anything. A program then ended up to a
  feedback latency, or a branch outcome's latency, after its last pulse:
  with 400 cycles of feedback, a drive played beside a 400-cycle readout ran
  at 760-800 under `alap_rcp`, an 800-cycle program, and now at 360-400. The
  hold still makes the next operation on the readout line wait. This changes
  the output of `alap` and `alap_rcp` on one controller too, always to a
  program that is no longer; `asap` and `rcp` are unchanged, and so are
  programs that call a kernel with its own `schedule=`. A tail after the
  last readout used as a guard before the next shot needs
  `simulate(reset_time=...)` or an explicit `wait()`.
- **Measurements keep the kernel's numbers under every schedule.**
  `SimulationResult.measurements` gives each measurement the readout number
  (the kernel's order of its readouts) and loop iteration the kernel gave it,
  under `asap`, `alap`, `rcp` and `alap_rcp` alike. `asap` and `rcp` peel a
  loop's first iterations (and some loops' last ones), and `rcp` and
  `alap_rcp` run several iterations in each trip of a loop, which copied its
  readouts and renumbered them by their place in the scheduled program: a
  readout in a loop of three read as readout 0 at no iteration and readout 1
  at iterations 0 and 1, and the readouts after the loop moved up by one.
  Those measurements are now renumbered to the kernel's order (readout 0 at
  iterations 0, 1 and 2), and a measurement a kernel returns after a loop of
  readouts gives its outcome where it gave -1. Under every policy, a readout
  in a loop that makes classical calls (which simulation unrolls) keeps its
  number and reports its iteration where each round's readout had a number
  of its own, and a readout whose waveform depends on a measurement (which
  runs in both arms of an if on it) is one measurement, where its two copies
  were two and the readouts after it moved up by one (a measurement returned
  after it gave -1). The printed MLIR (`mlir("pulse")`) now carries the
  kernel's numbers: the readouts of a module built from a kernel that has a
  readout in a loop or after an if or a select carry
  `pulse.readout_number` (elsewhere a readout's number is its place among
  them, as before), and a readout copied out of a loop or into one
  trip several times `pulse.readout_iteration` (see the `pulse.readout` op).
  The schedule events and both export formats describe the scheduled
  program as before: a peeled iteration's readout is at the top level, with
  no iteration.

- **Every schedule waits for readouts.** `asap` and `alap` (the default)
  now start an operation that depends on a readout (an arm of a branch on
  it, a pulse on a tone whose frame a branch on it changed, a value computed
  from it, a measured value carried out of an `if` or a loop, a classical
  request that sends it) only once the readout has ended on its line and
  the controller's feedback latency (and, on another controller, its peer
  latency and both start uncertainties) has passed, as `rcp` and `alap_rcp`
  do. Programs that failed with "... schedule with rcp ..." compile;
  programs in which nothing depends on a readout schedule as before. The
  latency can make a program exceed a budget it declares
  (`max_duration_cycles`, `reaction_deadline_ns`,
  `Controller.max_program_duration`); the error names it. For backend
  authors: `backends.validate` counts change on a controller with a
  feedback latency (`branch` passes instead of being skipped), and its
  `feedback_gap_cycles` argument, new in this release, is gone.
- **A kernel compiled without a quantum system takes its qudits' control
  system.** `lower()` and calls of a kernel compiled without
  `quantum_system=` or `control_system=` now schedule and check the program
  for the control system of the qudits it is lowered on: its feedback
  latency, line delays and controller limits apply. Such a call can now
  raise `ControllerLimitError`, or start its operations later by a line's
  delay, where it compiled before. Qudits of quantum systems that differ
  only in their control system get a program each.
- **Long pulse sequences on the GPU.** With `backend="gpu"` and the
  default operator lowering, the pulses played on one qudit are one
  time-dependent term per quadrature, whose envelope callback sums theirs,
  so the number of terms cuDensityMat applies at each step no longer grows
  with the number of pulses. The drives now take two of an evolution's
  1024 envelope callbacks per driven qudit, not two per pulse or pulse
  train: a program of more than about 512 pulses that do not form a
  train, which failed with "the drives of this program need more than
  1024 envelope callbacks", now runs. The host still evaluates every
  pulse's envelope at each step. The envelopes are added before they
  scale the drive's operator, so results can differ from before in the
  last bits. `CUDAQ_PULSE_GPU_OPERATORS=banded` or `dense` lowers as
  before.
- **Schedule plots look different.** `viz.plot_schedule`, `viz.save_schedule`
  and `timeline()` draw in the style of the documentation's figures: drives
  green, readouts rose, waits hatched grey and classical calls teal (colors
  that stay apart under the common color-vision deficiencies), no box,
  a thin white edge between bars, light gridlines, line 0 at the top, and
  the legend in one
  row above the plot. The rows, bars, labels and axis limits, and the
  functions' arguments, are as before, and matplotlib is still imported only
  when a plot is drawn.
- **Concurrency limits hold under every schedule.** A control system with
  controllers given `max_concurrent_drives` or `max_concurrent_readouts`
  now has them checked whatever the schedule: a program that plays more
  drives or readouts at once than the limit fails to compile with a
  `ControllerLimitError` naming the count, the first cycle where it
  exceeds the limit and the limit, and suggesting `schedule="rcp"` or
  `"alap_rcp"`, which keep to it. Before, only those two schedules used
  the limits, and an `asap` or `alap` program past them compiled without
  a word. They are counted as the `rcp` schedules count them, so a program
  those schedules place fits; pulses in different arms of one branch never
  count together. A long rolled loop is never counted iteration by
  iteration: alone, from one iteration; beside other pulses, from the
  iterations near where they start or end. Rolled loops of different
  periods that could pass a limit together and are not settled that way
  are counted one iteration at a time up to 65536 iterations. Past that,
  a count over the limit near where they start or end is reported at its
  cycle (not claimed as the first), and with none there compiling stops
  with an `UnsupportedError` saying to sync their lines, give them fewer
  iterations or use `rcp`.
  Both now default to `None`, not given: the `rcp` schedules still play at
  most 4 drives and 2 readouts at once, and nothing else checks them. A
  system file written by an earlier version holds 4 and 2, which now count
  as given; to leave them unchecked, set them to `null` in the file.
- The first compile of a kernel with many measurement-conditioned ifs no
  longer takes time in the square of their number.
- **The first compile in a process no longer loads the LLVM and
  cuDensityMat dialects.** The MLIR context that compiled modules share is
  made with the dialects those modules can hold; `mlir("llvm")` lowers a
  copy in a context the calling thread keeps for it and gives the text it
  gave. `pulse.load` of a module that also holds operations, types or
  attributes of either dialect now fails to read it, naming the dialect;
  such a module loaded before if the entry and what it calls held none.
- **Control systems of many controllers build and compile faster.** Checking
  that no `Controller` is listed twice and placing a link's controllers take
  time in proportion to the number of controllers, not its square, and so
  does finding the readout latency when controllers give one
  `peer_latency_cycles` to all others (a controller with a mapping is still
  compared with every other). Programs and errors are as before.
- **Verifying a line used in many branches takes time in proportion to its
  uses.** The `verify` pass checked that a line or tone is used at most once
  on every path by comparing every two of its uses; it now looks at each use
  once, so a long chain of `m and n` conditions, which gives a line
  thousands of uses, no longer spends most of its compile in `verify`.
  Programs and errors are as before.
- **`rcp` and `alap_rcp` take a lane in logarithmic time.** Each pulse took
  the earliest free lane (the latest, backward) by comparing every lane, and
  each branch copied every lane for each arm. On one controller, or on
  several whose starts are known exactly, a pulse now takes it from a heap
  of the lanes, in time logarithmic in their number; a branch puts back and
  merges only the lanes its arms changed; and on several controllers, a
  branch on readouts notes when the outcomes of each controller that read
  them are ready, not when they reach every controller of the system.
  Programs and errors are as before.
- **Examples show calibration values as kernel arguments.** A style change
  to the examples: where a kernel of the README, the user guide or
  `examples/` read its pulse durations, sigmas and amplitudes from a
  calibration dictionary defined beside it (`cal["duration"]`), it now
  takes them as parameters and the call passes them:
  `rabi_oscillation(qubit, 0.5, duration, sigma)`. In
  `examples/21_calibration_protocol.py` the kernels take the pulse shape
  (pulse time, readout time, readout amplitude) the same way. Every example
  compiles to the same program and prints what it printed. Kernels may read
  module-level values as before. The quick example of the README and of
  Getting Started now reads the qubit out and runs by calling the kernel,
  which returns the outcome of one simulated shot.
- **`Controller.max_program_duration` is checked on the schedule.** The
  limit was also held against the sum of the program's operations op after
  op, so three 400-cycle drives on three lines at the same time were
  refused under a limit of 1000 cycles though the program ends at cycle
  400. The scheduled length now decides, for a compiled kernel and for
  each call of one whose waits floats set. The sum is kept as an early
  stop for a kernel no schedule can save: it is an error once it passes
  the limit times the number of lines the program has taken, which a
  program that fits cannot. A program on one line is checked as before. A
  wait whose length is known only when the program runs counts at its
  highest length in the scheduled check, as it did in the sum, for the
  lines it holds back: a line that nothing ties to the wait ends when it
  is scheduled to. A call whose values take the schedule past the limit
  is still a `ValueError`; its message now gives the scheduled length.
  Stricter than before: such a wait with no highest length
  (`bounds=(lowest, None)`, or no `bounds`) that holds back a line of a
  controller with `max_program_duration` is now a `CompilationError` at
  the wait, which says to bound it, as under `max_duration_cycles`. It
  compiled before, counted at its lowest length, and could run past the
  limit. So is a wait for the answer of a blocking classical function
  (`latency_mode="blocking"`) that an operation of such a controller
  follows: the error at the wait says to use `"bounded"` or `"timeout"`.
  The waits of run-time length are held to the limit by
  `pulse-classical-check`, which the compiler runs after the schedule for a
  module with classical calls: a schedule pass run alone
  (`cudaq-pulse-opt --pulse-schedule-asap`) holds the program to the limit
  as scheduled only, and a hand-written module that marks a wait
  `classical.variable` without declaring a classical function is not
  checked for it.
- **`viz.save_schedule` takes a path-like path and names its keywords.**
  `path` may be a `pathlib.Path` as well as a string, and the function takes
  `figsize` and `title`, the two keywords of `plot_schedule`, where it passed
  `**kwargs` on to it. Calls that worked still work; a type checker now
  accepts a `Path` and rejects another keyword, such as `dpi=300`, which
  type-checked and then raised `TypeError` inside `plot_schedule`.
- **Plotting without matplotlib names the extra.** `viz.plot_schedule`,
  `viz.save_schedule` and `timeline()` raise an `ImportError` that says to
  install `cudaq-pulse[viz]`, chained from the original, instead of a bare
  `ModuleNotFoundError`.
- **The exports list a segment without `dataclasses.asdict`.**
  `export_to_emulator` and the controller exports, which carry the
  program's segments, made each segment's entry with `dataclasses.asdict`,
  which took about 30 calls a segment; an entry is now written directly,
  in one call. The exports are unchanged.
- **The emulator export of one controller builds the schedule once.** On a
  control system of several controllers, `export_to_emulator` built the
  program's schedule twice, once to check it against the controller's part
  and once to write the controller's events. It builds it once; the export
  is the same.
- **A GPU interval with no long idle stretch is found without building
  its operators on the host.** With `backend="gpu"`, an interval of 1024
  steps or more is checked for an idle stretch long enough to propagate
  exactly on the host. The check built every operator of the interval as a
  matrix on the whole register, and only then found that no stretch is
  idle that long, or that the register is too large to keep a
  superoperator for (more than 40 levels with collapse operators). It now
  decides from the terms' supports and the register's size first, and
  builds matrices only for an interval that has such a stretch; of those
  it no longer builds the drives', which it did not use. For eight qubits
  driven through 1024 steps the check took 20 ms or more and takes 0.1 ms,
  and the simulation goes from 7,915 ms to 7,895 ms (NVIDIA RTX A6000,
  driver 570.211.01, CUDA runtime 12.9.79, cuDensityMat 0.7.1). Which
  intervals are split, and every result, are as before.
- **The amplitude check reads a waveform that events share once.** Where
  the native check does not count a controller's limits (several clocks,
  lines a call holds, a count of pulses on a controller that runs loops),
  `check` and the export find each event's peak by the text of its waveform,
  and wrote that text for every event. The events of one op share one
  waveform, and its text is now written when the waveform changes from one
  event of a line to the next, not for each: 256 drives of one envelope
  write it once. Equal waveforms that are not one object are still sampled
  once. An event whose waveform is not the one before it runs one bytecode
  more and one call of a built-in function fewer than it did, and each
  line's check two bytecodes more. Every violation and its text are as
  before.
- **The exports of a program's parts scan its events once for the
  controllers that take each answer.** On a control system of several
  controllers, `export_to_controller(controller=...)` splits the program
  into each controller's part and checks it against the whole system. Both
  need to know which controllers play a pulse that uses each answer of a
  classical call, and each found it by its own scan of every event. The
  check now reads the scan the parts were made from, where it checks those
  same events; a check that counts in a controller's own cycles converts
  copies of the events, and scans those as before. On two controllers that
  state what they support, the exports of a loop of 1,000 rounds that each
  branch on an answer go from about 13.0 million bytecodes of Python work
  to 11.2 million. The search that tells a program with no answer from one
  with answers no longer runs Python code per event, so a program that
  makes no call, or only submits, does less too. Every exported program
  and every violation is as before.
- **`controller.unroll` carries the time of rolled loops to their events.**
  Every event of a format /2 program added up the periods of the loops
  around it, and every iteration of a loop copied the list of those loops.
  A loop now adds its period once per iteration and hands the time to the
  events inside, and one list of loops serves the whole program. A program
  of two nested loops and 10,240 events unrolls in 4,013,694 bytecodes
  where it took 4,380,299, with 20,500 Python calls for 30,742 and 10,243
  fewer calls of built-in functions (Python 3.12); an event outside every
  loop saves the same sum. A period that is not an integer, which only an
  export written elsewhere holds, is still added up at each event, to the
  same rounding. The format /1 program, its branch numbers and every error
  are as before.
- **`controller.sample_waveform` writes a square's samples into its array.**
  The samples of every waveform were built as two lists of floats, one per
  part, and copied into the array. A square with numeric parameters is one
  complex number repeated, and is now written into the array directly:
  sampling 4,096 cycles allocates 66,384 bytes where it allocated 131,992
  (`tracemalloc`), the array and little more. A square inside a sum, a
  product or a scale, every other waveform, and the lists a sampled export
  writes are sampled as before, with a little less work around each: the
  table of the simulator's envelope kinds is no longer built for each one.
  The samples, the array a caller owns, the check of a fractional rate and
  every error are as before.
- **`pulse.load` counts a program's events without making them.** The
  number `load` records as the program's operations (`metrics.op_count`,
  shown in its `repr`) is the length of its schedule, and `load` read
  `schedule` to take it: for a program of up to 10,000 events that built
  the list of every event and one Python object per event, only to count
  them. The events are now counted in the module, once per operation with
  each loop's iterations multiplied in. For a loop of 4,096 rounds of a
  drive and a readout (8,192 events), the Python work of a `load` goes from
  about 356,000 bytecodes to under 4,000 and its peak traced allocation
  from 2.3 MB to 26 KB, the same as for a loop of 16 rounds. The count,
  the schedule a later read gives and every error are as before: a readout
  in a mode the exports do not take yet is still refused at `load` in a
  program of up to 10,000 events, where the list refused it, and a longer
  program loads as it did.
- **A readout in a program with classical calls or a readout model weighs
  each outcome once.** `pulse.simulate` took the weight of each state a readout projects
  on, then took it again for the probability of each outcome and for the
  outcome a sampled shot follows. It keeps the first. Results are
  unchanged.
- **RK4 on the GPU uploads its step factors once per interval.** With
  `backend="gpu"` and the default `integrator="rk4"`, each step adds states
  into one another eleven times, each time scaled by a factor that the
  runtime first copied from the host to the device. The factors of a step
  are the same for every step of an interval, so the runtime now uploads
  the five of them once and every step reads them on the device. One
  interval of 200 steps of a driven qubit made 2,214 host-to-device copies
  and now makes 17, with the same 3,802 kernel launches (Nsight Systems,
  NVIDIA RTX A6000, driver 570.211.01, CUDA runtime 12.9.79, cuDensityMat
  0.7.1). Results are the same bit for bit, for one state and for a batch;
  the other integrators run as before.
- **A report of classical calls whose answers are unused makes none of
  the program's events.** `classical_report()`, which every controller and
  emulator export of a program with calls runs, lists the program's events
  (up to the larger of 10,000 and 1,000 per call) to find how long the
  first use of each answer waits (`exposed_cycles`). Only a call whose
  answer is used asks that, and a program that only submits (a readout
  sent to a decoder whose answer no pulse waits for) listed every event
  all the same. For a loop of 8,192 rounds that each submit one call
  (24,576 events), the Python work of the report goes from about 1,590,000
  bytecodes to 492,000 and its peak traced allocation from 12.7 MB to
  5.4 MB. Every report, every exported program in format /1 and /2, and
  every error are as before, and a program in which any answer is used
  is read as it was.
- **A controller export compares two waveform shapes only when their
  hashes agree.** `export_to_controller` finds the drives and readouts
  that compute their waveform as an earlier one does in a table hashed on
  the addresses of the ops. Two different shapes that met in one slot of
  the table were compared operand by operand on every lookup, so the work
  of an export depended on where the program's ops were in memory. Each
  shape's hash is now worked out once per drive or readout and kept with
  its entry, and shapes with different hashes are told apart without
  being compared. Every exported program, in format /1 and /2, with and
  without samples, is as before.
- **A qudit's dressed levels above the first are found from its own
  couplings.** On a system with couplings, a drive line's tones above the
  0-1 one (the 1-2 and 0-2 tones) are differences of the qudit's dressed
  levels, each worked out among the qudits within three couplings of it.
  Finding those qudits, and the couplings among them, read every coupling
  of the system for each qudit, so asking every qudit's tones grew with
  the square of the qudit count: on a chain of 1,921 qudits, the first
  lowering of a program that drives every qudit's 1-2 tone ran about 312
  million bytecodes. A quantum system now lists, the first time one of
  these levels is asked, the couplings that touch each qudit, and each
  level reads only the couplings of its own qudits: the same lowering runs
  about 55 million bytecodes, in proportion to the qudit count, and on a
  distance-31 surface code of 1,921 qudits a fifth fewer than before.
  Simulating part of such a system reads the same list. Every dressed
  level, tone, frequency, fingerprint, pickle and export is as before, and
  a system that never asks for such a level does no new work.
- **A wait length out of range at call time is an `InvalidValueError`.**
  A wait whose length is computed from float parameters, given a length
  that is not finite, rounds to a negative number of cycles or falls
  outside its bounds, and the program-length checks those lengths feed
  ("with these wait lengths the program lasts more than ..."), raised a
  bare `ValueError`, which is not a `PulseError`. They now raise
  `InvalidValueError` with the same messages; it is a `ValueError`, so
  existing handlers keep working (#565).
- **An answer taken outside a kernel shows its value.** Calling
  `fn.submit(...)` outside a kernel runs the body at once and gives an
  answer, which printed as the default
  `<cudaq_pulse.classical.Answer object at 0x...>`. It now prints the
  value it holds, `<Answer 2>`, or `<Answer (3.0, 1)>` when the function
  answers a tuple. Its `done()` and `result()` now carry docstrings:
  `done()` is always true outside a kernel, and `result()` gives the
  declared results, or `(in_time, *results)` with a timeout. What they
  return is unchanged (#786).
- **`@pulse.classical` and `@pulse.classical.external` name themselves when
  an option is missing or unknown.** Leaving out `max_latency_ns`, or
  misspelling an option, raised Python's `TypeError` about
  `ClassicalFunction.__init__()`, a constructor nobody called. They now
  raise an `InvalidTypeError` (still a `TypeError`) that names the decorator
  and the fix, or the unknown option, the closest option name and the
  options there are (#780).
- **Every option of the benchmark scripts has a help line and shows its
  default.** `--help` of the scripts under `benchmarks/classical/`,
  `benchmarks/compiler/` and `benchmarks/simulation/` says what each option
  sets and what its default is, and the description of `classical_calls.py` is
  a whole sentence instead of stopping mid-sentence.
  `tests/test_benchmark_scripts.py` checks this for every script (#903).
- **`detail().lines` gives each line its native frequency in a program with
  runtime qudits.** `ScheduledKernel.detail()` left `native_frequency_hz` out
  of the lines of a program whose qudits are bound per call (a `pulse.Qudit`
  argument), so a controller backend could not reset each tone at the start of
  a shot from `detail()` alone. Each line now has the frequency of its tone, as
  the plain kernel on that qudit gives it. `export_to_controller()` is
  unchanged: it still names the frequency as a symbol (#959).

### Fixed

- **A classical function declared again reads the alias its string type hint
  names as it is bound then.** Under `from __future__ import annotations`, a
  hint's value was cached per module and annotation text for the life of the
  process, so a notebook cell or a reloaded module that rebound an alias such
  as `Syndrome = pulse.Length[pulse.Bits, 8]` and declared the function again
  kept the old wire types, with no error.

- **A pinned compile of a kernel with a `Qudit` or `Register` parameter says
  why `.schedule`, `.metrics` and `.mlir()` need a call.** It said the kernel
  had no quantum system and to pin one with `compile(k, quantum_system=qs)`,
  which the user had done. It now says the kernel is built for the qudits and
  list lengths each call passes. The `CompiledKernel` and `compile` docstrings
  say, as the compilation guide does, that only a pinned kernel whose
  parameters are all `float` is built when it is compiled.

- **The `max_concurrent_drives` check counts each copy of a rolled loop
  once.** Where nearby edges reached the same copies, it charged them
  against its budget of 65536 once per edge, so nested rolled loops of
  about 6,400 copies failed to compile with "would play more than 65536
  copies of rolled loops one by one", at any limit.

- **A kernel call refuses a `bool` for a `float` argument.** `k(q, True)` was
  taken as an amplitude of 1.0, while `bind()` refuses a `bool`. A `bool` or
  a NumPy bool is now an `InvalidTypeError` naming the argument, as a `str`
  is.
- **Calling a `cudaq_pulse.compile()` result in a kernel names the kernel to
  call.** The tracer inlined `CompiledKernel.__call__` and the library code
  under it, and failed with an error from that code: that the call had no
  qudit handles, or, for a pinned compile, that `try` statements are not
  supported. It is now a `CompilationError` at the call that says to call
  the kernel itself.

- **A compiled kernel is retraced when a global it read changes from `0.0`
  to `-0.0`.** Its call guard compared values with `==`, and `0.0 == -0.0`,
  so a kernel that used `math.copysign(1, AMP)` kept the sign it was traced
  with. A float, a complex number, a `Decimal`, or a tuple or frozenset of
  them, is now compared with its signs of zero (and a zero `0` that becomes
  `0.0` is a change), and so is a list, dict or set that holds one at any
  depth (as items, values, members or keys); a float or complex NumPy array
  is compared by its bytes, read in place, at any strides. Warm calls cost
  no more than they did: a container without a zero is still compared by
  `==`, one with some by the objects it holds, read natively (#676).
- **`play`, `delay`, `barrier` and `measure` in a kernel name the kernel
  operation to use.** These names from other pulse-programming tools
  got a "did you mean" for the closest name in scope, often the kernel
  itself. The fix now names `drive(line, waveform)`, `wait(line, duration)`,
  `sync(line, ...)` or `readout(line, waveform)`; the code stays
  `unknown_name` (#777).

- **`controller.evaluate_expression` refuses a malformed leaf or term with
  the documented error.** An answer leaf without `"result"`, a readout,
  answer or result index that is not an int, or a term with the wrong number
  of operands for its op (one for `add`, two for `select`) raised
  `KeyError`, `TypeError` or `ValueError` from inside the evaluator, and a
  readout index of `'0'` was reported as event `0`. Each is now an
  `InvalidValueError` naming the leaf or the op, how many operands it takes
  and how many it got; a value that is neither an expression nor a number is
  an `InvalidTypeError`.

- **A system file's missing or misspelled qudit key is one problem.** The
  reader leaves such a qudit out, and each coupling, residual ZZ entry, and
  drive or readout line or detector of the control system that named it was
  reported as naming no qudit of the system, so one missing `t1_us` of a
  qudit with four couplings gave five problems. `QuantumSystem.from_dict`
  and the file readers now report only the qudit's key; an entry or line
  that names a qudit the file never declares is reported as before.

- **`result()` outside a kernel gives the in-time flag of a function
  declared with `latency_mode="timeout"`.** In a kernel,
  `fn.submit(...).result()` of such a function gives `(in_time, *answer)`;
  outside one it gave the answer alone, so between-shot code that unpacked
  it as the kernel does took the first answer value as the flag. It now
  gives `(True, *answer)`, as it did already with `result(timeout=...)`.
- **The `cudaq_pulse.classical.loop` module example waits the nanoseconds
  it stores.** It kept `wait_ns=2000.0` and passed the reader's answer to
  `wait()` as clock cycles, a 1 µs wait at 2 GHz. It now multiplies the
  answer by `pulse.ns`, as the user guide's closed loop does.
- **A waveform on a coupling line is sampled at the line's own rate.** A
  `CouplingLine` that states its own `sample_rate_ghz` (a coupler output at
  0.5 GHz on a controller whose drive lines run at 8 GHz, say) had it read
  for its timestep and its waveform memory only: `custom(12, f)` on it was
  sampled at the controller's rate (193 samples where the line outputs 12),
  so a backend sent a staircase of that waveform to the line, and
  `custom_samples(samples, 0.5)` made for the line was refused as made for
  another rate. `custom()`, and any waveform made of it, is now sampled
  again for the coupling line that drives it, as it is for a drive line of
  a controller of another rate; samples given with `custom_samples` are
  driven on a coupling line of the rate they were made for, and samples
  made for another rate are a `CompilationError` that names the line and
  its rate. On a control system of several controllers of different rates,
  a coupling line that states no rate takes its own controller's.
  `backends._coupling_pulses`, the waveform memory check and simulation
  read the samples the line outputs. The drive and readout lines beside it
  are unchanged.
- **An idle-replacement fill that fetches a coupling line no longer crashes
  the compile.** A fill that fetched its coupling line a second time stopped
  with a plain-Python `TypeError` ("Cannot create a consistent method
  resolution order"). A fill that took a coupling line or its tone before
  the kernel did, where the kernel took it first in a loop, gave an
  `InternalError` ("the program traced differently the second time"): the
  loop was unrolled in the trace the windows were planned from but kept
  rolled with the fills written. Both now compile, with the kernel's loops
  as they are without fills; a fill that does something refused gets the
  `CompilationError` that names it.

- **The docstrings of `drive`, `readout`, `shift_phase` and `set_phase`, and
  the error for a `drive` or `readout` with the wrong number of positional
  arguments, use the API's words.** They said "play" for the drive and
  "frame phase" for the tone's phase; the error said the call "plays on the
  line's own tone" and counted one argument as "1 positional arguments". It
  now says the call "runs on the line's own tone" and "1 positional
  argument" (#776).

- **A waveform called with the wrong arguments in a kernel names its
  parameters.** A wrong count gave only the counts (`gaussian: expected 3
  args, got 2`), and a misspelled keyword was reported as the missing
  parameter. A wrong count now gives the call form and what is missing or
  extra (`gaussian(duration, amplitude, sigma) takes 3 arguments, got 2:
  sigma is missing`), and an unknown keyword is named with a close
  parameter (`gaussian() got an unexpected keyword argument 'sgima'; did you
  mean 'sigma'?`). This covers `gaussian`, `square`, `drag`, `cosine`,
  `tanh_ramp` and `gaussian_square`; the code stays `wrong_argument` (#778).
- **Qudit key errors in system files are reported once.** Misspelled keys
  suggest the correct spelling, and missing required keys say what value
  to give. A layout reference to a qudit rejected for a key error no
  longer adds a second error for that qudit.
- **`ControlSystem(reference_clock_ghz=...)` checks its value as
  `Controller(clock_ghz=...)` does.** A bool or a non-number is an
  `InvalidTypeError`, and zero, a negative number, NaN or infinity an
  `InvalidValueError`, each saying "must be a positive number or None" and
  naming the value. A string or a list used to fail with Python's own
  `TypeError`, and `True` and `inf` were accepted.
- **`CompiledKernel.mlir()` and `.schedule` raise `InvalidTypeError` when
  the compiled kernel has no single program.** They raised a bare
  `TypeError`, so `except pulse.PulseError` missed it. The message is the
  same, and `except TypeError` still catches it (#782).
- **`serve_udp` keeps serving after a request it cannot answer.** A handler
  that raised, a function with no handler, or a request at no served
  dispatch key ended the server thread, and every later request timed out.
  It now answers such a request with the wire's status for it
  (`INTERNAL_ERROR`, with the handler's traceback on stderr, or
  `BAD_REQUEST`), which `emulate` reports as the call's failure, and serves
  on. A function without a handler is served by its body, as `emulate`
  does, and one with neither is refused when the server starts.
- **`controller.sample_waveform` raises `InvalidValueError`** (a `ValueError`
  and a `PulseError`) for a waveform whose parameters are not numbers, as for
  its other value errors; it raised a bare `ValueError`, which
  `except pulse.PulseError` did not catch. Its docstring has an example that
  exports a kernel and samples its drive.
- **`Pass.MERGE_WAITS` keeps two waits apart when a tone change is made
  between them.** It merged them, so the merged wait started from the line
  before both and the change was made before it: a frequency shift meant
  for the second wait acted during the first too, and every later pulse on
  the tone had the wrong phase. The waits now stay as they are, and the
  change is made after the first.
- **`emulate()` binds each answer in a window of the program, as
  `simulate()` does.** It bound every answer in the whole program and
  scheduled that again, so an adaptive loop of calls cost more per call the
  longer it ran, and its cost grew with the square of its rounds. A call
  now costs the same at any number of rounds, and the calls, outcomes and
  ends are as before.
- **`simulate(levels={...})` takes a qudit handle and refuses a key that
  names no qudit.** A key of the dict that was not an int index of the
  quantum system was dropped without a word, so the qudit kept its default
  levels: `levels={q0: 4}` simulated 3 levels. A handle now means its index,
  as it does in `result.level_populations(q0)`. A key that is not a qudit
  of the system (`99`, `-1`) or a handle of another system raises
  `InvalidValueError`, and one that is neither an int nor a handle (`"D1"`,
  `0.0`) raises `InvalidTypeError`, naming the key and the system's qudits.
  An index of a qudit the program does not use is still allowed and
  ignored. `simulate_map(levels=...)` takes its keys the same way.
- **A loop of a few hundred rounds that measures and calls a classical
  function simulates.** `simulate` walked a program with calls with two or
  three nested Python calls per round, and raised `RecursionError` from
  about 330 rounds on. The walk is now iterative; a seed draws the same
  shots as before.
- **A number a measured `if` chooses gets the answer of the classical call
  it is sent to.** The call ran in each arm of an `if` on the measurement,
  but its answer was taken after the `if`, where nothing that reads a call
  looks for it: simulation played the answer as 0, `classical_report()`
  gave `taken_cycles=None`, and the schedule ignored `result(timeout=...)`
  and placed the answer at the function's `max_latency_ns`. The call now
  takes its answer in each arm, with the ops up to the last that uses it,
  as a kernel that writes the call in both arms does.
- **The docs say how a T2* above 2 T1 is simulated.** A T2* (or T2 echo)
  given as a number and longer than 2 T1 is accepted and simulated as 2 T1,
  with no pure dephasing, while the same value given per transition is an
  error. Only the per-transition rule was written down. `PhysicalQudit`'s
  docstring and the Quantum Systems guide now state both; the simulation is
  unchanged.
- **A loop that states its period is no longer refused for a line it
  leaves on time.** The check that each line and tone leaves such a loop
  once its last round is done with it (in the schedule pass and in
  `pulse-verify`) read a phase or frequency change in a placed program
  without its line's delay, and a call on a delayed line from its start to
  the end of the copy it runs, on every line it takes: a line could seem
  held a few cycles past the last round, and a schedule that keeps the
  period was refused where the op after the loop is read (a drive or call
  written out) and passed where it is a loop. Each change is now read on
  its line's own timeline, never before cycle 0, a call on each line from
  where the function it runs first drives on it to where it last does, and
  a line and its tone each on its own. `LoopTiming.held_cycles`, read the
  same way, no longer counts a line's delay on such a change or call, nor a
  call's idle cycles before its first drive: a loop whose rounds repeat
  every 252 cycles was said to hold a line for 257, and a period as short
  as what a round holds is accepted.
- **`drive()` and `readout()` with the waveform first say that the line comes
  first.** `drive(waveform, line)` named the wrong argument but gave no fix;
  it now ends with `the line comes first: drive(line, waveform)`, and the
  same for `readout` (#779).

- **`QuantumSystem.load` and `pulse.controller` raise `InvalidTypeError` for an
  argument that is not a `str` or a path.** It names the function, what it
  takes and the type it got; `QuantumSystem.load` given a mapping says to call
  `QuantumSystem.from_dict`. They raised Python's bare `TypeError` from
  `os.fspath`. A missing file still raises the error it raised before.
- **`get_calibration` derives an unpublished amplitude at the Rabi rate the
  simulator drives with.** It left out the transition's matrix element, so
  a 1-2 `X` published without an amplitude on a transmon turned by sqrt(2)
  pi, and it read the drive scale only from the drive, so next to a
  published `X` amplitude an `X90` without one turned by about 0.66 pi / 2.
  It now divides by sqrt(upper) on a ladder's transition (a qudit with a
  carrier per transition keeps 1) and takes the drive scale that
  `drive_amplitude_scale` gives.
- **`OscillatorModel` and `TransmonModel` document their own energies.**
  Their `energies_hz` showed `SimulationModel`'s docstring, which says the
  levels are evenly spaced. Each now states its ladder,
  `k f01 + k (k - 1) / 2 alpha`, and `TransmonModel`'s says which qudits
  have every level at 0 Hz and which raise `InvalidValueError`; the API
  reference lists both.
- **`Link` and `Processor` raise `InvalidTypeError` for a field that is not a
  number**, as `Controller` does: a bool, a string or `None` where `None` is
  not allowed, with the message they had. A number out of range, or a float
  where a whole count goes (`max_concurrent_calls=2.0`), is still an
  `InvalidValueError`.
- **`replace_idle` fills a rolled loop of one round.** A window bounded by
  syncs in a loop kept rolled (`unroll_threshold=0`) was left alone at one
  trip, "the program has no statement to write it before or after", while
  two or more trips filled every round: the sync's shift per round was read
  only from a second copy of the loop, which a loop of one round has none
  of. The one round is now filled as each round of more is. So a window
  in such a loop's body that ends the program is now filled at one round,
  also with `trailing=False`, as it always was at two or more: a window in
  a loop body where the qudit has an operation of its own is neither
  leading nor trailing.
- **A float parameter that reaches nothing moves no drive.** A call of a
  kernel with such a parameter was scheduled again when its values were put
  in, though it sets no length (`rescheduled` is False), and the copy
  scheduled lost the results of its branches and loops that nothing reads.
  Under `rcp` and `alap_rcp` that copy could be placed otherwise: on delayed
  lines, `alap_rcp` gave it the forward schedule when the kernel ended in a
  measured branch, so `export_to_controller()` and the simulation on a GPU
  put drives where the module, `schedule` and the program tree did not. Such
  a call now keeps the module's schedule, as a call whose values reach only
  amplitudes, phases and frequencies does.
- **Benchmark scripts reject non-positive counts at argument parsing time.**
  Count flags (`--repeats`, `--iterations`, `--max-calls`, `--trajectories`,
  `--rounds`, `--lines`, and negative `--warmup`) now validate through
  `argparse` and exit with status 2 before running setup, instead of failing
  later with `StatisticsError` or `ZeroDivisionError`.
- **A kernel compiled again for other line delays is what a fresh compile
  is.** The compile scheduled the module it had scheduled for the earlier
  delays a second time, and a tone change after a measured branch could
  land at another cycle than a fresh compile puts it, so the export gave its
  drives other phases, and a call of it that is scheduled again (a float
  that sets a length) skipped the pattern passes the program ran, so its
  adjacent drives were not fused. It now schedules the module from before
  scheduling, its values' uses in their order, a call of it keeps that
  schedule, and a call scheduled again is folded as a fresh compile's is.
- **A tone played on lines of other delays keeps its pulses apart.** The
  schedule kept a tone's pulses apart before the lines' delays moved them,
  so a qudit's tone driven on another qudit's delayed line could still be
  playing there when it started on its own line: with a 7-cycle delay, a
  40-cycle drive placed at 0 played until 47, and the tone's next drive
  started at 40. Each pulse of a tone now starts, as played, once the
  tone's last pulse ends as played, under every policy, in loops, in
  schedule blocks and across calls. A tone that moves to a more delayed
  line may start there earlier than before, as soon as its last pulse has
  ended as played. Programs whose lines have no delay, or whose tones play
  on one line each, are scheduled as before.
- **A kernel's `unassigned_name` error keeps its fix in `CompilationError.fix`.**
  The fix ("assign it on every path that reaches this line ...") was in the
  message but `fix` was empty, as the private error it replaces had none.
- **A time prints its exact value.** `repr` and `str` of a `pulse.Time`
  kept six significant digits, so two different times could print the
  same (`1234567 * pulse.ns` and `1234568 * pulse.ns` were both
  `1.23457 ms`) and an error message could show a value other than the
  one given. A time now prints the shortest text that names its exact
  value, in the unit it printed in before: `1.234567 ms`, `123.4565 us`,
  `20.0000001 ns`; `20 ns`, `4 us` and `2.5 ms` print as before.
- **Rounding a time no longer silently drops its unit.** `round(t)`,
  `math.floor(t)` and `math.ceil(t)` raise `UnitError` with guidance to use
  `pulse.round_duration` or explicitly convert to nanoseconds with `float(t)`.
- **The timeline labels each row with its line's role and qudits, in line order.**
  `plot_schedule` of a scheduled kernel labelled rows only `line 0`, `line 1`,
  ... in the order each line first played, so a figure did not say which row
  was which qudit's line and could reorder between schedules. Rows are now
  `drive q0`, `readout q0`, `coupling q1-q2` (the line's name for a named
  line), ordered by line number, links last as before. A plain list of events
  still draws `line N`.
- **A class made a dataclass when first used behaves as one in every
  thread.** `Problem`, `Controller`, `Processor`, `UpdateBus`, `ResidualZZ`,
  `ReadoutCrosstalk` and the controller usage classes are made dataclasses
  when first used. While one thread made such a class, another could
  briefly find its instances compared by identity, hashed by address,
  printed as plain objects, or a field set on a frozen instance. The
  dataclass is now made from a copy of the class, and each of its methods
  takes the place of the class's placeholder at once, so another thread
  waits for it or gets it, `Controller`'s own `__init__` (the one that takes
  `coupling_lines=`) included. Making the class does one `dataclass` pass,
  not two.

- **`pulse.load` of a function that calls many distinct functions takes
  time linear in their number.** Loading looked up the function each call
  runs by walking the module, to keep it, to place the call and to write it
  out, and writing the calls out walked the whole module again for each
  function it took out, so the time grew with the square of the functions.
  Each function is now looked up in one table of the module, and the uses
  of every function are counted in one walk, so the time grows linearly
  with the number of called functions, with the same program (#671).
- **alap gives one schedule for a loop, whether its rounds are walked or
  skipped.** A branch on a readout yields the lines it holds once the
  outcome reaches their controller, which can be after the program's last
  operation when its arms hold no pulse. A walked round left that instant
  out of the makespan, so the backward pass could not fit under it and
  alap gave the forward schedule; the same loop with its rounds skipped
  kept the instant and gave an alap schedule that ended a drive after the
  last operation. The instant now counts as a sync's does, outside a
  schedule block's body, which keeps its shape: the makespan reaches it,
  and alap and alap_rcp end no operation after the forward schedule's last
  one. Two cases still end one after it, by the makespan: a program that
  holds a schedule block or a call keeps its makespan, as it does for a
  sync; and where the round under the last operation cannot keep to it,
  the round scheduled again without it stands, as for a sync, where before
  the forward schedule stood. Such a program now schedules as alap under
  both, as its rounds written out do. Under asap and rcp too, a classical
  barrier after such a branch waits for the outcome: a blocking wait, a
  variable wait, or a submission on a controller that blocks on calls
  starts once the branch's lines are there, as it does after a sync.
  Before, it started before the outcome, except after a loop whose rounds
  the pass skipped.

- **`pulse.load(..., values=...)` of a function that holds a coupling line,
  on a controller with limits.** Where the controller stated `supports` or
  `max_amplitude` and a value the function is given turns a tone (or sets
  a drive's amplitude) through a call, the load was refused with the
  export's coupling-line refusal (`this program holds a coupling line,
  which is not exported ...`). It now loads as the kernel compiles with
  the same float arguments: each call's values, at load and on
  `rebind`, are checked by the check of programs that hold a coupling
  line, and a value past a limit is refused in compile's words.
- **A condition on answers kept in a name compiles with `not` on the right
  of `or` or `and`.** `c = x > 0.1 or not n > 3` and then `if c:`, where `n`
  and `x` are answers of classical calls, crashed Python with a
  segmentation fault, and so did `and`, a conditional expression and an `if`
  whose arm sets the name to `not` of a comparison. The `not` made its bit
  inside the arm of the `or`, and the test after it read that bit where it
  does not exist. That test now makes the bit itself from the condition the
  `not` was taken of, so these compile and choose as Python would. A bit
  made inside an arm from no such condition and tested after it raises a
  `CompilationError` (#760).
- **A quantum system at a drift age keeps its calibration definitions.**
  `drift(qs, age)` of a quantum system with definitions gave one whose
  `mlir_definitions` was empty and whose `as_dict()` had no
  `"calibrations"` block, though it equalled `qs`, so `pulse.load` of a
  call of a definition on its qudits was refused. It now has the
  definitions of `qs`: `as_dict()` writes them, a call runs them, and
  drifting it again or pickling it keeps them.
- **`pulse.load` of a module with a coupling line on a quantum system with
  calibration definitions.** On a quantum system with definitions, every
  module that holds a coupling line was refused at parsing
  (`custom op 'pulse.get_coupling_line' is unknown`), whether or not it
  called a definition. A module that calls no function is now loaded as on
  the system without definitions, and one that calls a definition is read
  with the ops `load` reads it with.
- **`Controller.clock_ghz` refuses a clock that is not a positive finite
  number.** An infinite clock and `True` were accepted, and a string or a list
  failed inside the comparison with a raw `TypeError`. A value that is not a
  number, or a bool, now raises `pulse.InvalidTypeError`, and a NaN, an
  infinity, zero or a negative number `pulse.InvalidValueError`; both messages
  name the value, as `Controller.clock_ghz must be a positive number or None,
  got inf`. `None`, every positive finite number and NumPy numbers are still
  accepted.
- **`simulate(handlers=)` and `emulate(handlers=)` refuse a key the program does not
  call.** A misspelled handler name was kept and never read, so the function's
  body answered instead, or the later error said the function "has no handler".
  A key that names no classical function of the program, and no function's
  template name, now raises `NotFoundError` naming the key and the functions
  called, with the closest one as a hint, before anything is simulated. A
  program with no classical call still accepts any mapping.
- **First compiles of one kernel from several threads no longer fail with
  `AttributeError` on free-threaded CPython.** When the trace of a kernel
  first asked for the line of a runtime qudit, it added an attribute to the
  kernel while other threads could be compiling it. On free-threaded
  CPython 3.14 adding an attribute moves an object's attributes out of its
  inline values, and a `compile` running meanwhile could, rarely, find none
  of them: `'Kernel' object has no attribute '_dispatcher_type'`. A kernel
  and its dispatchers now have from the start every attribute set on them
  later (lines asked, `loop_exit=` twins, pickling, line tables), so those
  writes only replace values. Calls are unchanged.
- **`export_to_controller()` (format `/1`) and `mlir("qop" | "cudm" | "llvm")` raise
  `InvalidValueError` for unresolved float parameters.** They raised a bare
  `ValueError`, while `export_to_controller(version=2)` and `simulate` already
  raised `InvalidValueError` for the same check, with the same message.
  `InvalidValueError` is a `ValueError`, so `except ValueError` keeps working.
- **`backends.unregister(name)` refuses a name that is not a `str`.** `register` and
  `get` raised `InvalidTypeError` for such a name, but `unregister` silently
  accepted a number, `None` or bytes, and raised a bare `TypeError` for a list
  once any backend was registered. It now raises the same `InvalidTypeError`
  before it touches the registry. An unregistered `str` still does nothing.
- **`EstimateLog` checks what it records and what it reads back.**
  `record` stored an iteration or a name of any type, and failed inside
  `float()` for a value that is not a number; it now raises
  `InvalidTypeError` naming the estimate and the argument
  (`t1_us must be a number, got 'fast'`), as `ParameterStore.set` does, and
  stores the optional numbers as floats like the value. `from_json` failed
  inside the dataclass for text it did not expect; it now raises
  `InvalidValueError` for text that is not a JSON array of objects, or an
  estimate with a field missing or one an `Estimate` does not have, naming
  its position (`estimate 0 has no "value"`).
- **`python -m cudaq_pulse.doctor --system` says "1 qudit".** The summary line
  always wrote "qudits", so a system file with one qudit read "with 1 qudits".
  It now uses the same singular as the process line. The module docstring also
  described `--system` twice; it now does so once, with the exit rule the code
  follows.
- **A time with a NumPy array and `+`, `-` or `/` is a `UnitError`.** With
  the array on either side, the message names the time and the operation.
  `+` raised NumPy's "truth value of an array is ambiguous" `ValueError`,
  and `-` and `/` a `TypeError` that did not mention times.
- **`doctor --setup-editor` reads every way of writing a table's header.** A
  `pyproject.toml` whose `[tool.mypy]` or `[tool.ruff]` header had a comment
  after it, or spaces inside the brackets, ended in a bare `AssertionError`;
  it now gets the same change as a plain header. A table with no header of its
  own (dotted keys) is reported with the line to add by hand, and the command
  exits 1.
- **A backend factory may use the registry.** `backends.get` no longer holds
  the registry's lock while it calls a registered factory, so a factory that
  calls `backends.available` or `backends.get` returns instead of hanging,
  and a slow one no longer makes other threads wait. Threads that ask for a
  new name at once may each call its factory; all get the same backend.
- **Placing the phase changes of a kept loop takes time in proportion to
  its rounds.** When a kept loop is written out round by round and each
  round adds to a phase it carries, by a fixed step or by a measured
  outcome, placing each round's phase change looked back through the
  additions of every earlier round for the readouts the phase depends on and
  when their outcomes are in, so this step took time that grew with the
  square of the rounds. Each value's readouts, and when their outcomes are
  in, are now found once, and the schedule is the same.
- **`get_drive_line(q, line=...)` names the qudit and its lines when no
  line has that name.** On a control system none of whose lines has a
  name, transition or Rabi scale, or with no control system,
  `get_drive_line(q, line="x")` and `get_readout_line(q, line="x")` were
  refused with only `get_drive_line: keyword-only parameters`. Where a
  line has one of those, a name that no line has was refused with the
  control system's names but without naming the qudit. Both now say which
  qudit has no line of that name, and then the names of its own lines;
  or that its line has no name, which `get_drive_line(q)` takes, and the
  declaration to add a name to; or that no line of that role reaches the
  qudit; or that the quantum system has no control system. The names the
  control system has follow.
- **A control system without controllers holds programs to its
  `max_concurrent_drives` and `max_concurrent_readouts`.** Only a system
  with a controller checked them: on `ControlSystem(max_concurrent_drives=1)`
  alone, given to `compile` or `load` or as the quantum system's own,
  `schedule="asap"` placed two drives at cycle 0 and gave no error, and a
  schedule written that way loaded as written, where with a `Controller`
  the drives were placed as `"rcp"` places them, at 0 and 40, and the
  written schedule was refused. The limits now hold with controllers or
  without, for `compile` and `load` alike, as the `load` docstring says:
  under `"asap"` and `"alap"` a program placed past them is placed as
  `"rcp"` and `"alap_rcp"` place it (`program.options.schedule` names that
  policy), a schedule kept as it is (`load` of a scheduled function, a call
  whose values move its pulses) fails with `ControllerLimitError`, whose
  message says the program does not fit the control system, and
  `controller.check(program)` lists them. An `"asap"` or `"alap"` program
  whose idle-replacement fill (`replace_idle`) plays past the lanes is
  refused, as on a control system with one controller, where it was
  filled and played past them. The scheduling guide's policy comparison
  shows `"asap"` and `"alap"` on a control system with no lanes for their
  own placement.
- **A call's length on a controller with its own clock waits out its
  feedback latency in program cycles.** A controller whose `clock_ghz` is
  not the program clock states `feedback_latency_cycles` in its own cycles.
  A compile schedules with that latency in program cycles, but a call whose
  float values set a wait's length was scheduled with the controller's
  number as program cycles, so on a slower controller the drive after a
  measurement came too early and the call was refused
  (`ControllerLimitError`). Each call is now scheduled with the latency the
  compile uses, and is the program the kernel with that length written in
  gives.
- **A compiled program that holds a coupling line and whose float values
  set a length is checked per call.** The check of a call's controller
  limits walked the program as an export does, which refuses a coupling
  line, so such a call (a wait or a waveform on a coupling line whose length
  a float sets, under a control system) raised that refusal. It is now
  checked by the coupling lines' own check, as such a program is when it
  compiles.
- **`pulse.load` says when `asap` and `alap` keep to the limits.** Its
  docstring said that a function `asap` or `alap` places past a limit on
  how many drives or readouts play at once is scheduled with `rcp` or
  `alap_rcp` instead. That holds, for `load` as for `compile`, on a control
  system with controllers, which also refuses a schedule as written past
  the limit; on one without controllers nothing checks the limits, and only
  `rcp` and `alap_rcp` keep to them. The docstring now says so, and tests
  hold `load` to what `compile` does on both.
- **A bare `round_duration(...)` in a kernel says to write
  `pulse.round_duration(...)`.** It is not a pulse operation, so the call
  raised `unknown pulse op: round_duration` and named nothing to write
  instead. The error now says to write `pulse.round_duration(...)`, which
  is not a bare name in a kernel. A misspelled operation still gets the
  suggestion it got before (#610).
- **A program with about 1,000 measured rounds simulates (Fixed #674).**
  `simulate` walked the measurement tree with one Python call per measured
  round, and raised `RecursionError` past the interpreter's recursion limit.
  The walk is now iterative; a seed draws the same shots as before.
- **A tone change on lines with a delay is made by the drive that plays
  with it (Fixed #682).** Where a tone was driven on another qudit's line
  whose delay was larger than its own line's, its change could be placed
  after the drive that plays with it. Each line's timeline now starts its
  delay late: a change is made where its line reaches it on that timeline
  (after a sync, the sync's delay on that line; before any op, the line's
  delay), and never later than the drive or readout that plays with it.
- **Measured arms that leave 0.0 and -0.0 give each its own.** The arms of
  a measurement-conditioned if that set a name to `0.0` and `-0.0`, or
  return them (`if result: return 0.0`, then `return -0.0`), gave the first
  arm's zero whichever arm ran, as `0.0 == -0.0`: a call and every shot of
  `result.returned` read `0.0`, where the program means `-0.0` when the
  result is 0 (`math.copysign` and `math.atan2` tell them apart). The same held
  in nested arms, for arithmetic on a number the measurement chose
  (`x * 0.0` with `x = 1.0 if result else -1.0`), and for an if on a number
  several results chose. The if now chooses between the two zeros, as
  between any two numbers, wherever the host reads the value (a return,
  a name read in Python, a classical function's argument); an op that
  reads such a name plays the same pulse with either zero, so it reads one,
  with no branch, and its program and schedule are as with one zero. Equal numbers
  of one sign are still one value, and NaN, ints and floats are chosen as
  before. Arms that leave `1+0j` and `1-0j` (or `0j` and `-0+0j`) are
  refused, as two other complex numbers are, where the first was kept; so
  is returning a zero that a measurement inside a kept loop chose, as for
  any two numbers, where `0.0` was returned whichever zero the last round
  chose.
- **The error a trajectory simulation states is a bound at the stated
  confidence for any distribution of the trajectories' values.** Where at
  least 30 trajectories carried a mean, its error was four standard errors.
  A level that only rare jumps reach has a bulk of tiny values and a few
  large ones, and a seed that drew few large ones stated too small an
  error: against the density matrix, 0.2 to 0.9 % of such levels fell outside
  it, where 6.3e-5 is promised. Every mean of trajectories (level
  populations, `result.errors`) now states the betting confidence interval
  for a bounded mean (Waudby-Smith and Ramdas 2023) at the same confidence,
  whatever the count. For n trajectories it is about the larger of 4.5
  standard errors (was 4) and 14 / n of the value's range; the second sets
  the error of a level that only rare jumps reach, where no bound that holds
  for every distribution can state less than 9.7 / n.
- **A kept loop with a measured arm simulates beside a coupling line with
  float arguments (Fixed #650).** Simulating such a program stopped with
  "no outcome on pulse.path for this measurement" when the values, put in,
  folded a loop of one round into its body: under `asap` a kept loop of two
  rounds runs its first round before the loop. The simulation of the
  coupling line's pulses read the program with its values put in and
  scheduled again, while the outcome paths named its measurements as the
  compiled program numbers them. It now puts the values into the compiled
  program as it was scheduled, so the kept loop simulates to the same
  state, measurements and branches as its rounds written out.
- **A program with a coupling line and float arguments simulates its
  pulses at the times it was compiled with.** Its simulation scheduled the
  program again with the values put in, which could move a pulse or a
  readout after a loop of one round or none, end the simulation earlier,
  and give other outcome probabilities than the same program with the
  values written in. It now gives the same state, probabilities,
  measurement times and end as that program.
- **`controller.check(lowered, other)` lists a program's violations in the
  order compiling for `other` lists them.** Checked for another controller
  with a shared readout line, a program listed the shared line's violation
  after its other lines' violations (and, holding a coupling line, after the
  plain lines' and before the coupling lines'); the violations were the
  same. It now comes first, as compiling for that controller lists it.
- **A program of many short kept loops in a row lowers in time linear in
  their number.** Writing each operation's timing, and finding where the
  forward schedule started an operation the backward one placed, looked
  through the rounds extrapolated for every loop of the program to find
  those of the loops around the operation: lowering took time in the
  operations times the loops, about 2.2 to 2.7 times as long for each
  doubling of loops of three rounds. Each loop's extrapolated rounds are now
  found directly, and Python's cyclic collector waits while a program is
  traced and built: it walked the growing trace several times over and found
  nothing to free. The MLIR, schedule and exports are unchanged. Fixed #665.
- **A pumped kept loop of any length after another is placed.** A Z that a
  pump follows in a kept loop is checked against where the loop's rounds
  written out place it. That check followed a line back through at most 64
  syncs, so a kept loop of 64 or more rounds after another such loop was
  marked `pulse.unplaced` ("where the rounds written out place it at other
  times in some rounds") and refused by `pulse.simulate`, and so was a kept
  loop of more than 4,096 rounds. The check now finds each time it compares
  in every round at once, as the latest of affine functions of the loops'
  rounds (what a kept loop carries in closed form), and places the Z when
  the set of rounds where the rounds written out place it elsewhere is empty
  (MLIR's Presburger library). It answers exactly or not at all (below),
  still refuses a loop whose rounds place the Z at other times, and takes
  the same time at a million rounds as at a thousand, the issue's round 16
  loops deep included. With 64 rounds or fewer in all, each round is walked
  as before. With more, a check the affine functions cannot answer (more
  than 512 of them in a value, iter args whose walks take more than 4,096
  steps to repeat, more than 4,096 cells of rounds, a period over 64, or a
  condition on two loops' rounds) is refused as not known ("where the check
  does not find where the rounds written out place it") rather than walked
  round by round. Fixed #664.

- **A long program that changes a tone no drive plays with compiles in time
  linear in its length.** Scheduling placed each phase or frequency change by
  looking down the rest of the tone's changes for a drive, and back up them
  for where they start, so a written-out program that changes a tone every
  round and never drives it (beside a coupling line or not) took time in the
  square of its rounds: 2.1 s at 6,400 rounds where 1,600 took 0.16 s. Each
  value's answer is now found once; 6,400 rounds compile in 0.5 s, with the
  same MLIR, schedule and exports. Fixed #648.

- **Two kinds of loop on controllers of several grids are scheduled in the
  same time for any number of rounds.** The schedule passes skipped a loop's
  rounds once they repeated only when each round moved by whole steps of
  every controller's grid, and compared the lanes of several controllers
  lane by lane. A loop whose lines moved by whole steps of their own grids
  only (lines on a 3-cycle grid by 66 cycles a round among controllers of
  grids 4, 3 and 5), and one whose drive lanes took turns from round to
  round under `rcp` or `alap_rcp` on controllers whose starts are known
  exactly (no `start_uncertainty_cycles`), were gone through round by
  round, kept calls or not, in time that grew with the rounds. Each now
  takes as long at 10**8 rounds as at 100, with the same schedule. A loop
  whose lines wait for an outcome read on a controller of another grid is
  still gone through round by round, and so is one whose lines move by
  whole steps of their own grids only when fewer than four rounds are left
  to skip: skipping them takes longer than going through them. Where this
  change skips rounds, they are written as going through every round
  writes them; a loop whose drive lanes take turns, which was regrouped,
  is now written as going through every round writes it, its operations at
  the same cycles, and so is a loop that was already skipped but written
  another way.

- **A loop whose drive lanes swap from round to round on controllers whose
  starts may differ is scheduled in the same time for any number of
  rounds.** Where the controllers' starts are known only to some cycles
  (`start_uncertainty_cycles`: a clock skew, or no shared reference clock),
  a lane another controller held last is free only as long after it as the
  two starts may be apart, so the schedule passes compare a loop's lanes
  with the controller that held each. Under `rcp` and `alap_rcp` the two
  drive lanes of a loop on several controllers often swap at every round,
  and such a loop was gone through round by round, kept calls or not, in a
  time that grew with its rounds. Once its lanes and their controllers
  repeat every few rounds, the passes skip the rounds after, as on one
  controller: such a loop alone, or two such loops in a row under `rcp`,
  takes as long at 10**8 rounds as at 100, with the same schedule. Two such
  loops in a row under `alap_rcp` are still gone through round by round, in
  a time that grows with their rounds, as before this change. Where a
  readout line's hold, a sync, or the outcome a branch on a readout waits
  for ends after the last operation, the backward pass of `alap_rcp`, bounded by that last end,
  still goes through such a loop round by round. One whose rounds move by
  whole steps of its own controllers' grids only every few rounds (an `h` on
  a 4-cycle grid and an `x` on a 3-cycle grid among grids 4, 3 and 5, four
  rounds at a time) is first regrouped into that many rounds, and written
  so, under `rcp` or `alap_rcp`: where its body holds no loop, branch or
  readout, it is in no loop and, under `alap_rcp`, no loop follows it, its
  rounds are whole runs, its lanes, their controllers and its times already
  moved alike over its last few runs, rounds enough are left for the
  regrouped loop to reach its lanes, and few rounds were gone through before
  it in the round of scheduling against those left; until a pass has skipped
  the regrouped rounds once, a pass that goes through them instead puts the
  loop back as it was. A loop whose lanes and controllers never repeat
  (under a `switch_penalty`, for one) is still gone through round by round:
  its lanes are compared with their controllers over at most 4 × (2(d·r + d
  + r) + 2) of its rounds, with d drive and r readout lanes (48 rounds for
  two drive lanes and one readout lane), in each direction of each round of
  scheduling, then no longer. The backward pass of `alap` and `alap_rcp` no
  longer bounds its operations by the forward schedule's last end only
  because the forward pass skipped a loop's rounds to its end, as it carries
  their ends: the schedule is the same, and the bound made a backward pass
  that goes through the rounds slower.

- **`classical.random_index` raises `InvalidTypeError` for non-integer `n`.**
  Passing a string, float, boolean, or `None` previously raised
  `InvalidValueError`; it now raises `InvalidTypeError`, while NumPy integer
  scalars such as `np.int64(4)` continue to work (#568).
- **`simulate` with a NumPy `t_end` no longer warns "overflow encountered
  in scalar divide".** Each drive term that plays throughout raised one
  `RuntimeWarning`, while a Python float was silent; the states were already
  the same (#642).
- **`controller.sample_waveform` validates `duration_cycles`.** A non-real or
  boolean `duration_cycles` now raises `pulse.InvalidTypeError` naming it, and
  zero, negative, NaN, infinite or non-whole-sample durations raise
  `pulse.InvalidValueError` instead of returning an empty or truncated array.
- **A tone changed before the kept loop that first plays it has the phases
  of the written-out loop.** A frequency or phase change on a tone of its
  own (a transition tone, `d.tones[(1, 2)]`) that had not played yet, whose
  first drive is in a loop the program keeps, was placed at cycle 0 instead
  of where the line reaches it: after `wait(d, 1001)` and
  `set_frequency(t, 5.3e9)` on a 4.7 GHz 1-2 tone, the kept loop's drives
  counted the 0.6 GHz detuning from cycle 0, 2.51 rad from those of the same
  loop written out. The change is now placed on the line the loop plays the
  tone on, after the waits before it there and no later than that drive; a
  change after a kept loop is made on the line the tone last played on
  inside it, or before it when the loop only changes the tone. The tone
  counts its phase from its own frequency until it is retuned, so both forms
  export the same phases and simulate to the same state.
- **A tone change in a branch on a readout waits for the feedback latency.**
  A phase or frequency change of a tone in an arm of a branch on a
  measurement (a readout's, or one a `pulse.call` returns), or computed from
  one, was placed at the readout's end, before the controller has the
  outcome. The export gave the update at a cycle where the controller cannot
  make it yet, and a frequency changed there ran at its new frequency through
  the latency, so the simulator played the next drive on the tone with a
  phase the controller would not give it. Every schedule now makes such a
  change where it starts an operation in that arm:
  the readout's end plus the feedback latency (on several controllers, the
  reader's own latency and the time the outcome takes to reach the controller
  of the change's line; on a readout line with a fine delay, that delay as
  well), then the line's next timestep (its controller's, or the one a
  coupling line states for itself) and the line's delay. Programs without a
  measured branch and without a coupling line are placed as before. In
  `cudaq-pulse-opt`, the pass that places tone changes takes the latency as
  its `readout-latency` option (default 0), as the schedule passes do.
- **A pump tone's change is now made where its coupling line is free, as a
  drive tone's is.** A phase or frequency change of a coupling line's pump
  tone was made where the tone was free, right after its last pump, even
  when a wait, or a sync with a busy line, kept the coupling line busy past
  it; the next pump then played with the phase gained at the new frequency
  in between. The change is now made once the coupling line is free, also in
  programs without a measurement, so a pump after a wait or a sync starts at
  its new frequency with no phase gained before it.
- **A quantum system of one qudit says "1 qudit".** Its `repr`, the `repr`
  of a quantum system with parameter drift and the doctor's "Process quantum
  system" line said `1 qudits`; they now say `1 qudit`, as
  `<QuantumSystem transmon_lattice:1 (1 qudit)>`. Two or more qudits print
  as before.
- **A program with a coupling line simulates correctly on free-threaded
  CPython.** Its simulation ran a copy of the simulate function: the same
  code object with other globals. Free-threaded CPython 3.14 caches the
  globals a code object reads, so with several threads under load the copy
  sometimes read the other function's names and failed with a `NameError`
  or a `TypeError`. The backend that maps the coupling line's pulses is now
  passed to the simulate function itself (#628).

- **The compact controller export plays a loop that sets a tone's phase
  at the phases it has.** In `export_to_controller(version=2)`, a loop kept
  as a loop took each pulse's `phase_step_rad` from its first two
  iterations. A body that plays on a tone and then sets its phase
  (`drive(d, x)`, `set_phase(d.tone, 0.3)`) plays the first iteration at
  the phase from before the loop and every later one at 0.3, so the export
  stepped by 0.3 an iteration: in 100 rounds, 98 pulses were off, the last
  by 29.4 rad. The first iteration of such a body is now exported before
  the loop, as one that sets a frequency is. A loop whose first iteration
  is in step with its later ones (a body that sets the phase before its
  pulses), or that has two iterations, is exported as one loop as before.
- **The controller export lists each phase exactly, in (-π, π].** A tone's
  phase was a running sum in double: each `shift_phase` and each stretch of
  a detuned tone was added in radians, so a pulse's phase depended on how
  many additions led to it. Ten shifts of 0.1 rad were listed as
  0.9999999999999999 rad, a kept loop's later rounds moved away from the
  same rounds written out in the last digits, and a sum of shifts past π
  was listed as it added up (3.330088 rad). `export_to_controller()` now
  counts each phase value given to a tone as a whole number of 2⁻¹²⁸ turn
  and frequency times time as an exact fraction of a turn, and rounds a
  phase once where it lists it, in (-π, π]: 1.0 rad, and -2.953097 rad for
  the sum above. A round of a kept loop is listed at its exact phase,
  however many rounds the loop runs. In the rolled export
  (`version=2`), `phase_rad` and `phase_step_rad` are each the exact value
  rounded once; a reader that adds them in double, as `controller.unroll()`
  does, is within the bound the backend program page states, modulo a
  turn, of the phase the flat export lists.
  `controller.check()` counts phases the same way.
- **The slew check reads a kept loop's late rounds at their phases, and a
  phase change as the step the line plays.** The check read a late round of
  a kept loop as an earlier round turned by a float product of its rounds
  and the step between rounds, some 1e-8 rad off after 10**8 rounds. A
  drive after such a loop that turns the tone by a whole turn
  (`shift_phase(d.tone, 2 * math.pi)` after 10**8 rounds of
  `shift_phase(d.tone, 0.5)`) was taken as a step and refused, though it
  plays on as one envelope, and after 10**16 rounds a turn by 0.5 rad was
  taken as none. The check now counts a late round's phase in the exact
  turns the walk counts phases in, so its verdict is the same at any number
  of rounds. Where two drives that touch play one tone and its phase
  changes between them, in any program, the step is now the change the line
  plays (the later drive's first sample turned by that change, less the
  earlier one's last) where it was the sum of the two samples' sizes: the
  verdicts of existing programs change, with fewer false refusals (two
  squares of 0.1 with a turn of 0.5 rad between them step by 0.0495, where
  0.2 was counted). A phase known only at run time still takes the largest
  step.
- **A `schedule=` that is not a string raises `InvalidTypeError`.**
  `pulse.compile(k, schedule=...)` and `@pulse.kernel(schedule=...)` raised a
  bare `TypeError` for a list and reported other non-strings such as `3` or
  `b"asap"` as an unknown policy with `InvalidValueError`. Both now raise
  `InvalidTypeError` naming the type given and the valid policies; a string
  policy and `@pulse.kernel(schedule=None)` behave as before (#608).
- **`pulse.load(schedule="asap"/"alap")` places a program by the
  concurrency limits as `compile` does.** On a control system that declares
  `max_concurrent_drives` or `max_concurrent_readouts`, a function that
  `"asap"` or `"alap"` places past the limit raised `ControllerLimitError`
  and told the caller to compile with `schedule="rcp"`. `load` now schedules
  it again with `"rcp"` or `"alap_rcp"`, as `compile` does, and
  `options.schedule` names the policy used; the program equals the compiled
  one, with calls or without. A function within the limits is scheduled as
  before.

- **Early validation of control-system scheduling limits.** Invalid types and
  out-of-range values for `max_concurrent_drives`, `max_concurrent_readouts`
  and `line_switch_penalty_cycles` now raise a focused error when a
  `ControlSystem` is constructed.

- **`compile(quantum_system=)` refuses what is not a quantum system.** A
  registered name such as `"transmon_lattice:2"` or a qudit handle given as
  `quantum_system=` without `control_system=` failed with an `AttributeError`
  from inside `compile`. It is now an `InvalidTypeError` that names the type
  it got, as with `control_system=`; for a name it says to make the system
  with `pulse.quantum_system(name)`.
- **`export_to_controller` checks `sample_rate_ghz` the same way in both
  formats.** In format /1, a NaN, an infinity or a string failed inside the
  arithmetic with a raw `ValueError`, `OverflowError` or `TypeError`, and a
  rate of zero or `True` was "not a whole multiple of the clock"; format /2
  let a string through as a raw `TypeError`. Both formats now check the rate
  before using it: a value that is not a number, or a bool, raises
  `InvalidTypeError`, and a NaN, an infinity, zero or a negative number
  `InvalidValueError`, each naming the value. A rate that is not a whole
  multiple of the clock in format /1 raises `InvalidValueError`, still a
  `ValueError`.
- **Close Matplotlib figure when `viz.save_schedule` fails.** `viz.save_schedule`
  now closes its figure in a `finally` block so failed writes (such as an
  unsupported file extension or missing directory) do not leak open figures.
- **`controller.unroll` says what an exported program is.** A program that
  is not a mapping, a mapping without a `"format"`, or a format /2 program
  without one of the keys `unroll` reads failed with a `TypeError` or a
  `KeyError`. It now raises `pulse.InvalidTypeError` for a program that is
  not a mapping and `pulse.InvalidValueError` for the others, naming the
  missing key. An export of either format unrolls as before.
- **`controller.evaluate_expression` refuses a term without its op, type or
  operands as documented.** A term whose `"type"` was missing or unknown, or
  whose `"of"` was missing or not a list, failed with a bare `KeyError` or
  `TypeError`, and an empty mapping was reported as `None is not a term of
  the expression vocabulary`. Each now raises `pulse.InvalidValueError` that
  shows the term and says what it lacks. Every expression that evaluated
  before gives the same value.
- **A program simulated again keeps nothing of its last system.** A program
  simulated with `quantum_system=` a system without couplings, thermal
  populations or readout crosstalk, after a simulation on a system with
  them, kept them: a program on a resonant pair coupled at 5 MHz, simulated
  for 25 ns on the same pair uncoupled, still swapped half its excitation
  (0.5 left where a program simulated only on the uncoupled pair keeps
  1.0). Each simulation now writes all it describes, empty where there is
  nothing.
- **The default step of `quantum_system=` follows the simulated system.**
  The step took the rotation of each coupling from the system the program
  was compiled for, while the simulation holds the couplings of the system
  it runs on: a coupling that turns faster there got a step too coarse for
  it, and a coupling that states its own operator called both operators.
  The step now comes from the simulated system's couplings and qudits, the
  step of a program compiled for it, and the operator is called once.
- **A branch on what an earlier branch gave is simulated.** A measurement
  result read again in an arm of an `if` on a result (`if m: m =
  readout(...)`, in one arm or both), one of two results picked by an `if`
  (`c = n`, `if m: c = m`), or a result a loop in an arm reads, and then
  tested (`if m:`) or sent to a classical function (`f.submit([m])`), made
  `pulse.simulate` stop with `RuntimeError: cannot evaluate this branch
  condition from measurement outcomes` (or `an argument of a classical
  call is neither a measurement nor a number known on this path`), kept as
  a loop and written out alike. So did a loop that is left when the
  program runs (`loop_exit="run_out"`) with a classical call in its round,
  at a budget of two rounds or more, in `pulse.simulate` and in
  `emulation.emulate`: a request sent each round, or `if
  stop.submit([s]).result(): break`. The simulation follows a program one
  measurement at a time and skips a branch whose measurement has no outcome
  yet; what such a branch gives is now undecided until then too, wherever
  it is read, where before that held only after a loop that carries a bit.
  A call that takes such a result, or the answer of a call that is not
  made yet, is made once the result has its outcome. These programs now
  simulate, with the branches, state and shots of the same source run as
  Python, and a left loop makes one call per round it starts. A branch
  condition the simulation cannot compute along the outcomes it follows
  (it divides by zero there, or a program read from MLIR text computes it
  with an operation outside the simulation's arithmetic) raises
  `cudaq_pulse.ExecutionError` (a `RuntimeError`, as before) from
  `pulse.simulate` and from `emulation.emulate`; the message names the
  operation the simulation does not compute (or the loop whose counter,
  or a number it carries from round to round, the condition reads), the
  loop or branch that hands such a bit on, or the division by zero, and
  for a program read from MLIR text the line and column of the branch. Such a condition
  stops the simulation also where a branch or a loop hands its value on
  before it is tested; after a loop it was skipped, with the pulses of
  its arms left out.
- **`controller_usage` counts a link's slot until the answer is due.** The
  link rows of `ScheduledKernel.controller_usage` counted a request in its
  slot until the kernel took the answer. The schedule and its check hold a
  slot from the submission until the answer is due, so where an answer was
  taken after it was due (under `alap` and `alap_rcp`, which take an answer
  as late as its first use allows, and under `asap` and `rcp` when its
  first use has to wait, for example behind a blocking wait), the report
  said `over limits` (`link 'service' holds 2 requests at once; it has 1
  slots`) for a program whose link never held more than one request.
  `LinkUsage.peak_slots_used` is now the most requests between their
  submission and the cycle their answer is due, under every schedule. Rows
  of programs that take each answer when it is due are unchanged. A
  control system with a processor of a link checks the rows of every link
  when a kernel is compiled or called, unless it is one controller that
  drives and reads every line (none listed), supports everything
  (`supports=None`) and has no link with `controllers` or `per_controller`
  set. On a system that checks them, a program whose old count exceeded a
  link's slots was refused (`does not fit the control system`), or, where
  the control system limits the drives or readouts at once, placed as
  `alap_rcp` when asked for `alap`, or refused when that limit refused its
  `alap` placement and the old count its `alap_rcp` placement. It now
  compiles as asked, or in the last case as `alap_rcp`, unless another
  limit refuses it.
- **A kernel with its own `schedule=` that is given an outcome and makes a
  request compiles on several controllers.** On a control system of two or
  more controllers, compiling such a kernel (for example one given a
  `readout` result that it sends to a classical call) ended the process with
  a segmentation fault under `asap` and `alap`: finding the controllers the
  kernel's operations are on, the compiler read the request's link as if it
  were a line. A request is now left out of that count, as it is on a link
  and not on a line; the kernel's other operations, its waits for answers
  among them, count as before. Programs that compiled before are scheduled
  and exported as before.
- **What several threads use for the first time at once.** Five things
  that are made at their first use could be seen half made by another
  thread, most often on free-threaded CPython and, more rarely, with the
  GIL:
  - `Problem`, `Controller`, `Processor`, `UpdateBus`, `ResidualZZ`,
    `ReadoutCrosstalk` and the classes of a controller usage report are
    made dataclasses at their first use. Threads that were the first to use
    one could get `TypeError: Problem() takes no arguments` (or the same
    for the other classes): on free-threaded CPython eight threads whose
    first compiles failed got seven such errors in place of the
    `TimingError`.
  - A classical function that takes lists of any length
    (`bits: pulse.Bits`) reads its hints at its first use and makes a
    version per list length. Threads whose first compiles submitted to one
    such function could get `CompilationError: f.submit() takes 0
    arguments, got 1`, or, in a kernel that submits to it twice, `two
    different classical functions are named 'f__1'`.
  - A quantum system made by `replace(...)` computes its tone frequencies
    when they are first read. A thread reading `frequencies` while another
    made them could get the bare frequencies of a system whose couplings
    dress them, with no error.
  - A kernel of `__main__` pickled for the first time by several threads
    at once could fail with `PicklingError: ... it's not the same object`.
  - A value that measurement results choose (`amp = 0.1` in one arm of an
    `if` on a result, `amp = 0.2` in the other) gets its attributes, items
    and operators at a process's first such `if`. A thread that came to
    its own first such `if` meanwhile could use a chosen value before all
    of them were there, and get `CompilationError: the value the
    measurement-conditioned if at line ... chose for 'amp' has no attribute
    'real'`.

  Each is now made once and seen only complete. A program of one thread
  gets what it got. A process forked while another thread of its parent
  was making one of those classes a dataclass could find the class half
  made (the same `TypeError`) or wait for ever at its own first use of
  it; it now makes the class itself, as does every process further down,
  also one given that parent's process id once the parent has exited.
- **A source build that needs the GIL refuses to be imported with the GIL
  kept off.** A build for free-threaded CPython configured without
  `-DCUDAQ_PULSE_FREE_THREADED=ON` (every preset but `free-threaded`) does
  not declare its extension safe without the GIL, and importing it turns
  the GIL on. Under `PYTHON_GIL=0` or `-X gil=0`, which keep the GIL off,
  it was imported all the same, and compiles from several threads then
  crashed the process (`Critical nanobind error`, a segmentation fault).
  That import now raises `ImportError`, which says how to run or build.
  The cp314t wheels, which declare the extension safe, are unchanged.
- **`Controller(space_updates=True)` spaces updates under `alap` and
  `alap_rcp`.** Spacing holds the later of two clashing updates back on its
  line. The late schedules place a program from its end, so a pulse that
  is held back stayed against the end, the program grew by the hold, and
  the same two updates clashed again: three drive lines on one bus, each
  with a phase shift before its last pulse, compiled under `asap` and
  `rcp` and raised `CompilationError` ("did not settle after 256
  reschedules") under `alap` and `alap_rcp`. A program that does not settle
  held back under a late schedule is now spaced from its end: the last
  clash first (of clashes at one cycle, the first in time order on its
  bus), the earlier of its two updates moved ahead with what precedes it on
  its line. The three lines then play their last pulses at cycles 60, 68
  and 76 under all four policies, in a program of the same length. A wait
  after the pulse places it while the program is scheduled and is removed
  once it is: the module and the export hold the kernel's own waits only.
  A kernel that takes values or runtime qudits, or calls a classical
  function, is scheduled again from its operations by its calls or its
  simulation, which would not keep such a move: it is not spaced from its
  end and raises as before. A kernel whose float values set a wait length
  is the exception: each of its calls is checked against the controller,
  so it is spaced from its end and compiles, and a call whose schedule
  clashes on a bus raises `ControllerLimitError` where it is made. The
  three lines above with `wait(line, length)`, `length` a float argument,
  are such a kernel: its calls are scheduled again without the moves, so
  under `alap` and `alap_rcp` every length clashes and every call raises;
  with the length written in as a number, or under `asap` and `rcp`, it
  is spaced. A program that already compiled keeps its
  schedule, under every policy; what neither way settles raises the error
  it raised.
- **A kernel that `space_updates` held back, compiled again with only other
  line delays, is spaced as a fresh compile spaces it.** It was scheduled again
  from its spaced module, whose tone changes the earlier schedule had
  already placed on its pulses, and spacing then could hold other updates
  back than a fresh compile does: of 1,216 generated kernels compiled for
  five sets of line delays in turn, 61 under `asap` and 86 under `rcp` gave
  other bytes than a fresh compile for some set. Its module from before
  spacing is now kept with the program, and other line delays alone
  schedule that module again and space it again, as a fresh compile does,
  without tracing the kernel again. A kernel without float values then
  gives the bytes of a fresh compile. A kernel with float values gives the
  pulses of a fresh compile under `asap` and `alap`, but not always its
  bytes, as before this change: a call of a module scheduled again for
  other line delays does not merge back-to-back drives of one square pulse
  into one drive, or fold a phase change into the drive after it, as a
  call of a fresh compile does. Its module text then differs, and its
  controller export can list two drives where a fresh compile lists one,
  or a phase change as an event of its own; under `rcp` and `alap_rcp`,
  which place a program by its drives and readouts, drives and other
  operations can then start at other cycles, and a call of a fresh compile
  can be refused where the compile again is accepted and checks clean.
- **`max_concurrent_drives` and `max_concurrent_readouts` tell apart the
  rounds of a branch in a loop inside a loop.** The bound the check takes
  first treated the arms of a measured `if` in an inner rolled loop as the
  arms of one round, so it took the larger arm where a then-arm of one
  round and an else-arm of a later round play together. A measured `if` in
  65 rounds inside a loop of 65 played 4 drives at once under `alap` and
  compiled for `max_concurrent_drives=3`; it is now placed as `alap_rcp`
  places it, as a program past the limit is.
- **Compiled kernels made while a kernel is first asked for a line keep
  one program per line, as the others do.** A kernel whose trace asks for
  the timestep or the sample rate of a runtime qudit's line
  (`pulse.round_duration` on it, a `float` wait length, `custom()`), on
  controllers that differ in them, keeps one program per distinct lines
  from its first question on. A compiled kernel that another thread was
  making at that moment (`pulse.compile`, or unpickling one) kept a single
  program for every qudit instead. On free-threaded CPython, threads that
  compiled such a kernel at once and lowered it on a qudit whose lines move
  in timesteps of 2 cycles and on one whose lines move in timesteps of 4
  could get a drive of 16 cycles where 14 is right, with no error, or a
  `ControllerLimitError` for a program that fits. With the GIL it takes a
  thread switch between two statements and was not seen. Such a compiled
  kernel is now found when it first looks a call up, before it compiles
  anything. A kernel with a `loop_exit=` also no longer looks through every
  compiled kernel of the process at each such question. Such a kernel, and
  one of a subclass of `pulse.Kernel`, takes at its first question a
  subclass of its class, made once per class without running the class's
  `__init_subclass__` or metaclass, and kept on the class as
  `_pulse_asking` (so `vars()` of the class shows it). From then on
  `type(kernel) is` the class no longer holds, and `isinstance` does;
  `type(kernel)` has the class's names, docstring and source, calling it
  makes a kernel of the class, and it cannot be subclassed. A kernel that
  has asked and is handed back to a second construction (by a class whose
  `__new__` keeps one kernel per function, or whose metaclass keeps one
  per class) is not initialized again: its function and options stay
  those of its first construction, where an `__init__` ran again and
  replaced them before. Calling `kernel.__init__(...)` again on a kernel
  that has asked does nothing either. Made of an abstract base class,
  `type(kernel)` has the caches and the registry of its own that a subclass
  has, so a class registered with the class is not one of `type(kernel)`,
  and a `__subclasshook__` that tests `cls is` the class does not answer
  for `type(kernel)`.
- **`exposed_cycles` counts the waits on a line.** `classical_report()`
  looked only at drives and readouts to find when the first use of an
  answer could start. A variable wait whose length is the answer, with a
  lowest length above 0, got `exposed_cycles=None`, and a fixed wait that
  held the line past the due time counted as no hold: a 600 ns wait before
  the use gave 1200 exposed cycles against a budget of 601. A wait now holds
  its line as a pulse does, and the calls of `export_to_emulator()` carry
  the same numbers.
- **The controller cost model takes a slice's length as Python does.** A
  loop over `d[:-1]` in a classical function counted 0 passes, and one over
  `d[-2:]` or `d[::2]` of 8 bits counted 8, so `Processor.usage`,
  `controller_usage` and the compile-time processor checks passed a
  function over its `max_latency_ns` or refused one within it. A negative
  bound and a step now count as Python counts them, in a loop and in
  `len(...)`.
- **`backends.validate` checks the type of `shots_count` and `tolerance`.**
  A string failed in a comparison with a bare `TypeError`, and a float or
  bool count and an infinite tolerance passed the checks, so the error was
  about the backend instead. A count that is not an int and a tolerance
  that is not a number now raise `InvalidTypeError`, and an infinite
  tolerance `InvalidValueError`, before the backend is looked up (#476).
- **Threads that first lower programs on one new quantum system get the
  frequencies of every carrier they lower for.** A quantum system keeps the
  0-1 and readout frequency tables its compiled programs record, and makes
  them larger when a program needs more carriers. With two threads at the
  first lowerings of a kernel on qudits 0 and 2 of a quantum system whose
  controllers run at different clocks, the thread for qudit 0 could keep
  its one-carrier tables over the three-carrier tables the other thread had
  just kept, and the thread for qudit 2 then used the smaller ones and
  raised `ValueError: specialize: carrier 2 has no frequency`. On
  free-threaded Python with the GIL off, a thread that asked for the tables
  of three carriers got a table of one in a few of many thousands of first
  uses. The tables are now looked at again and kept under a lock, only
  when they are too small, so they only grow; a program on carriers the
  tables already have does exactly the work it did before, also on a
  quantum system that lacks a carrier below them. A process forked while
  another thread makes tables makes its own lock and tables and does not
  wait for that thread.
- **A loop of no rounds leaves nothing in a program that keeps its loops.**
  With `unroll_threshold=0` or `loop_exit="run_out"`, `for i in range(0):`
  (or any range that comes to no rounds, such as `range(n)` with `n` given
  as 0 at the call) stayed in the program as a loop of no rounds with its
  body. The program then listed the lines only that body uses, in the
  schedule and in both controller exports, and numbered the other lines
  after them: a readout on line 1 beside a drive line that nothing runs on,
  where the same kernel at the default options has the readout on line 0
  and lists one line. A line the body acquired was acquired ahead of the
  loop, so a simulation held that line's qudit. A body that made a
  measurement result again under a name had the result leave the loop, or
  the `if` around it, as a value of its own: such a program was refused by
  the controller export, and inside an arm of an `if` on a measurement its
  simulation failed with `cannot evaluate this branch condition from
  measurement outcomes`. Nothing of such a loop is in the program now: it
  compiles to the module the loop written out gives, byte for byte, under
  every schedule, and every name the body binds holds after it what it
  held before it (an `else:` block of the loop runs, as in Python). The
  pulses a program drives, and their times, are as before; the events it
  lists can differ where such a loop stood between two equal drives on one
  line: two drives of 16 cycles on either side of it, listed as two events
  before, are listed as one drive of 32 cycles, as without the loop. A loop
  with rounds is compiled as before. The body of such a loop is no longer
  traced under these options, as it is not at the default ones: what a
  trace of it did while the kernel compiled no longer happens (a `print`, a
  second read of a property), and a kernel that was refused for what the
  trace of that body met (a subscript of an empty list, a name bound
  nowhere, an `if m: break` on a measurement without `loop_exit=`) now
  compiles.
- **A loop kept rolled leaves a second holder of a result the value it had
  before the loop.** After `m0 = readout(...)` and `a = m0`, a loop whose
  body tests `a` and ends with `m0 = readout(...)` tested, from its second
  iteration on, the readout of the iteration before: the loop carried `m0`,
  and every use in its body of the value `m0` held as the loop began became
  the carried value, the uses through `a` among them. Python, and the same
  program with its loop written out (`unroll_threshold=10**6`), test the
  readout from before the loop in every iteration. The same happened when
  the result was held in a list, a tuple, a dict, a deque or an object's
  attribute that the body reads, or in a condition or a choice kept in a
  name (`c = not m0`, `amp = 0.11 if m0 else 0.05`), and whatever the use:
  a condition, an amplitude, the bits of a classical call. And a body that
  rebound two names of one result to different values (`m1 = m2` before
  the loop, `m1 = readout(...)` and `m2 = readout(...)` in it) did not
  compile: `ValueError: packed: one loop value carried to two different
  values`. Before the body is traced, each name its code assigns that
  holds a result with any other holder is now given a value of its own to
  enter the loop on, so the other holder keeps the value it had, and two
  names that leave the body on different values are carried apart. The
  body is traced as often as before, and a loop that was kept is kept.
  Not covered, and compiled as before:
  - a loop whose body assigns to a slot of a list or a dict, whatever it
    assigns and to whichever list or dict (`u[0] = 0` on a list of numbers,
    with `a = m0` before the loop): none of that loop's names is given a
    value of its own, so a second holder that such a body reads still
    follows the rebound name;
  - a list, tuple, dict or object that the body itself makes around a
    result (`h = [m0]` in the body), and a negation, an `and`/`or` or a
    choice of a result that the body keeps in a name (`h = not m0`,
    `amp = 0.11 if m0 else 0.05`), when read after the loop, or by a later
    iteration before the body makes it again: it holds the value of the
    one iteration that was traced. A few such programs that failed with
    the `ValueError` above now compile, to a loop that reads that value;
  - a copy of a result (`a = copy.copy(m0)`): the copy is another object
    for the same value, the result has one holder by count, and a body
    that reads the copy still follows the rebound name;
  - a waveform under two names: a kept loop that rebinds a waveform does
    not schedule, with or without a second name.

  `PythonIRBuilder`, the builder that keeps every op of a trace, holds
  each result itself. There, every name of a result that a loop's body
  assigns enters the loop on a value of its own, and the op list shows the
  three ops of a loop of no iterations (`scf.for` with `ub` 0, `scf.yield`,
  `scf.for_end`) before such a loop. The program that is compiled is built
  from the packed records and is the same with or without them.
- **A loop kept rolled leaves a second holder of a condition's bit the
  value it had before the loop.** The truth of a condition on the answer of
  a classical call is a value a name can hold: `nx = not (n == 5)` and
  `x = not nx` (on Python 3.12 also `x = not not (n == 5)`). After `y = x`,
  a loop whose body binds `x` to a new such bit and tests `y` tested, from
  its second iteration on, the bit of the iteration before, also with the
  default options: where the answers are 5, then 7, 7 and 7, Python drives
  in each of three iterations and the program drove once. The same happened
  where the second holder was `not x`, `x and x`, a list, a tuple or a dict
  that the body reads, a third name, or the argument of a helper; where the
  bit is the truth of a bool answer and the other holder is the answer
  itself, its negation or a second bit made from it; where the loop was
  inside another loop, inside an arm of an `if`, or in a helper; and with a
  readout before the bit. A body that rebound two names of one bit to
  different bits did not compile (`ValueError: packed: one loop value
  carried to two different values`). Where the body leaves a name of such a
  bit on another value, the name now enters the loop on a value of its own,
  as a name of a measurement result with a second holder does, so the other
  holder keeps the bit it had and the loop stays a loop. In a kernel that
  has settled a test, or tested a number that results chose, a loop whose
  body reads another holder of such a bit may be written out instead, as
  one that a result enters that way is; its program drives the same. A
  loop whose body leaves every name of the bit on the bit (it binds none
  of them, or only moves the bit between them) is compiled as it was. In a
  kernel that has read nothing out, the loops are looked at from the first
  such bit on; a kernel without one is traced as before. A loop whose body
  assigns to a slot of a list is not covered, as for a result: none of its
  names is given a value of its own.
- **A value made in one iteration of a loop kept rolled, read after the
  loop, is refused in every case.** A kernel that keeps `c = not m` of a
  result of the loop's body, or `not` of a condition on an answer taken
  there, and tests `c` after the loop is refused with a message that says
  so. Where the schedule wrote the loop out (one that holds a classical
  call, for one), the process could end with a segmentation fault instead:
  the loop was erased with the value still read. The read is now left for
  the refusal.
- **The controller cost model does not take a loop bound one path rebinds
  as fixed.** It kept the last integer a name was assigned, whatever the
  control flow: after `k = 8` and `if bits[0]: k = 2`, `range(k)` counted 2
  trips, and after `k = 2` and a loop of 3 trips of `k = k + 2`, 4 trips.
  Both functions ran on a `fixed_cost_only` processor and were costed below
  the 8-trip path. A name now keeps its value past an `if` only when both
  arms leave it the same, and a name a loop body assigns has no value in
  the loop, so such a bound is a trip count not known when the program
  compiles.

- **A tone change made in one segment is not listed under a condition of a
  later one.** A change of a tone's phase or frequency made before a branch
  that only one arm takes is listed for the other arm, at that arm's start
  and under its condition. When an answer waited for as long as it takes, or
  a wait whose length is an answer, lies between the change and the branch,
  the controller export listed that update at the change's cycle in the
  arm's segment: before that segment starts, under a condition known only
  in it. Such a change is now one `frame_update` event where it is made, in
  its own segment and under no condition, in both export formats and with
  the loop kept or written out; one a loop's last round leaves to such an
  arm is one event after the loop, in the segment of its last round. The
  arm that plays takes the change as before, and no cycle, phase or
  frequency changes. The events before the branch are numbered one higher
  where an update moved in front of them, and so are the readouts and
  answers that conditions refer to. A change in the segment of its branch,
  and every program without such a wait or answer, is listed as before.
- **A backend whose `formats` is a string, or holds something that is not a
  string, is reported as such.** A single format given as a plain string was
  read letter by letter, so the backend was refused as reading
  `c, u, d, a, q, ...` for a missing comma; `formats = 1` raised a bare
  `TypeError`. Both, and a non-string item, now raise
  `IncompatibleBackendError` naming the backend and the value (#486).

- **A loop kept rolled places a tone change after the conditional pulse
  written before it.** In a round of `m = readout(...)`, `if m: drive(...)`,
  `shift_phase(tone, 0.25)`, the change follows the drive. With the loop
  written out it was placed where the drive ends; with the loop kept rolled
  it was placed at the start of the round, so the controller export listed
  the change before the drive, whose own phase did not have it: a backend
  applying tone changes as listed played that pulse at the wrong phase.
  For a change of frequency the place decides the phase the tone has
  gained at every later drive, so the program itself was wrong: the kept
  loop simulated to another state than the loop written out, and a drive
  after the loop was stated with another phase. The arm that does not play hands on what the
  round was given, which was free before the round began, so the change is
  now placed where the arm that plays ends, as with the loop written out,
  in both export formats and with or without passes.

- **`deadline_ns` is checked against each call as scheduled.**
  `pulse-classical-check` compared the deadline with the function's own
  latency and a send from one line, while the schedule and
  `classical_report()` count each call's wait for the other lines' requests
  on a shared link and the timeout of the wait that takes the answer. Two
  qudits calling a function with `deadline_ns=700` over a
  `Link(fixed_ns=500)` compiled with `deadline_slack_cycles` of -800, a
  `.result(timeout=...)` past the deadline compiled, and one inside it was
  refused because `max_latency_ns` was not. Each call is now checked from
  its scheduled send and budget, and the error names the wait's timeout
  when that sets the budget.
- **`pulse.simulate` rejects non-numeric `t_end` and `dt_ns`.** Passing a
  string, list, or bool for `t_end` or `dt_ns` now raises
  `InvalidTypeError` naming the option instead of failing later in comparison
  or accepting `bool` as a number.

- **`ParameterStore.set` refuses a name that is not a str, and names the
  parameter when a value is not a number.** A name such as `3` was stored,
  and from then on every lookup of a missing name failed with
  `TypeError: '<' not supported between instances of 'int' and 'str'` while
  building its own message. It now raises `InvalidTypeError` and stores
  nothing, through the constructor and `update` too. A value `float()`
  cannot convert raises `InvalidTypeError` such as `amplitude must be a
  number, got 'half'` (#483).

- **A tone change written after a point where timing can move is made no
  earlier than its segment starts.** A `shift_phase`, `set_phase`,
  `shift_frequency` or `set_frequency` written after an answer of a
  `latency_mode="blocking"` function was placed where its tone and its
  line were free, which can be before the answer is in: a change on a line
  that last played a 400-cycle readout, written after an answer that is in
  at cycle 824, was at cycle 400, in a segment that starts at cycle 824.
  The schedule now places such a change no earlier than the start of the
  segment it is in by program order (where the answer is in, or where a
  wait whose length is an answer ends at its lowest length), on the
  timeline of its tone. The time from the change to the drive or readout
  that takes it, and so the phase a retuned tone gains in it, no longer
  depends on how long the answer takes. A change at the start of each
  round of a loop of such answers has the same cycles with the loop kept
  and written out, and the round a kept loop writes out no longer has its
  change at cycle 0. Programs without such a point are scheduled as
  before.

- **A measurement carried into a loop kept rolled keeps the timelines of
  its readout lines.** A measurement read on one readout line before a loop
  and on another in it, with a classical call on it in the body, tied the
  two lines into one timeline when the loop was kept rolled: the scheduler
  joined what the loop starts the value from with what each round yields,
  although only the first round reads the first and every later round the
  second. A run-time wait that holds back one of the lines (a wait whose
  length is an answer, a blocking call) then held back the other too. With
  `unroll_threshold=0`, an 80-cycle readout on one qudit, a call on it for
  the length of a wait on a second qudit's drive line, and five rounds of a
  call on the carried measurement, that wait, a 16-cycle drive and an
  80-cycle readout on the second qudit lasted 1045 cycles, the rounds'
  readouts at 257, 434 and so on; the same program with its loop written
  out lasts 402 cycles, its readouts back to back from cycle 0, under
  `asap`, `alap`, `rcp` and `alap_rcp` alike. The round that reads the
  value from before the loop is now executed ahead of the loop, one round
  for each name the value is handed through (`m = n`), so each call is on
  one timeline; that program then has the events, the classical report and
  the duration of the written-out one, with one round ahead of its loop
  whatever the trip count. Where the requests of the loop then wait for a
  slot of their link (a link of two slots, three requests a round), they
  repeat with no period, and the scheduler executes the loop's rounds one
  by one as it does for any such loop: the program is scheduled as written
  out, and its module grows with the trip count where it did not before.
  The rounds ahead are kept where nothing that plays on a line reads the
  carried value in the loop and where they set lines apart. Left as they
  were, their lines on one timeline and their schedule as before: a loop
  whose rounds exchange such values between names (`m, n = n, m`), and
  every loop of a kernel that has one (beside an exchange, rounds ahead
  set the lines apart in another way than written out and could end later
  than before; an exchange of names that a loop in the body rebinds first
  is not recognized, and such a kernel can still end later than before
  without being scheduled as written out); a loop with a request that reads nothing of its
  rounds where only the run-time waits of the joined timeline hold it to
  them (apart, such requests go out in bursts of their share of the link's
  slots, which no kept loop holds); and every loop of a program on several
  controllers with a link that has an instance on each
  (`Link(per_controller=True)`). Programs whose carried values stay on one
  timeline are scheduled as before.
- **A loop kept rolled holds requests of several timelines over one
  link.** Where the lines of a loop wait independently and requests of two
  of their timelines go over one link, each timeline's requests repeat
  with the period of its own lines. The scheduler took the two periods on
  one link for a first round that differs from the rest and executed the
  loop's rounds ahead of it one by one, until the loop was written out:
  with `unroll_threshold=0` and a link of 100,000 slots, 200 rounds of a
  call on a measurement, a wait whose length is an answer, a drive, a call
  on a measurement of a line that wait does not hold, the wait and the
  drive again gave a module that grew with the rounds, 2000 rounds ten
  times the operations of 200. The loop is now kept, one round ahead of
  it, with the schedule it had.
- **`ParameterStore.reader` checks its `bounds` when the reader is made.**
  Bounds that were not a pair of numbers failed only when the program asked
  for the value, and bounds in the wrong order answered with a value outside
  any interval. They now raise `InvalidTypeError` (`read_wait: bounds is a
  pair (low, high) of numbers, got (50.0,)`) or `InvalidValueError` (`read_wait:
  bounds must be (low, high) with low <= high, got (100.0, 0.0)`), as the
  reader's other options are checked (#478).

- **`TransmonCircuit.flux_for_f01` and `flux_for_f12` validate `tol` and stop when bisection stalls.**
  A `tol` that is zero, negative, NaN, or infinite now raises `InvalidValueError`, and bisection
  stops if the midpoint equals either endpoint (e.g. `tol=1e-17` below float spacing).

- **Values that a loop exchanges stay two after a round run behind it.**
  A schedule may execute a loop's last round after the loop (under `alap`,
  where the last round ends differently). For a loop that exchanges two
  carried values between names (`m1, m0 = m0, m1`), that round and what
  follows it then read one of the loop's two results for both: with five
  rounds that read a measurement again where it is 1 and exchange it with
  another, the call on one of them after the loop was given no
  measurement, and `pulse.simulate` failed with `an argument of a
  classical call is neither a measurement nor a number known on this
  path`. Each now reads its own.
- **`pulse.simulate` follows a measurement that a kept loop hands from one
  name to another.** In a loop kept rolled, `mb = ma` followed by
  `ma = readout(...)` hands each round's measurement on to the next. The
  walk that runs a module round by round bound the loop's carried values
  one after another, in the order of their names: where the name handed
  to comes after the one it takes (`mb = ma`, not `ma = mb`), it got the
  measurement of the same round instead of the one before, and read after
  the loop it got the last round's whichever the order. A call on it then
  saw another outcome than the program written out gives it, or, due
  before that readout, failed with a `KeyError`. A round's values are now
  carried together, and a loop's results are those of its last round.
- **`QuantumSystem.replace` validates `name` and `attribution`.** Passing an empty `name` now
  raises `InvalidValueError`, and passing a non-string `name` or `attribution` raises
  `InvalidTypeError`.

- **Kernel cache invalidation for indirect helpers.** A cached kernel is
  recompiled when a global read by a helper changes, including helpers called
  through bound methods, class methods, `functools.partial`, callable objects,
  or dict, list and tuple lookups.
- **`GoldenSection.start` validates its interval and tolerance.** A reversed
  or non-finite interval, or a non-positive or non-finite `tolerance`, now
  raises `InvalidValueError` instead of converging immediately on step one
  or looping without converging.

- **A sync after an answer waited for, in the controller export.** A
  `sync` after the answer of a `latency_mode="blocking"` function was listed
  at the cycle its lines stood at before it, which lies before the start of
  the segment the answer opens, so its time from its segment's start was
  negative. It is listed at its segment's start. Only that cycle changes:
  the pulses, the segments and the keys of the export are as before.
- **Finding the line of a rejected value stops nothing in other threads.**
  To name the kernel line of a value the compiler rejects (a zero `sigma`,
  a NaN amplitude), the compile traces the kernel again with Python's
  `sys.monitoring` events on, which reach every thread. Another thread that
  started a function of its own meanwhile had the tracer's internal `_Stop`
  raised in it, which `except Exception` does not catch, so a worker or the
  main program died while the compiling thread got its `CompilationError`.
  The events now act in the compiling thread alone.

- **A call bound again on other qudits without its values.**
  `call.bind([], carriers, target)` on a call of a kernel of any qudits with
  float parameters raised a bare `IndexError`. It is the `InvalidTypeError`
  the module without values gives, naming the parameters whose values are
  missing; too many values are refused the same way.
- **Idle replacement in a loop inside a loop.** `replace_idle` raised an
  `InternalError` for two kinds of kernel. A window between the rounds of
  an inner loop is written at the end of the inner body, so its fill also
  runs after the inner loop's last round in every round of the outer loop;
  only the stretch after the last round of all loops was counted and
  checked for room ("runs 4 times where the windows it fills report 3").
  Such a window is now filled in each of those stretches and reports their
  rounds, or is left alone and says so when one of them has less room.
  (When such a window is left alone under `rcp` or `alap_rcp` because its
  fill would move another operation, the stretches after the inner
  loop's last round that run on into the next round of an outer loop are
  windows of their own, tried as the others are, together with the
  windows kept. A stretch that is filled is listed as a filled window; one
  that cannot be filled is counted as one more round of the window left
  alone, where a stretch as long as that window was listed as a window
  of its own before.) And
  a filled program whose schedule lists a loop's rounds in loops of
  another shape than the plain program's (a round apart from the others)
  was taken for a kernel that "traced differently the second time". Where
  the two programs first differ at a `sync` or in the number of their
  operations, the operations are now compared execution by execution, for
  up to 65,536 executions: the program is kept when none moved, and an
  operation that moved is reported as any other is (a `CompilationError`
  under `asap` and `alap`, the window left alone under `rcp` and
  `alap_rcp`). With more executions the comparison is not made: under
  `asap` and `alap` the error says that it was not, and under `rcp` and
  `alap_rcp` the window is left alone and says that whether an operation
  moved was not checked. A difference first seen at a drive, readout or
  wait is reported at once, as before.
- **The idle stretch after a loop's unwritten last round is a window of
  its own, and what follows it is filled where it is planned.** When a
  window between a loop's rounds has no statement to be written at,
  nothing is written in the last round's cycles after the loop either.
  When the qudit idles longer there than between the rounds, those
  cycles were counted as one more round of the window between the rounds
  if the program compiled at once, and listed as a window if its windows
  were tried one at a time under `rcp` and `alap_rcp`; they are now
  listed on their own in both cases, left alone for the same reason,
  with their real start and length, and the window between the rounds
  counts its own rounds. (A stretch exactly as long as that window is
  one more round of it whenever the program compiles at once, as before;
  a program that compiles at once only now had it listed as a window,
  after its windows were tried one at a time.) Under `asap` and `rcp`
  the fill of the window that follows played from where the line is
  free, that much earlier than its window says, so a window could be
  listed as filled with its pulse before it, and the fill could cross
  the qudit's own readout (an `InternalError` when its pulse met the
  readout). A wait now holds what
  is written there where it is planned, in every program that compiles
  with it; in one that does not (the held pulse can take the drive lane
  of another fill under `rcp`), the fill plays earlier as before, its
  window is listed where it plays, and, when that window ran up to the
  line's next sync, the cycles the qudit idles through from where the
  fill's window now ends to that sync are listed as left alone where
  they are as long as the threshold.
- **`emulate()` does not count the replay of a shot's decoder calls as the
  decoder's time.** In process, a CUDA-Q QEC `get_corrections` or
  `get_logical_measurements` resets the decoder and replays the shot's
  earlier calls of it, and the default `service_time="measured"` timed that
  replay with the read: the answer's latency grew with the shot's rounds,
  so a decoder that answers in time was reported late once a shot had
  enough of them, and the shot took the timeout arm. Only the read is timed
  now, as over `serve_udp`, where the decoder keeps its state and replays
  nothing.

- **`round_duration` and `custom()` on a line that has had an operation,
  where the controllers' timesteps or sample rates differ.** A kernel lost
  track of the line's qudit after the line's first operation.
  `round_duration(line, 13)` then rounded to the timestep every controller's
  divide (16 cycles on a line that moves in timesteps of 2, where it gives
  14 before the first operation), so the pulse was a different length; and
  a drive of `custom()` samples on such a line, or in a loop, was refused
  as if the line were a runtime qudit's. Both take the line's own
  controller, wherever in the kernel they are asked.
- **A centered idle fill starts on a timestep of its line.** The wait
  `replace_idle` writes before a centered fill was half of what the fill
  leaves over in its window, whatever the line's timestep: a fill of 14
  cycles in a window of 392 on a line that moves in timesteps of 2 was to
  start 189 cycles in, and the program was refused
  (`ControllerLimitError: ... 189 cycles isn't a whole number of
  timesteps`). The half is rounded down to the line's timestep: that fill
  starts 188 cycles in and is followed by a wait of 190. A fill whose half
  is whole timesteps, a fill at the start or the end of its window, and
  every fill on a line whose timestep is one cycle are where they were.
- **`segments()` of a call that binds a wait length.** A kernel with a
  `float` wait length is scheduled at its lowest lengths and again with each
  call's values. `segments()`, and the `segments` of the controller export,
  gave the starts of the first of the two, so a segment opened after such a
  wait started too early and did not move with the call's value. They are
  those of the call's own schedule, as its events and its duration are. A
  segment starts where its opener ends at its lowest length (the opener's
  start plus that length), as before.
- **Under `alap`, a loop kept rolled in an arm on two controllers plays as
  unrolled.** A loop in an arm of an `if` on a readout, playing lines of two
  controllers that move by different distances each iteration, lowered
  only the arm's start of no one controller for the iterations it skipped,
  and the `if` charged that start the largest latency of any controller.
  One controller's line then played at its asap times: with two controllers
  and no reference clock, 50 rounds on a second controller's line started at
  cycle 62 rolled and 1660 unrolled. Each controller's start in the arm now
  moves with its own lines, as in a loop whose lines all move alike, and so
  does the start of a controller whose line the loop only syncs with one of
  its own. A loop whose lines are all on the readout's controller was
  scheduled wrongly too: the readout was to end the other controller's
  latency before the arm, and where it had no room for that the asap
  schedule stood (three rounds of a 5-cycle and an 8-cycle drive after a
  40-cycle readout, with a 4-cycle drive on the first line after them,
  started the first line at cycles 40, 45 and 50 rolled and 45, 50 and 55
  unrolled). A loop that holds another loop moves each controller's start
  too, also by the starts of the iterations the inner loop leaves out. A
  few such loops that
  compiled rolled only because their `alap` schedule gave way to the asap
  one are now refused, as their unrolled form already was: a `sync` in them
  lines up pulses of controllers that share no `reference_clock_ghz`, which
  then land within 1 cycle of where they are meant to, more than an
  `alignment_tolerance_cycles` of 0 allows; the message names the remedy (a
  shared reference clock, or a tolerance of 1).

- **A kernel of any qudits is scheduled as the kernel written for the
  qudits a call binds.** A kernel with `pulse.Qudit` parameters is scheduled
  once, before its qudits are known, and a call that bound no `float` kept
  that schedule: the delay (`delay_ns`) of a line it was placed on moved
  nothing. A 400 ns readout placed on a readout line delayed 30 ns started
  at cycle 0 of a 2 GHz clock and the program lasted 400 ns, where the same
  kernel written for that qudit starts it at cycle 60 and lasts 430 ns. The
  call's events, its `duration`, its exports and its simulation were all
  without the delay; a call that bound a `float` had the delay in its
  events, and not in its `segments()` unless the value set a wait length,
  nor in its simulation on the CPU. On several controllers such a call was
  also placed where every controller's timesteps meet and waited for the
  longest feedback latency of any of them, where a call with a `float` was
  not. A call is now scheduled again with its lines placed wherever the
  control system lists one of them (a delayed line, or any line of several
  controllers), under every schedule policy, and its events, `segments()`,
  `duration`, exports and simulation all read that schedule: on two
  controllers with feedback latencies of 100 and 300 cycles, a measured
  branch on the first one's qudits follows its readout after 100 cycles, not
  302. A call on lines the control system does not list shares the schedule
  made before, which is the written kernel's there.
- **What a trace takes of a runtime qudit's line is taken for the qudit a
  call binds.** On controllers with different timesteps or sample rates, a
  kernel with `pulse.Qudit` parameters was traced once with what fits every
  controller: `round_duration(line, 13)` on a runtime qudit's line gave 16
  cycles on a line that moves in timesteps of 2, where the kernel written
  for that qudit gets 14; a `float` wait of 30 cycles on it was refused for
  the controller that moves in timesteps of 4; and `custom()` on it was a
  compile error. A trace now takes them of the line of the qudit its call
  binds: the durations, the check and the samples of the kernel written for
  that qudit. Such a kernel has one program for each distinct combination
  of timestep and sample rate its runtime qudits' lines have, traced once
  by the first call with that combination, as compiling the written kernel
  for those qudits would trace it, and shared by the later ones. A kernel
  whose trace takes none of these, and every kernel on a control system
  whose controllers move in one timestep at one rate, is traced once as
  before. Calls made from several threads before the kernel's first trace
  is done wait for it, and each then takes the program of its lines if one
  is there: a program is traced once, whichever threads ask for it first.
- **`exposure` of a kernel of any qudits.** A call of a kernel with
  `pulse.Qudit` parameters gave an empty table: its rows were read from the
  module without the call's qudits, whose lines have none. They are read
  from the call's placed module and are the rows of the same kernel written
  for those qudits.
- **`exposure` of a call whose float values set a wait length.** Its rows
  were read from the module without the call's values, whose waits stand at
  their lowest lengths: a 5 µs wait a `float` parameter sets counted as no
  time at all, with idle 0, decay 0 and `exact` true, though `duration` and
  `summary()` of the same call count it. The rows are now read from the
  call's own schedule, as `duration` is, and equal those of the kernel with
  the lengths written in. The module without values (`generic`) keeps its
  lowest lengths and marks every row as not exact.
- **A sum's operands keep their amplitudes in `shape_key`.** An operand's
  amplitude was dropped as an overall factor is, so
  `wf_add(gaussian(40, 0.1, 10), square(40, 0.05))` and the same sum with a
  Gaussian of amplitude 0.4 had one key, though their samples are not
  proportional: the format `/2` export gave them one `shape_id`, and the
  waveform memory check counted them once. The operands of `wf_add` and
  `wf_sub` now keep every number, and a `float` parameter that sets an
  amplitude inside a sum reaches `"shape"` in `parameters`. The factors of
  `wf_mul` still drop theirs.

- **An `if` / `elif` chain on measurement results tests each result
  once.** Inside an arm of an `if` on a result the result is known, but a
  test of it there (the next arm of a chain, the other side of an `or`,
  the same test in a helper called in the arm) was compiled as another
  `if`, one arm of which no outcome reaches. Every such arm was traced,
  scheduled and exported, and doubled what came after it: a chain of
  eight arms on three results (`if m0 and not m1 and m2: ... elif ...`)
  compiled to 9,840 ifs and 3,280 conditional drives, on four results to
  87,380 ifs, and on six it did not finish. Such a test is now the way
  Python goes: the chain is 7 ifs and 8 conditional drives, as the same
  chain on a number is. An arm no outcome reaches is not traced, so its
  ops are not in the program, it does not lengthen the schedule (a 4,000
  cycle drive in one held the ops after the chain back), Python code in
  it does not run, and what it would be refused for is no error. A test
  of a number that results chose and a test of a condition kept in a
  value leave out the settled results in the same way, and an `if` on a
  kept condition settles, for its arms, the results its truth forces
  (with `c = s0 and s1`, both in the first arm of `if c:`). A test of a
  kept condition inside an arm of an `if` on the same condition, or on
  its opposite, is the way Python goes as well, whatever results its
  truth leaves open: `if c and c or (not c and (not c)):` has the ifs of
  one test of `c`. A kept condition that a loop's body tests on results,
  one of which the body rebinds (`c = m1 and m0`, then
  `m1 = readout(...)` and `if c:` in the body), means the result from
  before the loop: such a loop is written out round by round, where it
  compiled to a loop that tested each round's result. Which conditions
  are tested on their results depends on the Python that compiles the
  kernel: CPython 3.14 and later jump from the test of `m2` in
  `c = (m2 or m1) and m0` past the test `and` makes, so that no value
  of `m2 or m1` exists before the loop; the loop is kept on 3.12 and
  3.13 and written out from 3.14 on, and the program does what Python
  does on each. Tests that
  stay ifs as written: one whose value is used as a value
  (`x = m0 and m1`, `amp = 0.6 if m0 else 0.7`); one, in a loop that is
  kept as a loop, of a result from before the loop; and one outside the
  arms of the `if` that tested the result. The controller export gains
  no term. After a test that was settled, a `for` loop whose body rebinds
  a name of a result and reads another holder of the same result (another
  name, a list, a value it chose), or rebinds two names of it, is written
  out round by round instead of kept as a loop: an arm that is not traced
  rebinds nothing, so the holders it would have told apart are still one
  result, and each round needs its own. Where the arm that is not traced
  went on to a loop's next round (`continue`), the statements after the
  `if` are traced in each of its arms, as before, and both arms now bind
  their names: a tuple of the same items is one value after the `if`; any
  other value that each arm makes for itself (a list, an array, an
  object, an iterator) leaves its name without a value after the `if`, as
  a name bound in one arm only, and a read of it there is refused. The
  same holds after an arm that is not traced ended the kernel (`return`).
  Where the iterator of a generator expression made before such an `if`
  is still held in a name, the `if` is refused as before. A value made
  from a measurement result of a loop's body and tested after a loop that
  is compiled as one loop (`c = not m` in the body, `if c:` after it)
  raises a `CompilationError` that says so; it was a `RuntimeError` from
  scheduling ("operand #0 does not dominate this use").
- **A condition kept inside an arm of an `if` compiles.** A condition on
  measurement results that was made inside an arm of an `if` and tested
  after it, as the right side of `and` / `or` is
  (`c = m0 and m1 or (not m2 and m1 or (m2 and not m1))`, then
  `if c and c or (not c and (not c)):`), was tested as a value that
  existed only in that arm. Compiling such a kernel ended the
  process with a segmentation fault, did not return, or raised a
  `RuntimeError` ("lowering selects failed") that named no line. The
  condition is now kept on the measurement results it tests. One on a
  result of a readout made inside the arm (`x = m0 and readout(...)`)
  tests what does not exist after the `if`: a test of it there is a
  `CompilationError` that names the `if`. A number or a waveform made
  inside an arm was refused where the arms join, also in a kernel that
  never used the name again; it is now refused, with the same reason,
  where an op or a test is given it.
- **A number keeps its value through `and`, `or` and a chained
  comparison on measurement results.** With `a = 0.5 if s0 else 0`, the
  amplitude `a or 0.25` was exported as 1.0 where `s0` is set (Python:
  0.5), a test such as `if (lo * 4 or 7) == 4:` was constant false, and so
  was `if (lo if 0 < lo <= 1 else 7) == 1:`. `and`, `or` and a chained
  comparison keep a value on Python's stack across the `if` that tests
  it, and the arm that left it there was given the truth the test found,
  True or False, in its place: right for a measurement result, `not` of
  one and a condition kept in a value, wrong for a number. That arm now
  holds the number: one that measurement results chose (narrowed to the
  arm), a plain number a chained comparison keeps
  (`0.75 if b < 0.5 < 1 else 0.5` gave 0.0 for 0.5 where `0.5` was also
  an arm's value) and an answer of a classical call (`if (n or 7) == 5:`
  never drove). Where the other operand is a measurement result, `not` of
  one or a condition (`x = a or s1`), the value is the number where the
  number decides and True or False where the result does, as in Python:
  `if x:`, `not x` and `0.3 if x else 0.1` compile as before, and
  `if (a or s1) == True:` now compares 0.5, not its truth, where `s0` is
  set. Still refused: an `if` on such a value where an answer of a
  classical call and a measurement result both take part. Programs
  without such an expression compile as before.
- **`SimulationResult.level_populations` and `level_population` take a
  NumPy integer for the qudit and the level.** A value from `np.arange` or
  `np.argmax` was refused as a qudit or level the result does not have,
  while the rest of the library takes a NumPy integer where it takes an int.
  A bool and a float are still refused, with the same messages (#482).

- **A loop of calls on two controllers stays one loop when each controller
  repeats with a period of its own.** With `Link(per_controller=True)`, each
  controller's calls keep their own order on its instance of the link, but
  the check that a rolled loop repeats as one pattern read the link as one
  line for all of them. A loop whose controllers repeat with different
  periods (a call per controller in a round, the lines of each controller
  synced apart) was therefore written out, one iteration per scheduling
  round: 1,000 rounds held 2,000 drives and 2,000 submissions in the
  module, against 2 and 2 with one `sync` of all lines, and the number of
  scheduling rounds grew with the rounds. The submissions of each
  controller's instance are now a line of their own in that check, so the
  loop is kept. Every pulse and every call keeps its time; a call's
  `iteration`, in the classical report and in the exports, numbers its
  round as in any kept loop, where the copies written out had none. In the
  controller exports of such a loop the events carry their `iteration` as
  the calls do, and a phase or frequency shift made by an answer is listed
  in `frame_updates` at the start of the pulse it applies to, as in any
  kept loop; the copies written out listed it where the line stood before
  it waited for the answer.
- **A `return` after a measurement-conditioned `if`/`else` traces.** Python
  compiles a short `return` that follows an `if`/`else` into each arm, so
  `if m: ... else: ...` followed by `return m` was refused with `a
  measurement-conditioned branch cannot return a value`, as was the same
  `return` written in an arm and after the `if` (`return m, m2` in both
  places). When every return the arms can reach is one statement that reads
  names and constants and builds tuples and lists of them, the arms now
  meet at that statement: the `if` is traced as any `if` with a join, the
  statement once after it, and the program is the one of the kernel
  without the `return`. Arms that end with different returns, of which
  only one returns a value, whose return does more than read (a call, a
  subscript, `not`, a comparison, a conditional expression) or that return
  inside a `for` loop are refused with the reason; arms that reach the
  return by a `break` are refused as before. The join is found the first
  time an `if` on a result is traced in a process, and what a function
  returns is looked at once for its ifs, or again for an `if` that the
  earlier ones do not lead to. Later compiles do the work they did, and so
  do importing the package and kernels without such an `if`.
- **A per-controller link keeps its instance for a call in a loop whose
  answer is branched on.** With `Link(per_controller=True)` on several
  controllers, a call runs on the instance of the controller that reads
  its measurements and uses its answer. Finding that controller stopped at
  a value a loop carries: after `if f.submit([m]).result()[0]:` in a
  loop, the line the branch leaves on goes round the loop, so the call's
  controller counted as unknown and the link's calls shared one set of
  slots (`ClassicalCall.controller` was `None`; two controllers' calls on a
  one-slot link ran one after the other). The same held for an answer that
  shifts the phase or frequency of a tone that goes round the loop (a tone
  driven in the round before the shift, or a readout tone), and for a
  branch before a loop that plays on its line. A carried value is now
  followed as in the loop written out: into the loop, to the next
  iteration while the loop has one, and out of it.

  What counts as using an answer over such a link is now what the answer
  decides: a pulse in a branch on it, a pulse whose amplitude, waveform or
  length it sets, and the pulses of a tone whose phase or frequency it
  shifts. What a branch on it hands on carries it further: a tone an arm
  shifts, an outcome an arm reads out, a number an arm sets. A line that
  only waited for an answer is no use of it, so a `sync` of that line
  with another
  controller's lines no longer makes the call one of two controllers: such
  a program was refused when its loop was written out and ran its calls
  one after the other, with no controller, when the loop was kept. Now
  both forms compile alike, each call on the controller it decides a pulse
  on, and the calls of two controllers in one round go out together. A
  call whose answer decides a pulse of another controller than the one
  that reads its measurements, directly or through what a branch on it
  hands on, is refused in both forms. A `sync` inside an arm of a branch
  on the answer compiles: every line leaves a branch at the later of its
  arms' ends, so the other controller's line goes on at one cycle
  whichever arm is taken, and that controller's export lists the sync
  with no condition (a wait whose end only a run tells cannot be in an
  arm). That holds for the one such program that compiled before too, an
  answer taken when it comes with nothing of the other controller after
  the `sync`: its export listed the sync under a condition on an answer
  that controller's instance of the link never receives, and now lists
  it with none. The answer's budget counts no second controller's start
  uncertainty. Programs on one controller, calls over a shared link, and
  loops whose answers set an amplitude only, compile as before.
- **A long rolled loop with a run-time wait is counted against
  `max_concurrent_drives` as the loop written out.** For a loop kept rolled
  whose trips each wait a length computed at run time, the controller check
  counts the trips it does not walk together, as the most that trips in a
  row play at once. It held that count from the first of those trips to
  the end of the last, where only that trip's last pulses still play, so
  the pulses of the loop's last trip, which the check lists, were counted
  on top of pulses that had ended. A loop of 100 trips on two drive lines
  that wait together, with `max_concurrent_drives=2`, failed with
  `ControllerLimitError: ... 3 drives can play at once` under `alap_rcp`
  (and, with five drives in a row on one of the lines, under `rcp` too),
  although only two lines play in it and the same program compiled with
  `unroll_threshold=10**6`. A count past the limit is now taken again with
  those trips counted as they are scheduled where only the first of them
  play, and where only the last do; a count within the limit stands as it
  is. The same count serves `max_concurrent_readouts` and a shared line's
  `max_concurrent_tones`. A count past a limit that some run reaches is
  reported as before. Under `asap` and `alap` a program the check refuses
  is placed again as `rcp` and `alap_rcp` place it, so such a loop, refused
  wrongly, compiled with that placement instead of its own: these programs
  now keep their `asap` or `alap` schedule, which is the written-out
  program's (100 trips of two lines synced after each wait, under `alap`
  with `max_concurrent_drives=2`: 9.9585 us before, 9.1665 us now and
  written out).
- **Under `alap_rcp` with limited drive lanes, two calls on one link keep
  their order.** An eager call keeps its time under `alap_rcp`, and a
  `submit="lazy"` call after it on the same link is placed from the pulse
  its answer feeds. With `max_concurrent_drives`, lanes handed out from the
  end of the program can place that pulse earlier than they do from its
  start, and the lazy request with it, before the eager request has ended:
  an eager and a lazy call on one readout's outcome, then drives on three
  lines with `max_concurrent_drives=2`, failed with `RuntimeError: pulse
  scheduling failed ... submission on link 0 starts at 13, before the one
  before it in program order ends at 14`. The scheduler now sees that, and
  the program is placed from its start, as under `rcp`, like any other
  whose placement from the end does not fit. With `schedule="alap"` on the
  same control system the same kernels failed with `ControllerLimitError:
  ... 3 drives play at once ... compile with schedule="rcp" or "alap_rcp"`:
  `alap` places a program past a limit again as `alap_rcp` does, which
  failed. They compile now too, placed as under `rcp`.
- **Errors about a kernel's own Python name a pulse value by what it
  is.** A message that quoted a measurement result, a line, a tone or a
  waveform printed its name in the IR: `int(not s0)` on a result gave
  `failed to evaluate int([(not %v12:measurement)])`. It is now `cannot
  trace int() of (not measurement): a measurement result is known only
  when the program runs`. The same holds where a pulse value is given to a
  Python call, as an index of a list, tuple or string (slices included), as
  a duration, amplitude, sigma, phase, sample or wait bound, as a `range()`
  bound, to `round_duration`, to a comparison or `&`, and in place of a
  line or waveform (`wait duration must be an integer number of clock
  cycles, got a measurement result`). A message states a cause only where
  the pulse value is the cause; a call or subscript that fails for another
  reason keeps Python's message, with the value named in the arguments.
  Error codes are those of before. One kind of error changes class: an
  operator given a line, tone, waveform or qudit (`d + 1`, `x += 1`, `0.5
  * waveform`), and a unary operator on `not result`, raised a bare
  `TypeError` and now raises `CompilationError` with the code
  `runtime_value`; for a waveform the message names the function to call
  (`wf_scale`, `wf_add`, `wf_sub`, `wf_mul`). Not covered: where Python
  words the message itself it names the value's class (`sum([s0, s1])`,
  `list(d)`, `iter(d)`, `divmod(d, 2)`, `pow(d, 2)`, `hash(not s0)`,
  `math.fsum([d, 1.0])`, a NumPy conversion of a pulse value), `str()` of a
  pulse value is its IR name, and the messages for `|`, `^` and `<=` with
  a list or tuple that holds a pulse value, for `in` a list on a line,
  attributes and iteration of `not result` or of a comparison, `[*d]`,
  calling a comparison and `type(d)(1)` read as before. Messages about
  plain values read as before.
- **`QuantumSystem.qudit("")` no longer returns a qudit without a label.** An
  empty label matched the first qudit that had none, so a label read from a
  file or a table that turned out to be empty picked a qudit without an error.
  It now raises the `NotFoundError` an unknown label raises, which names the
  system's labels or, on a system whose qudits have no labels, says they have
  none. Every non-empty label finds its qudit or is refused as before.

- **A computation Python refuses while a kernel traces is a
  `CompilationError`.** An operator on values known while tracing that
  raised an `ArithmeticError` or a `ValueError`, or a subclass of one
  (`square(8, 1 / 0)`, `10.0 ** 400`, `1 << -1`, `x /= 0`, an operator of a
  helper object), left the trace as that bare error. It is now a
  `CompilationError` with the code `python_error` that names the operation
  and its operands (`failed to evaluate 1 / 0: division by zero`) at the
  kernel line, as a failing subscript or helper call already was; a long
  operand is cut short. A pulse operation given a number no float holds, by
  position or by keyword (`square(8, 10**400)`, `gaussian(32, 0.1,
  sigma=10**400)`), raised a bare `OverflowError`; it is now a
  `CompilationError` with the code `wrong_argument` that names the argument
  (`square amplitude must be a number a float holds, got 10000000... (401
  digits)`). Code that caught `ZeroDivisionError`, `OverflowError`,
  `ValueError` or, for the operators above, `TypeError` around a compile
  no longer catches these: a `CompilationError` is a `RuntimeError`. A
  `TypeError` of an operator on plain values, an error of any other class
  and an error cudaq-pulse raises itself are raised as before.
- **A detector shared by several readout lines is checked on every path.**
  With `Controller(detectors={...})` mapping several qudits to one
  detector, a readout was held only against the readout that started last
  before it. Under a measured `if` whose arms read different qudits, a
  readout after a short readout in one arm was accepted while the long
  readout in the other arm still held the detector: for example a readout
  at cycle 72 after arms reading over cycles 40 to 140 and 48 to 56, with
  16 cycles of recovery. A readout is now refused when it starts before
  the end plus `detector_recovery_cycles` of any earlier readout on its
  detector that it can share a path with, in flat programs, in rolled
  loops and for each controller of a control system, and the violation
  names the readout that frees the detector last. Readouts in rolled
  loops are held against every iteration, from the loops' periods,
  whatever the number of iterations; only when pairing the iterations of
  two readouts takes more than 32,768 trials (several long loops of
  different periods around each) are the first two iterations and the
  last of those loops compared alone, as all rolled loops were before.
  Where the readouts that overlap are in rolled loops that are not in
  step and listing them takes more than 1,048,576 copies of the loops
  played one by one, compiling ends in the `ValueError` of that limit,
  which names no readout, as it does for other checks of loops that long.
  Programs whose readouts on one detector do not overlap on any path
  compile as before. The
  `Controller` documentation said readouts on one detector "are
  serialized"; they are checked, and the scheduler does not move them.

- **A schedule that cannot hold a declared limit raises the library's own
  error.** A call that cannot answer within its function's
  `reaction_deadline_ns` or `deadline_ns`, a kernel over its
  `max_duration_cycles` (or with a wait or an answer that nothing bounds
  under one), and a request or an answer larger than a slot of its link
  raised a plain `RuntimeError` headed "pulse scheduling failed", with
  `loc(unknown)` and the operation as the module prints it. The timings now
  raise `TimingError` (`code` `timing`) and the slot size a
  `CompilationError` (`code` `control_system`), each with one `Problem` per
  limit: the function as the kernel names it, the kernel line that calls it
  (`file`, `line`, `source`; the lines, in the message, when it is called
  on several), the cycles that do not fit, and in `fix` the least value, to
  a thousandth of a nanosecond, that fits every call of the function: a
  missed `reaction_deadline_ns=300` says "raise reaction_deadline_ns to
  400.5 or more". The line is found by tracing the kernel again without
  its host code: a call after the first host call is not found, and a
  call found before it is named in the message as one that may not be the
  only one. Both are `RuntimeError`s, as before. A schedule that fails for
  another reason raises what it did.
- **`Calibration.entry` and `value` name the missing part of a path.** A
  path the calibration does not have raised a bare `KeyError` naming one
  key, or a `TypeError` when it went on below a value. Both now raise
  `pulse.NotFoundError` naming the calibration, the whole path and where it
  fails, such as `calibration 'transmon_surface17' has no qudits/D44/ec:
  there is no 'D44' under qudits` or `... qudits/D4/ec/value is a value, not
  a group`. A path that stops above a value is reported as before.

- **Under `alap` and `alap_rcp`, a loop kept rolled takes an answer from
  before it by its first use.** A classical call made before a loop, with
  its answer used in the loop as an amplitude, a phase or a condition, had
  its answer taken after the first iterations had used it when the loop's
  lines repeat by periods of their own (no `sync` joins them): the scheduler
  places such a loop from its last iterations and did not place the first,
  whose use is the earliest. With `unroll_threshold=0`, a readout, a call
  with `max_latency_ns=80` and three rounds of a 12-cycle drive at the
  answer's amplitude next to a 24-cycle readout took the answer at cycle
  197 with the drives at 185, 197 and 209. With `submit="lazy"` the request
  itself went out 12 cycles late, at 36 where the written-out program sends
  it at 24, so its answer was due at 197, after the first drive had
  started. The same program with its loop written out, and under `asap`
  and `rcp`, took the answer at 185. The first iteration is now placed
  whenever the body reads an answer taken before the loop: one it uses
  as it is or computed with, one a branch or a loop before it yields, or
  one a loop around it carries. The rolled program then takes it when the
  written-out one does. Programs without such an answer are scheduled as
  before.
- **`pulse.load` refuses a raw IQ acquisition.** The scheduler gives
  `pulse.iq_acquire` no start or duration, and a controller program has no
  event for it. A module that held one, in the loaded function or in a
  function it calls, loaded all the same, and the exported program then
  drove and read out as written but never acquired the point: the
  operation was missing from both export formats without a word. `load`
  now raises `CompilationError` naming the function that holds it. The
  dialect still reads the operation (`cudaq-pulse-opt` parses, verifies
  and schedules around it as before), a `pulse.readout` loads as it did,
  and a kernel has no call that writes `pulse.iq_acquire`, so no compiled
  program is affected.
- **`transmon_lattice` refuses a non-integer qudit count.** A `True`, a
  `1.5`, or a `"3"` was accepted as one qudit, failed with a built-in
  `TypeError`, or failed with a comparison error naming `str` and `int`.
  These now raise `pulse.InvalidTypeError` with the value they were given;
  integers and NumPy integers build the same systems as before.
- A quantum system now refuses a qudit label that is not a string or duplicates another
  non-empty label, so looking up a qudit by label is unambiguous. Empty labels remain shared.
- **The drift models refuse a parameter that is not a finite number.**
  `OrnsteinUhlenbeck` took an infinite or bool `sigma`, and an infinite one gave
  a qudit a frequency that is not finite; a string failed with a `TypeError` from
  the comparison. A `sigma` or a `TelegraphT1` `low_fraction` that is not a real
  number, or is a bool, now raises `InvalidTypeError`, and an infinite or NaN
  `sigma` raises `InvalidValueError`.

- **A NaN or infinite anharmonicity is reported.** A `PhysicalQudit` with
  `anharmonicity_hz=float("nan")` built a quantum system and reached the
  simulation. Building a system now reports a NaN, infinite or non-numeric
  `anharmonicity_hz` at `qudits[<index>].anharmonicity_hz`; `None`, zero,
  negative and positive values are accepted as before.
- **A qudit's drive or readout of the wrong type is reported.** A
  `PhysicalQudit` given a `drive` that is not a `Drive`, or a `readout`
  that is not a `Readout`, failed when its quantum system was built with
  `AttributeError: 'int' object has no attribute '_values'`. Building a
  system now reports each at `qudits[<index>].drive` or
  `qudits[<index>].readout`, with the system's other problems in one
  `QuantumSystemDefinitionError`; `None` and every `Drive` and `Readout`
  are accepted as before.
- **Readout efficiency and assignment error checks.** Building a quantum system
  refuses a `DispersiveReadout` whose `efficiency`, `error_1to0` or `error_0to1`
  is not a finite number in `[0, 1]`.
- **`transmon_lattice` refuses a frequency that is not a number.** A string or
  `None` as `base_frequency_hz` or `frequency_range_hz` failed with a
  `TypeError` from the arithmetic, and `True` was taken as 1 Hz. Both now raise
  `InvalidTypeError`, for example
  `base_frequency_hz must be a number of Hz, got '5e9'`.

- **Readout frequency, dispersive shift and linewidth checks.** Building a
  quantum system refuses a `DispersiveReadout` whose `frequency_hz` is not a
  positive finite number of Hz, whose `dispersive_shift_hz` is not finite, or
  whose `linewidth_hz` is not a finite number of Hz, 0 or more.
- **A NaN in a controller limit is refused.**
  `Controller(max_pulses=float("nan"))` was accepted, because `nan < 1` is
  false, and so was a system file with `"max_pulses": NaN`, which Python's
  `json` reads, or a controller description with `max_pulses = nan`. No
  check of a program against the limit could fail after that, so a program
  the limit should refuse compiled and exported as if the controller had no
  such limit. The same held for `waveform_memory_samples`,
  `max_frequencies_per_line`, `instruction_cycles`, `min_idle_cycles` and
  `detector_recovery_cycles`; on a controller that lists no lines, a NaN in
  one of these five ended the compile in a `TypeError` from the native
  module instead. Each of the six must now be a whole number, as
  `feedback_latency_cycles` must: a whole value of another type (`4096.0`,
  numpy's `int64(4096)`) is still accepted and is stored as that `int`,
  while a NaN, an infinity, a fraction such as `2.5` and a bool, which were
  accepted, are refused. A string in one of them is an error that names the
  field, where it was a `TypeError` about `<`.
- The schedule passes no longer take the square of the number of drives on
  waveforms computed from one another (`w = wf_scale(w, 0.5)` before each
  drive, or sums and products of earlier waveforms): they keep the length
  each such waveform has instead of following it back to its first operand
  every time they ask. The schedules are the same. Building such a kernel
  and `pulse-verify` still follow each waveform back.
- **A static argument changed in place now compiles the kernel again.** A
  kernel was cached for a NumPy array, a dataclass or another object passed
  to a static parameter by the object itself, so after `amps[:] = new` or
  `p.amplitude = 0.5` the next call ran the program traced for the old
  contents, with no error. The cache now keeps a copy of such an argument's
  contents, or of the attributes the kernel reads off it, and compares it on
  every call, as it does for the globals a kernel reads.
- **`python -m cudaq_pulse -m` reports a package without `__main__` and a
  relative module name in one line.** Both printed a traceback after the
  quantum system line. They now stop before it, with exit status 2:
  `python -m cudaq_pulse: error: 'email' is a package and cannot be directly
  executed` and `python -m cudaq_pulse: error: relative module names are not
  supported: .tool` (#484).

- **`register_quantum_system` checks its name and its factory.** A name
  that is not a `str` failed with a built-in `TypeError` (`argument of type
  'int' is not iterable`), and a factory that is not callable was
  registered and failed only when the system was first asked for. Both now
  raise `pulse.InvalidTypeError` at registration, the second naming the
  system, and nothing is registered.
- **A NumPy array holding NaN no longer compiles its kernel on every call.**
  NaN is not equal to itself, so the cache saw a global array holding one as
  changed on every call. Arrays with NaN in the same places now count as
  unchanged.
- **`python -m cudaq_pulse` reports missing scripts and modules in one line.**
  Passing a script path that is not a file or `-m MODULE` for a module that
  cannot be found now prints `python -m cudaq_pulse: error: cannot find the
  script <path>` or `python -m cudaq_pulse: error: no module named <module>`
  with the usage and exits with status 2, instead of printing a `runpy`
  traceback. Errors raised inside a script or module that does run still show
  their own traceback.
- Scheduling a program on a control system of which several controllers
  declare `max_program_duration` walks the program once for all of them,
  where it walked it once per controller with a limit. The lengths compared
  and the errors are the same, and the first controller in the control
  system's order whose limit the program exceeds is still the one named.
- **`simulate` refuses `levels` that are not ints.** A float such as
  `2.9`, a `True`, or a string was converted with `int()`, so `2.9` ran with
  two levels and `True` failed with "qudit 0 has 1 level". A `levels` that
  is not an int or a dict of ints by qudit index, and a dict value that is
  not an int, now raise `pulse.InvalidTypeError` with the value (and, for a
  dict, its qudit); ints and NumPy integers work as before.
- **`simulate` on the CPU takes a drive that is not affine in its `float`
  arguments.** The CPU backend lowers a call with its `float` arguments
  left as parameters, and the lowering refuses a product of two of them
  (`gaussian(80, amp * scale, 20)`) or a sampled product that reads one
  (`wf_mul(square(80, 0.5), gaussian(80, amp, 20))`): `simulate` failed with
  a bare `RuntimeError: pulse-to-qop failed`, where the GPU backend
  simulated the same call. The CPU backend now binds the call's values, as
  the GPU backend does, when its lowering refuses them. The same holds for
  a phase or frequency change of a tone that is such a product, which
  failed with a `RuntimeError` saying that the change is neither a constant
  nor affine in the kernel's float arguments, and, on a system with readout
  crosstalk, for a readout whose tone or amplitude depends on an argument.
  The call is simulated once: only an interval whose lowering refuses the
  arguments is lowered with the call's values in their place, also in the
  arm of an `if` on a measurement.
- **`pulse.load` no longer takes answers, or a length that is not an
  answer's, from a module's attributes.** `load` kept two attributes the
  compiler uses for its own programs wherever a module wrote them.
  `classical.answers` on a `classical.wait` is what a simulation binds to
  a call on its own copy of a program: stated in a module, it made every
  value computed from that answer a constant, so the export played an
  amplitude the module chose where the program computes it from the answer
  as it runs. `classical.variable` marks a wait whose length is an answer,
  which the verifier therefore does not hold to the length it takes: on a
  drive it let a 16-cycle waveform state one cycle and the next drive start
  inside it. `load` now drops `classical.answers`, and keeps
  `classical.variable` only on a `pulse.wait` whose length is computed from
  an answer; anywhere else it is dropped like any attribute of another
  compiler, and a drive, a readout or a wait of constant length is then
  verified for the length it has. A wait that keeps the mark states its
  lowest length (`pulse.min_cycles`) and reserves exactly that in
  `duration_cycles`, as `compile` schedules it; another reservation raises
  `CompilationError`. A module `compile` wrote loads as before.
- **`pulse.load` refuses a function whose branches or loops switch a line.**
  A module could give the lines of two qudits as one result of an `scf.if`,
  carry one line into an `scf.for` and yield another in its place, or pick
  a line, or the qudit a line is acquired from, with `arith.select`. What
  reads a loaded program follows such a value to the line of the first arm,
  or to the one the loop starts with, so the export gave every drive after
  it to that one qudit while the function plays on the other in the other
  arm or in the later trips. `load` now compares, at every `scf.if` and
  `scf.for` that gives a line, a tone or a link, where the value starts on
  each path (a line acquired from a qudit the function takes, a
  `pulse.tone`, a `classical.get_link`), and raises `CompilationError` for
  a branch whose arms give two as one result, for a loop that yields
  another than it takes in, for a line, tone or link made by anything but
  a Pulse or classical operation, `scf.if` or `scf.for`, and for a qudit
  picked by another operation or passed through a branch or a loop. A
  branch or a loop that passes one line on through both arms and every
  trip loads as before, and so does every module `compile` writes: a
  kernel cannot leave a name on two lines after an `if` on a measurement.
- **`pulse.simulate` refuses a NaN or infinite `t_end` or `dt_ns`.** A
  NaN passed the existing checks: `t_end=float("nan")` ran and returned
  populations at time NaN, and `dt_ns=float("nan")` failed with a bare
  `ValueError` from inside the integrator. An infinite `t_end` failed with
  an `OverflowError`, and an infinite `dt_ns` warned about the step and then
  reported that the integrator diverged. Each now raises
  `InvalidValueError` that names the value.
- **`pulse.Register` checks what it holds and how it is indexed.**
  `pulse.Register([1])` was accepted and failed later, in its `repr`, with an
  `AttributeError`; it now raises `pulse.InvalidTypeError` naming the item
  that is not a qudit handle. Indexing a register or `qs.qudits` with a
  string, a float or a list holding one raises `pulse.InvalidTypeError`
  instead of a built-in `TypeError` about tuple indices. Registers made from
  a system's qudits and every index that worked before are unchanged.
- **`controller.unroll` numbers the answers a frame update computes from.**
  A `shift_phase`, `set_phase`, `shift_frequency` or `set_frequency` that
  is an event of its own and takes its value from the answer of a classical
  call kept, in the unrolled program, the place the answer has in format
  /2. After a rolled loop that place is the index of another event, so the
  `value` of the `frame_update` event named that other event where the
  format /1 export of the same program names the answer. The value is now
  numbered as the conditions, lengths, call operands and waveform
  parameters of an unrolled program already were, and as the same change
  in the event's `frame_updates`. A program without a rolled loop before
  such a frame update unrolls as before.
- **A frame update in a measured branch of a rolled loop waits for its
  readout.** A phase or frequency change in an arm of an `if` on a
  measurement is made once the measurement is in. In a rolled loop that
  carries the tone through the branch (the loop's iterations do not drive
  the tone, or drive it only after the branch), the change was placed at
  the start of the iteration instead: for
  `for _ in range(3): if readout(r, square(200, 0.05)): shift_phase(d.tone, 0.25)`
  the exported frame updates were at cycles 0, 200 and 400, each on the
  condition of a readout that completes 200 cycles later, where the same
  loop written out gives 200, 400 and 600. Such a change, one that no
  drive or readout plays with on a tone whose free time is not one pattern
  over the iterations, is now placed when the readouts its branches test
  complete, and where two of them move differently from one iteration to
  the next, once both have. Only the start of such a change moves: drives,
  readouts and waits are scheduled as before, and unrolled programs and
  programs without a frame change in a measured branch of a rolled loop
  compile to the IR, schedule and exports they had. A change in a loop
  that drives its tone before the branch, and a branch in a loop on a
  measurement from before the loop, are placed as before.
- **Compiling loops of classical calls inside loops no longer slows with
  the trips of any of them.** Of the loops around a call, the classical
  check took one from a single copy of its body and walked the others
  iteration by iteration, so rounds around repeats cost the trips of one
  of the two, and in 100 rounds around 100,000 repeats twice the repeats
  once took four times as long. Every loop of 64 or more trips is now
  taken from one copy of its body: a call is one run with a period and a
  count for each loop around it, and how many requests a link holds at
  once, and whether they go out in program order, are worked out from
  those. 800 rounds of 16,000 repeats are the work of 100 rounds of
  2,000. The check's verdicts are the same, and so are its messages for
  times within what the check counts in. Still counted
  with one loop taken from one copy and those inside it walked, as
  before: a loop whose calls do not all move by the same period, a loop
  whose iterations start closer together than the loops inside it take
  to start, and a call held for a negative time, none of which a
  schedule the compiler makes has. A loop of fewer
  than 64 trips is written out, which is less work than taking it from
  one copy. In a function with a branch, the order of calls is still
  checked at the first two iterations and the last of each loop, one
  inside the other.
- **A module given to `pulse.load` exports the frame changes that nothing
  takes.** A phase or frequency change that no later drive or readout on
  its tone takes (one after the last pulse, in a loop whose last iteration
  leaves it, before a branch that only one arm plays, on a tone nothing
  plays) is a `"frame_update"` event of the controller export. For a
  compiled kernel the compiler finds those changes; a loaded program took
  them from marks in the module's text (`pulse.unconsumed`,
  `pulse.carried` and the lists on loops and branches), which only the
  compiler's own text carries. A module of another compiler therefore
  exported no frame update at all, and its export left out the frame its
  tone ends in. `load` now finds them from the function's operations, with
  the code the compiler uses, so a loaded module exports the frame updates
  of the compiled kernel it is the text of; with `Controller(
  persistent_frames=True)` it gives `frame_state` and no frame update, as
  a compile does.
  Each change stays at the start the module gives it. The marks in a
  module's text are no longer read: one on a change that a pulse takes
  gave a frame update the program does not have.
- **`pulse.quantum_system` checks `qudits=`.** A `qudits=` that is not a
  mapping, such as a list of qudits, failed with a `TypeError` about a
  dictionary update sequence, and a value that is not a `PhysicalQudit`
  failed with an `AttributeError`. Both now raise `pulse.InvalidTypeError`:
  the first says what `qudits=` takes, the second names the key and the type
  of the value. A mapping of `PhysicalQudit` builds the same system as before.
- **`pulse.quantum_system` checks its name and attribution.** With
  `qudits=`, an empty `name=""` and an `attribution` that is not a string,
  such as `attribution=3`, built a system. The first now raises
  `pulse.InvalidValueError` and the second `pulse.InvalidTypeError` that
  names the type given.
- `divmod()` of two times now agrees with `//` and `%`: it gives the same
  quotient and remainder, with a time (not a bare float) as the remainder.
- **`pulse.load` keeps a phase folded into a drive.** The compiler folds a
  constant `shift_phase` into the drive after it, as `frame_phase_offset` on
  that drive, and the export and the simulator read it there. `load` kept
  only an operation's own attributes and those named `pulse.`, so the
  scheduled module of a compiled kernel lost every folded phase when it was
  loaded: `shift_phase(d.tone, 0.3)` before a drive played at phase 0.3
  compiled and at phase 0 loaded, in both controller formats, with no
  error. `load` now keeps `frame_phase_offset` and `phase_offset` (the
  phase of one drive alone, read the same way) on a `pulse.drive`, each as
  a finite `f64`; under those names on another operation, or with another
  type, they are dropped as before, like every other attribute of another
  compiler.
- **`pulse-verify` checks a schedule's times in loops nested to any depth.**
  The check of each drive, readout and wait (not before time zero, not
  before the measurements its branches wait for, not before the operation
  before it on its line ends) walked every loop at its first two
  iterations and its last, one inside the other: three to the power of
  the loops' depth. Twelve nested loops took half a million walks of the
  innermost body, and a module given to `pulse.load` may nest far deeper.
  It now takes the operations times the depth, and reports what it
  reported: the same operations, messages and times, each operation once
  and in the same order.

- **`viz.plot_schedule` and `viz.save_schedule` check their arguments.**
  `viz.plot_schedule(3)` and `viz.save_schedule(scheduled, 3)` failed with
  an `AttributeError`. They now raise `pulse.InvalidTypeError` that says what
  they take, before matplotlib is imported. Scheduled kernels, their events
  and a `str` or path-like path plot and save as before.
- **`controller.check` and `controller.usage` check their arguments.**
  `controller.check(3)`, `controller.usage(3)` and
  `controller.check(scheduled, 3)` failed with an `AttributeError`. They now
  raise `pulse.InvalidTypeError`: the first two say they take a scheduled
  kernel, the third that the limits are a `pulse.Controller` or `None`.
- **A `figsize` that is not two numbers greater than 0 is refused when a
  schedule is plotted.** `viz.plot_schedule`, `viz.save_schedule` and
  `timeline()` passed `figsize` to matplotlib unchecked, so
  `timeline(figsize=(0, 0))` failed with a `LinAlgError` and
  `timeline(figsize="big")` with an error about units. They now raise
  `pulse.InvalidValueError` that says what `figsize` takes, before
  matplotlib is imported. A valid `figsize` plots as before.
- **Compiling a loop with very many classical calls in its body no longer
  slows with the square of the calls.** To count the requests a link
  holds at once, the classical check compared each call of the loop with
  every other, twice: to find from which iteration the loop repeats
  itself, and to count the requests in flight at each time it looks at.
  Both are now taken from the calls in order, with the same counts, so
  the work grows in step with the calls. (A loop whose calls start, or
  end, in very many different periods of the loop is still counted call
  by call.)

- **`backends.register` and `backends.get` validate their argument types.**
  `backends.register(name, factory)` raises `InvalidTypeError` when
  `factory` is not callable or `name` is not a `str`, registering nothing
  in either case, and `backends.get(name)` raises `InvalidTypeError` when
  `name` is not a `str` instead of `BackendNotFoundError`. A string name
  that is not installed still raises `BackendNotFoundError`.
- **A quantum system checks each qudit's index against its key.**
  `pulse.quantum_system(qudits={1: PhysicalQudit(0, ...)})` was accepted, and
  so was a negative index, a bool or a float. Each is now reported at
  `qudits[<key>].index`, in the same `QuantumSystemDefinitionError` as the
  other problems of the qudits. Indices need not be consecutive, as before.
- **`simulate` finds its default end without listing a long loop's events.**
  Without `t_end`, a simulation runs to the latest end of the program's
  events, and built one `ScheduledEvent` per event of every iteration of
  every loop to find it. Past 10,000 events, a loop kept as a loop now
  gives its latest end from its last iteration, and below that no event
  object is built. The end is the same.

- **`SimulationResult.postselect` refuses a test it cannot call.**
  `result.postselect(None)` or `result.postselect(3)` failed with a built-in
  `TypeError` about an object that is not callable. It now raises
  `pulse.InvalidTypeError` that says what `postselect()` takes.
- **`ScheduledKernel.bind` refuses a mapping, a str and a bytes.**
  `generic.bind({"amp": 0.5})` and `generic.bind("5")` took the keys or the
  characters as the values and named the wrong problem, and `generic.bind(b"5")`
  bound 53.0. Each now raises `pulse.InvalidTypeError` saying that `bind()`
  takes a list or tuple of values, as a float does.
- **CPU simulation of drives apart from each other takes time in proportion
  to the drives.** The CPU integrator steps each stretch of time in which
  some drive plays, and asked every drive of the interval at every stretch
  whether it plays there: n drives with idle time between them made n
  stretches and n times n questions, so eight times the drives took well
  over eight times as long. Past three stretches, each is now stepped
  with its own drives alone, sorted into their stretches once. A drive adds
  nothing outside its stretch and the drives of a stretch add in the same
  order, so every density matrix is the same to the last bit. A program
  whose drives overlap, touch or make up to three stretches is stepped as
  before, and so is a register of detuned coupled qudits whose idle time
  is propagated in the frame of its couplings.
- **A time chosen in the arms of an if on a measurement is converted to
  cycles.** When the arms set a name to different times (`t = 50 * pulse.ns`
  in one, `150 * pulse.ns` in the other), an op after the if that read it,
  such as a wait, a waveform's duration or its sigma, took each time's
  nanoseconds as clock cycles: on a 2 GHz clock it lasted half as long as
  written, with no error. Each time is now converted on the program clock,
  as it is when the op is written in both arms.
- **Finding a program's segments no longer walks a loop that opens none.**
  `segments()` went through every iteration of every loop kept as a loop
  once the program declared a classical function, so a loop of n
  iterations followed by one call took time in proportion to n to answer,
  though it adds no segment. A loop that holds no variable wait and no
  blocking answer is now passed over, at any trip count; one that holds
  either is walked as before, each iteration opening its segments. The
  segments are unchanged, as are the segment of every event and call,
  which are found as before: an export that lists each event's segment
  still visits every iteration.

- Non-finite durations and wait bounds report that the value must be finite,
  without suggesting conversions of NaN or infinity to cycles or nanoseconds.
- **A change inside a global tuple compiles the kernel again, and a global
  list of arrays no longer compiles it on every call.** The cache compared a
  global tuple or NamedTuple by identity alone, so changing a list, dict or
  array it holds in place (`PAIR[0][0] = 0.2`) left the old program in use,
  with no error. It now compares a copy of such a tuple's contents, as it does
  for a list. A list or dict that holds NumPy arrays was compared with `==`,
  which raises for arrays, so it never compared equal and the kernel
  compiled again on every call; such containers are now compared item by
  item.

- **A changed attribute of a global object compiles the kernel again,
  however the kernel reads it.** The cache checked an attribute of a global
  or closure object only where the kernel wrote it as a chain (`cfg.amp`).
  Read through another name (`c = cfg; c.amp`), in a helper the object was
  passed to, or in a method, a change was missed, and the next call ran the
  program traced with the old value, with no error. The cache now compares
  every attribute the trace reads off such an object, and all the attributes
  of one whose method runs as plain Python.
- **A value computed through very many operations no longer ends the
  process.** Several walks over what a value is computed from, or over what
  it reaches, called themselves once per operation: a run-time selected
  value that reached a waveform through about a hundred thousand
  operations, or a call's argument computed through as many on a control
  system of several controllers, ended the compile with a segmentation
  fault. The walks of select lowering, of the schedule passes, of
  `pulse-verify` and of the calls' timing now keep what is still to follow
  on a stack of their own, in the order they visited it before.
- `pulse.simulate()` checks `seed` before lowering the program. A seed other
  than `None` or a non-negative Python or NumPy integer raises
  `InvalidTypeError`.
- **`classical.dispatch_key` and `classical.random_index` check the name.**
  `dispatch_key(3)` and `random_index(2, name=3)` failed with an
  `AttributeError`, and `dispatch_key("")` returned a key no function can
  have. A name that is not a `str` now raises `pulse.InvalidTypeError`, and
  `dispatch_key` raises `pulse.InvalidValueError` for a name that is not an
  identifier. Every valid name keeps its key.
- **The classical check reports a call whose times run past what it
  counts in, and no longer writes a long loop of calls out one entry per
  iteration in two cases.** The check counts and orders the calls of a
  function from their starts in each iteration. A start that did not fit
  64 bits was computed anyway (a signed overflow), and a call in a long
  loop whose last execution did not fit was written out per iteration,
  which ran out of memory at very many iterations. A call whose start in
  some iteration, or whose length, is past 2^61 cycles either way is now
  reported (`the call of 'f' starts, or lasts, past the cycles a schedule
  counts in`) and left out of the count and the order; a long loop of
  calls whose last execution is past it is reported with its start, period
  and count, and its link's calls are then not counted or ordered. Another
  operation the order of calls depends on (a readout or an answer a call
  sends, an operation in a branch on an answer) with such a time is
  reported as well. The bounds on when an answer is taken and on a
  reaction deadline compare such times as they are. And a call that does
  not move from one iteration to the next was
  written out per iteration to count the requests in flight; its
  executions are now counted together, with the same result.

- `pulse.Time()` refuses a string or a bool with an `InvalidTypeError`, as
  `n * pulse.ns` does: `pulse.Time("3")` and `pulse.Time(True)` made 3 ns
  and 1 ns.
- **`Calibration` says what is wrong with its data.** `Calibration(3,
  name="x")` failed with an `AttributeError`, and data with no measurement
  runs said the run `None` was missing from an empty list. Data that is not
  a mapping now raises `pulse.InvalidTypeError`, and data with no
  measurement runs `pulse.InvalidValueError` saying it has none. A run asked
  for by name that the data lacks is reported as before.
- **`pulse.load` holds a module's calls and loops to the bounds it states.**
  Several of the bounds the guide gives for a loaded module could be passed.
  Calls nest at most 256 deep, but a function already counted for an
  earlier call was not measured again, so a second call that reached it
  below 250 more functions loaded. Regions nest at most 256 deep, but only
  in the module as given: functions that each nest 200 branches around a
  call of the next loaded as one function nesting thousands. And an
  operation's own `period_cycles` was not held to 0 to 2^50 cycles, as
  its start, its duration and a call's periods are. Each is now refused,
  the first two before any call is written in place. A loop's last trip is
  held to the range as well: an operation whose start and periods are in
  it, and whose start in the last trip of its loops is past 2^50 cycles,
  is refused. So is a timed operation in a loop that gives no trip count
  to check: one whose bounds or step are not index constants of at most
  2^50, one that counts unsigned, and a region other than a branch, a
  schedule block or an `scf.for`. Before, a loop without constant bounds
  was refused only when a drive, a readout or a wait was directly in it.

- **The classical check no longer visits every corner of the loops around
  a call.** For a call inside D loops, the check that an answer is taken no
  earlier than it is due, and the check of a `reaction_deadline_ns`,
  visited 2^D corners of the loops' iterations, also when every loop ran
  once: each loop more doubled the work. And from 64 loops on the count
  of corners no longer fit the number that held it, and only the first
  corner or the first few were visited: an answer taken too early, or a
  reaction deadline missed, in an iteration other than the first of such
  loops was not always reported. Both times change by a fixed amount
  per iteration of each loop, so the check now takes their extreme from
  one amount per loop. The iteration and the times an error names are the
  ones it named before.

- **Compiling many classical calls on several controllers takes time in
  proportion to the program.** On a control system of several controllers,
  a call's budget takes the controllers that play what uses its answer: the
  line a branch on the answer drives, followed through every branch after
  it. That was followed again for every call, so a program of n calls, each
  with a branch on its answer, did n times n steps: eight times the calls
  took 64 times the work. What each value reaches is now followed once for
  all the calls of a function. No budget, instance or message changes.

- **A classical function of the user's cannot take the name of a decoder
  message version.** cudaq-pulse names the versions of the CUDA-Q QEC
  decoder messages by decoder and length (`enqueue_syndromes__0_1`,
  `get_corrections__3_1`, `reset_decoder__7`), and a program's functions,
  and the simulation's replay of a decoder's calls, are found by name. A
  `@pulse.classical` function declared under such a name compiled; after
  a kernel that used the real message, simulating a kernel that called it
  failed with a bare `IndexError`, and with arguments of fitting kinds its
  bits were enqueued into the decoder. Declaring such a function is now
  an `InvalidValueError` that names the message, and a function whose
  version for some list lengths would get such a name (a `reset_decoder`
  of the user's that takes a list) is a `CompilationError` at the call,
  and an `InvalidValueError` from `specialize()`.
- **A long loop with a run-time wait each trip is checked against the
  limits on what plays at once, whatever its trips.** The check counted
  such a loop trip by trip when its pulses could slide onto another
  line's, and stopped with an `UnsupportedError` past 1,048,576 copies. It
  now counts the trips it walks and the rest of the loop's trips together,
  as one block that slides as far as the last trip can, so a loop of three
  million rounds with a drive on another line is refused, or passed, in
  the time of a loop of three. Where a loop cannot be counted so (a pulse
  on a line its waits do not hold back, a loop inside a loop, and a few
  other shapes the guide lists) the program is counted trip by trip as
  before.

- **The limits on what plays at once hold for pulses after a wait of a
  run-time length or a blocking wait for an answer.** `wait(line, answer,
  bounds=(16, 4000))` is scheduled at 16 cycles, and what follows it on its
  lines starts up to 3,984 cycles later in a run, while lines the wait does
  not hold back keep their times. `max_concurrent_drives`,
  `max_concurrent_readouts` and a shared line's `max_concurrent_tones`
  compared the scheduled times only, so a drive after such a wait and a
  drive on another line passed a limit of one though a run could play them
  together. They now count pulses as they can slide, at compile and in
  `controller.check()`: such a program is a `ControllerLimitError` that
  names the first cycle the pulses can meet and the wait (`2 drives can
  play at once from cycle 600: what follows the wait on d0 that ends at
  cycle 117 (up to 3984 cycles later) ...`). Sync the lines after the wait,
  or give it bounds that keep the pulses apart. A blocking wait counts as
  such a wait without an upper end. A program without such a wait, and one
  whose lines all wait together, is checked as before.
- **A value computed from a term it uses several times, or through
  thousands of operations, compiles.** `tau = tau + tau` written a few dozen
  times did not finish tracing: forty such lines are forty operations, but
  written out they are 2^40 terms, and the tracer walked the value as
  written out. A wait length or an amplitude summed in a loop of 200 rounds
  failed with a `SyntaxError` from inside the compiler, one of 1,100 rounds
  with a `RecursionError`. Every walk of a value now visits an operation
  once and without recursion, and an error names a shared term once:
  `the wait length t2 + t2 with t1 = tau * 2.0, t2 = t1 + t1`. The same
  holds for conditions built with `&` and `|` from answers of classical
  calls, however long the chain; and a condition that several parts of
  another use, also through `^`, `==` and `!=`, is computed once in the
  program, where it was computed once per use. A value that shares nothing
  compiles to the same program and reads the same in errors. The
  controller export and the check write such a value with each term once
  too (see Changed).
- **A time in a runtime `list[float]` argument is refused, as for a `float`
  parameter.** `[100 * pulse.ns]` was taken as its nanoseconds and used as
  that many clock cycles, so a scan of waits written with units played half
  of each wait on a 2 GHz clock, with no error. It is now an
  `InvalidTypeError` that names the element, and so is an element that is
  not a number, which said only that the argument was a list.
- **A loop that hands each classical call's answer to the next call now
  compiles.** With a wait whose length is an answer in it
  (`tau = f.submit(tau).result()` then `wait(line, tau, bounds=...)`), the
  time to schedule doubled with every round, so a loop of some thirty rounds
  did not finish. To find a wait's length the scheduler went back from the
  answer through the call to every call before it, by two ways each. It now
  follows arithmetic only, and computes a term that others share once. The
  schedules are the same.
- **A kernel with many measurement-conditioned `if`s no longer takes memory
  and time that grow with the square of their number to trace.** Each `if`
  kept its own copy of the whole kernel's instructions, so a kernel of n
  `if`s held n copies of itself: about 300 KB for each `if` of a kernel with
  2,400 of them, and garbage collection walked the copies again and again.
  A trace now keeps one copy per function and marks where each `if`'s
  branches end in it while they are traced. An `if` costs about 12 KB,
  whatever the length of the kernel, and the program compiled is the same.
- **After a loop kept as a loop, the compact controller export
  (`export_to_controller(version=2)`) now carries the right phase on a tone
  that is retuned later.** At the end of a rolled loop, the export moved
  each tone's frame on from its state before the loop, not from its last
  two iterations. When the frame had last changed before the loop at some
  other time than one period earlier, its time ended away from the loop's
  last change, later or earlier, and a `shift_frequency` or `set_frequency`
  after the loop took the phase across that gap at the new frequency. In one
  program with a loop of `shift_phase` and the tone retuned by 3 MHz after
  it, the frame ended 20 ns late, and every later pulse on the tone was off
  by 2π × 3 MHz × 20 ns = 0.377 rad against `export_to_controller()`. The frame is now moved on from the loop's last
  two iterations. The flat export (`version=1`) and `export_to_emulator()`
  are unchanged.
- **A function declaration no longer crashes the schedule passes.** A module
  with a function that has no body, `func.func private @f(i64) -> i64`,
  crashed `pulse-schedule-asap`, `-alap` and `-rcp`. A declaration is now
  left as it is. Seen with hand-written IR.
- **A call the schedule passes cannot time is refused.** Hand-written IR
  with a `func.call` (or an op of another dialect) that takes or gives a
  qudit, a line, a tone, a measurement or a classical handle was scheduled
  as if the call took no time: the pulse after it started while the called
  function's pulses still played, and `pulse-verify` accepted it. The
  schedule passes and `pulse-verify` now stop with an error that names the
  op and says to write the ops it stands for in its place. The schedule
  passes also stop at an op that holds a region they do not go into
  (they go into `scf.for`, `scf.if` and schedule blocks) and at a function
  of several blocks, whose ops they left untimed. No kernel written in Python makes any of these, so no
  kernel is affected.
- **A controller check no longer walks every round of a long loop.**
  `controller.check(program, controller)` for a controller with a shared
  line walked every iteration of a loop kept as a loop, so its time and
  memory grew with the iterations. It now counts such a loop from one
  round, as compiling for the controller does: a loop of 2.7e9 rounds is
  checked with the work of one of a thousand. Where the rounds cannot be
  counted so (see the entry on loops that share a line, below), `check`
  and `compile` play them round by round, as before.
- **A check that sees it would play more than 1,048,576 rounds of loops
  one by one stops before it starts.** `compile` and `controller.check`
  went on to walk every round of such loops, until memory ran out for long
  ones. Where the check's summary of the loops shows how many rounds the
  walk would play, they now raise an `UnsupportedError` that says so. A
  program that walked more rounds than that and was checked, given the
  memory, is refused: give the loops fewer iterations, or a `sync` of
  their lines in each round so that the rounds can be counted from one. A
  check that takes no summary of the loops (for example for a controller
  that blocks on calls, lists the updates on its buses, or counts cycles
  of its own) walks every round as before.
- **A loop kept as a loop, with measurement-conditioned branches in its
  body, no longer takes time that grows with the cube of its lines to
  schedule.** For such a loop on several controllers the scheduler paired
  every line a branch's condition reads with every line the branch
  decides, to find which groups of lines hold each other back. Where a
  `sync` in the body joins all the lines, as a round of an error-correcting
  code does, each of those is most of the lines: a round of 1,088 qudits
  took about 60 times as long to schedule as one of 272. The groups are
  paired, not the lines, which gives the same schedule; the round of
  1,088 qudits now takes about 18 times as long as the one of 272, and is
  scheduled over 30 times faster than it was.
- **Checking `max_concurrent_drives` and `max_concurrent_readouts` no
  longer takes time that grows with the square of the pulses at once.** The
  count of a control system's drives and readouts at once went through
  every pulse in flight at each pulse, so a program in which all qudits
  play together (a round of an error-correcting code) paid for each pulse
  against every other, in `compile` and again in `check`. Eight times the
  drives at once took about 60 times as long to count; they now take about
  11 times. What is counted, and each message, is the same.
- **`IdleReplacement` checks `leading` and `trailing`.** Both were converted
  with `bool()`, so `leading="no"` turned leading windows on. A value other
  than `True` or `False` now raises `pulse.InvalidTypeError`.
- **A controller description written again is the one loaded.**
  `pulse.controller(path)` kept a file's parsed description by the file's
  modification time alone, so a file written twice within one tick of the
  file system's clock, or copied with its time kept, loaded as its earlier
  content, without an error. The file is now read at each call and parsed
  once for each content it has had. An installed description, loaded by
  its name, is still kept by its file's modification time: nothing writes
  those while a program runs.
- **Bounding what a round plays at once no longer takes time that grows
  with the square of its pulses, where none of them is in a branch.** For
  a loop kept as a loop, the check of `max_concurrent_drives` and
  `max_concurrent_readouts` first bounds what one round plays at once. The
  bound went through every pulse in flight at each pulse, as the count
  after it did before it was changed. It now keeps them by their ends and
  the sum of what they stand for as they come and go, and where none in
  flight is in a branch that sum is the bound. Where one is, those in
  flight are gone through as before. What it finds is the same.
- **Checking a program against a control system of many controllers no
  longer takes time that grows with their number times the program.**
  Compiling for several controllers checked each one on a copy of every
  event of the program, with the other controllers' pulses hidden, and
  built the program's loops again for each. The loops are now built once
  and each controller is checked on the pulses it plays. The limits found,
  their wording and their order are the same.
- **Loops that share a line with something else are counted from their
  periods.** On a line several qudits share, a loop kept as a loop was
  counted from one round only when nothing else played on the line
  meanwhile and its lines moved together. A loop beside another readout,
  or one whose lines repeat by different periods (no `sync` of them in a
  round), was played round by round, so the check took time and memory in
  proportion to the rounds and refused past 1,048,576 of them. Such loops
  are now counted from what repeats between the cycles where something on
  the line starts or ends, in `check()` and when compiling: the count, its
  first cycle and the message are those a walk of every round gives, for
  any number of rounds. Still played round by round, up to the same
  number: a loop that holds a loop and shares time with something, a
  loop with a branch whose lines repeat by different periods, and a loop
  in one arm of a branch whose other arm plays on the line too.
- **A loop in one arm of a branch is not counted against the other arm.**
  Compiling for a shared line counted the rounds of a loop kept as a loop
  as playing together with a pulse in the other arm of the branch the loop
  is in, and refused a program whose arms never play together ("plays 2
  tones at once ... and does so 39 more times"). Such a loop is now
  counted by walking its rounds, which tells the arms apart.
- **A long line after a branch on a classical answer no longer ends the
  process.** On several controllers the scheduler finds which controllers
  take a call's answer by following what the answer reaches: a branch on
  it gives the lines its arms touch, and each line was followed through
  every later sync and branch on it by a call per operation. About 34,000
  operations on such a line (loops written out with a large
  `unroll_threshold`, or a kernel that long) overflowed the stack: a
  segmentation fault, no Python error. The lines are followed without
  recursion, to the same controllers.
- **A value that is not a real number fails at `bind()`, on every bind.**
  `module.bind([True, 1e6])`, or a str, a complex number or `None` for a
  value, was an `InvalidTypeError` at `bind()` only on the first bind of a
  module; on every later bind of the same module the call was made and the
  error came where it was used (printed, simulated, exported). It is now
  raised by `bind()` each time, naming the parameter. A call's `arguments`
  are floats on every bind as well: `bind([1, 2])` kept `(1, 2)` on a later
  bind and `(1.0, 2.0)` on the first. An iterator of values, which the
  first bind of a module refused and later binds took, is taken by both.
  An infinity is still reported where the module is used. Binding floats
  does the work it did; a number of another type (an int, a numpy scalar)
  is made a plain float where it is bound. `bind()` refuses a numpy bool
  (`np.True_`) as it refuses a `bool`; it was taken as `1.0`.
- `pulse.simulate` now names the value it rejected in its `dt_ns` error and
  the qudit and its level count in the error for fewer than two levels, also
  when a per-qudit `levels` mapping is used.

- Binding the values of a call with a long `list[float]` parameter crashed
  the process (a segmentation fault) from about 65,500 values on, when the
  kernel was compiled with `fold_phases` or `fuse_pulses` (both are default
  passes), and below that took time that grew with the square of the number
  of values: 16,000 values took four times as long as 8,000. The values are
  now bound in time proportional to their number, at any number; a call
  with 70,000 values binds, and 16,000 take twice as long as 8,000.
- `rcp` and `alap_rcp` scheduled some rolled loops one iteration at a time,
  in time and memory that grew with the trip count (a loop of 10**15
  iterations did not finish): a loop beside a longer pulse on another line,
  which its pulses reach only after many iterations; a loop whose
  iterations take the lanes in turn, such as a loop in one arm of a
  measured `if` whose other arm plays a pulse, or a loop that branches on a
  readout in its body, also with many lanes; such loops in another loop or
  holding one; and a loop whose lines move by periods of their own beside a
  longer pulse. Such a loop is now scheduled in the time and memory of a
  few iterations, with the same schedule as before. Under a control system
  with controllers, a loop whose lines move by periods of their own still
  takes time that grows with the trips in the controller check, as under
  `asap`; that is a separate issue.
- `sync()` with one line passed twice, as `sync(a, b, a)` or
  `sync(*controls, *targets)` with a line in both lists, is a
  `CompilationError` at the call that names the two places (`sync(): lines
  1 and 3 are the same line; a line is in step with itself, so pass it
  once`). It failed in the pass pipeline with `linear pulse value is
  consumed more than once` and no kernel line, or at a later `drive()` with
  `argument 3 must be a tone, got NoneType None`, and without the verify
  pass it compiled with the sync left out. A list that repeats a line,
  `sync([a, b, a])`, was already refused, and now names the places too.
- A name, or a place of a list, that the two arms of an `if` on a
  measurement bind to different lines or tones (as `a, b = b, a` in one arm
  does) is not one line after the `if`. An operation on it could compile
  into a program that used one path's line or tone on both paths
  (`drive(a, waveform, tone=t)`; `wait(a, n)` without the verify pass; two
  names of `line.tones[(1, 2)]` tones swapped), or fail with
  `drive(): argument 3 must be a tone, got NoneType None`. It is now a
  `CompilationError` at the `if`, which names the name or list place and
  says what to write instead. A loop compiled as one loop that would carry
  such a name to its next iteration is the same error, and names
  `unroll_threshold=` as the way to compile it when no iteration reads the
  name. A kernel that binds such a name in each
  arm and does not use it after the `if`, which the verify pass refused
  with `linear pulse value is consumed more than once`, compiles.
- `export_to_controller` no longer stops on an assertion for a program
  the check accepted whose tones on a shared readout line, in different
  arms of one branch, play at once: the three arms of `if m: ... elif n:
  ... else: ...` each reading out at the same cycle on a line of two tones
  (`AssertionError`; under `python -O`, format 1 dropped a readout's
  `tone_slot` and format 2 wrote `"tone_slot": null`). Tones in different
  arms of one branch execution now share a slot where the line's slots
  would not serve them otherwise.
- A shared readout line counts at once only the tones that can play
  together. A tone that starts while readouts in the then and else arms of
  one branch play counted both, so a line that plays two tones refused `if
  m: readout(r0, ...) else: readout(r1, ...)` beside one more readout
  ("plays 3 tones at once"), though only one arm plays. It now counts the
  most tones that lie in no two different arms of one branch execution:
  through nested branches, `elif` chains and branches in a rolled loop, in
  time polynomial in the tones playing. A line is still refused when more
  tones than it holds play at once, no two in different arms of one branch
  execution; its message names those tones. Two branches that test one
  measurement (`if m: ...` then `if not m: ...`) are two branch
  executions, so their arms still count together. A program can now
  compile and simulate and still not export: when its tones fit the line
  on every path but no one tone slot per tone serves every path,
  `export_to_controller` raises `UnsupportedError`
  (`slots_apart_and_together` in `tests/test_shared_lines.py`).
- A list place or name bound in an arm of a measured `if` to an older name of
  its line (`t = a; drive(a, w); if m: lines[0] = t`) holds the line, as
  outside an `if`, instead of failing to compile; and a helper that binds a
  parameter to another value (`x = y`) no longer rebinds the caller's name.
- On a control system of several controllers, an operation after a branch on
  a readout no longer waits for the outcome to reach every controller, under
  every schedule. A line the branch played on is there once the outcome
  reaches the line's own controller (after the feedback latency alone when
  that is the reader), a tone once it reaches every controller that plays a
  pulse on it, and any other value once it reaches the controllers of the
  pulses that use it (every controller, as before, where a call, a branch, a
  loop bound or a block takes it). A measurement that a loop carries or an
  `if` yields counts as read on the controller of the readouts it may be,
  not on any controller, so a branch on it waits for the outcome to reach
  only the controllers its arms play on. With 200 ns of feedback and 200 ns
  of peer latency, the round after an active reset started at 1424 ns
  instead of 1248 ns, as on one controller. The schedules and exported
  timing of such programs move earlier by up to the peer latency and start
  uncertainty after each such branch. A program that calls a kernel with its
  own `schedule=` still waits for every controller, as before. Under `alap`
  and `alap_rcp`, operations that no longer have to precede such a branch
  may move later, as those schedules place them as late as the program
  allows. Programs on one controller, or on controllers with no latency
  between them, schedule as before.
- The schedule passes and `Pass.SIMPLIFY_CONTROL_FLOW` no longer crash on
  two inputs. A schedule block that yields one of its own arguments, passing
  an input through, is inlined with that input as its result; the passes
  used the argument after it was destroyed. And a module with no pulse
  operation or type, such as one with only classical calls, is scheduled
  like any other; the schedule passes wrote the pulse dialect's schedule
  state without loading the dialect.
- `python -m cudaq_pulse --quantum-system NAME -m MODULE args` passes the
  arguments after the module name to the module, dashes included, as
  `python -m` does. The launcher used to reject them (`give either a script
  path or -m MODULE`) or take them as its own options (`--quiet`,
  `unrecognized arguments: --sort-keys`), so only a module without arguments
  could run. The launcher's own options (`--quantum-system`, `--quiet`) now
  come before `-m`; after the module name they go to the module.
- On one controller whose clock is not the program's, `rcp` and `alap_rcp`
  waited the feedback latency in the controller's cycles as if they were the
  program's: they failed their own check (100 cycles at 0.5 GHz are 400 of
  a 2 GHz program, not 100), and a request sending a readout's outcome could
  leave before it was there. Simulation and classical emulation schedule
  again with the same latency as `compile()`.
- A schedule longer than `Controller.max_program_duration` compiled when
  waiting for feedback, a line or a link made it longer than its operations
  played one after another (on several controllers nothing was checked at
  all); it is now an error that names the controller, and the feedback
  latency when the program waits one.
- A kernel called with its own `schedule=` could hand out a tone whose phase
  a measured `if` changed (on a bit it read, was passed, or carried from an
  earlier trip of a loop) as if unchanged, so the caller's drive started
  before the readout ended; and a loop in such a kernel that passes tones
  from one iteration argument to another could hand out a tone it was still
  playing on. `alap` and `alap_rcp` could move the readout before a loop past
  the first branch on the measurement the loop carries.
- A program's constants are created in the same order on every platform.
  The Linux x86_64 build created the constants of a waveform's literal
  arguments, and of a loop's bounds, in the reverse order of the Linux
  aarch64 and macOS builds, so `print(scheduled.mlir())` listed them in
  another order under other `%cst` names; and of two rejected values in one
  waveform (`gaussian(40, math.inf, 0.0)`) it named the last where the
  others name the first. The programs were the same. Output on Linux aarch64
  and macOS does not change.
- A quantum system's qudits are checked when it is built, as its couplings
  are: a 0-1 frequency that is not positive, a negative T1, T2* or Hahn-echo
  T2, a thermal population outside [0, 1), or a value that is not a finite
  number raises `QuantumSystemDefinitionError`, which lists every problem
  at its path (`qudits[0].t1_us`) with the value. Such values used to build
  without an error, and a negative T1 or T2 was taken as 0 (no decay) when
  simulating.
- A parameter drift model's values are checked where the model returns
  them: a `start()` or `advance()` that returns a qudit with a value a
  quantum system cannot have raises `InvalidValueError`, which names the
  method and lists each problem (`advance().t1_us`) with the value. It
  used to surface at the next `simulate` as a problem in the system's
  definition. A failed `advance()` moves no qudit and not the drift clock.
  When a model goes bad as `simulate` advances the clock after its shots,
  `simulate` raises the error after the shots have run and returns no result.
- A frame change made after a wait on its tone's line acted where the
  tone's previous drive or readout ended, before the wait:
  `shift_frequency(tone, +d)`, a wait of `T` and `shift_frequency(tone, -d)`
  exported (formats /1 and /2) and simulated with no phase gained, where
  the frame runs `2 pi d T` further on, as it did with a pulse in place of
  the wait; and a frequency set after a wait gained phase during it. The
  change was placed there, and the export and the simulator ran a tone at
  its latest frequency from its latest drive, wherever the change was. A
  change is now made where the program reaches it on the tone's line, after
  the waits, pulses and syncs before it there, and after a readout it
  depends on (in an arm of a branch on the measurement, or with a value
  computed from it), as with a sync after the readout; never after the
  pulse that plays with it. The frame runs at its old frequency until then.
  Phase changes play as before; their frame updates' `start_cycles` move to
  the end of such a wait or readout.
- The errors for a `ControlSystem`'s `max_concurrent_drives`,
  `max_concurrent_readouts`, readout latency and
  `line_switch_penalty_cycles`, and for a drive's
  `amplitude_scale_rad_per_ns`, end with the value that was checked
  (`ControlSystem.max_concurrent_drives must be positive, got 0`).
- After a wait whose length a `float` argument sets, `classical_report()`
  and the `"calls"` of `export_to_controller()` (formats /1 and /2, and
  `unroll`) and of `export_to_emulator()` gave each call's times with the
  wait at the lowest length its `bounds` allow, not at the length the
  argument gives: a call the schedule and the export's `"events"` submit at
  cycle 100340 was listed at 540. They now give the times of the program as
  the call's arguments schedule it, the same as its events and `emulate`.
  Waits set by an `int` argument or a literal were not affected.
- `pulse.controller.sample_waveform` is annotated as returning
  `npt.NDArray[np.complex128]`, not a bare `np.ndarray`, so editors and
  type checkers accept `.real` and `.imag` of its samples with NumPy 2.5,
  whose annotations allow them only on arrays of a known dtype.
- `backends.validate` checks the order of a backend's classical calls and
  answers on their link, apart from the pulses of the line with the same
  number. A backend that gives its events back in time order, as a
  sequencer plays them, no longer fails the `call` program because a drive
  on line 0 starts before a call over link 0 that the program makes first.
- `python -m cudaq_pulse.doctor` passes on a machine without GPU support:
  it now simulates a short pulse with the NumPy reference, reports
  `CPU simulation (NumPy reference): ok`, and says how to enable GPU
  simulation (`[cu12]` or `[cu13]` and the NVIDIA driver each needs). It
  still exits non-zero when the compiler, CPU simulation or
  `cudaq-pulse-opt` fails, and when GPU simulation is set up (a CUDA extra
  is installed, or `CUDAQ_PULSE_CUDA` or `CUDM_RUNTIME_LIB` is set) but does
  not work: a driver too old for the extra, both extras installed, a
  library that does not load. `GpuSupportNotBuiltError` no longer says the
  build cannot execute pulse programs: only GPU simulation needs GPU support.
- Under `rcp` and `alap_rcp`, a pulse that branches on, or computes with, a
  readout on a line with a calibrated delay (`ReadoutLine(q, delay_ns=)`)
  waited its feedback latency from where the readout was scheduled to end,
  not from where the delayed line ends it, so the program failed its own
  check (on the reading controller or, across controllers, on the one that
  plays the pulse). The wait now starts where the readout ends on its line,
  under every schedule, the controller's fine delay rounded up to a cycle.
  Programs without a readout delay schedule as before.
- A call over a per-controller link (`Link(per_controller=True)`) whose
  measurements and answer are on two controllers failed with a bare
  `RuntimeError` holding the compiler's IR and the module's name for the
  function (`decode__1`). It is now a `CompilationError` naming the kernel,
  the function as written, the link and both controllers, and saying how to
  fix it, whether or not the kernel has arguments bound at the call.
- `QuantumSystemMismatchError` for qudits of two quantum systems that
  differ only in their control system read "one with layout 0..16, the
  other with layout 0..16". It now names what differs: the control
  systems (one has none, or the first setting that differs, such as
  `control_system.controllers[1].peer_latency_cycles is 30 in one and 20
  in the other`), the layouts, or, with the same layout, the qudits,
  couplings or calibration.
- A program that plays a shared line (a multiplexed readout feedline,
  `ReadoutLine([9, 10, 11, 12], max_concurrent_tones=4)`) exports in format
  `/1`, so it exports on a control system of several controllers, on a
  controller with its own clock, and with line delays, where 0.1.0 refused it
  in both formats. Format `/1` keeps a line for each qudit; a line on a shared
  line also has the line's `qudits` and `max_concurrent_tones`, and each
  event on it a `tone_slot`, the slot format `/2` gives it. Programs on
  dedicated lines export as before. `backends.validate` runs two more
  programs: `shared_line`, and `several_controllers`, each controller's part
  in `/1`.
- `controller.unroll()` of a format `/2` program on a shared line gives each
  event its own qudit, on a line of its own, where it gave the line's first
  qudit.
- `transmon_surface17` played its `X` pulses with a DRAG coefficient of 0,
  had no pulse for the 1-2 transition, and read out without assignment
  errors, so `readout="model"` erred only by relaxing during the readout
  pulse. Its shipped calibration now gives
  each qubit a fitted DRAG `beta_ns` (0.51-0.58 ns; `X` errs by 9.6e-4 in
  simulation, against the published 9e-4, where it erred by 2.7e-3), an `X`
  of its 1-2 transition (`get_calibration(pulse.gates.X, transition=(1, 2))`,
  20 ns, returning `|2>` to `|1>` with probability 0.997-0.999), and readout
  assignment errors with which `readout="model"` reproduces the published
  two-state readout errors (mean assignment fidelity 99.1%, was 99.4%). Each
  value records its kind, source, uncertainty, measurement run and method:
  the file holds 599 values (89 published, 89 digitized, 421 fitted), where
  it held 495. Simulated populations on `transmon_surface17` change in the
  third decimal; `transmon_surface17(calibration=None)` keeps the published
  values alone.
- In the controller export, a branch on an answer (`test` `"answer"`) did
  not say which result of the answer it reads, so for a call taken with
  `result(timeout=...)`, `if ok:` and `if fix[0]:` exported the same
  condition, as did `if fix[0]:` and `if fix[1]:` on any call. Such a
  condition now also has `result`, numbered as in the expression
  `{"answer": i, "result": k}`: for a call with a timeout
  (`result(timeout=...)` or `latency_mode="timeout"`), result 0 is the
  in-time flag and result `k + 1` the function's value `k`. This holds in
  formats `/1` and `/2`, and `controller.unroll()` keeps it. Other
  conditions export as before. `backends.validate` runs one more program,
  `answer_timeout`, which branches on both.
- In the controller export, the answer of a function declared with
  `latency_mode="timeout"` and taken with `result()` had `wait`
  `"bounded"` and a `timeout_ns` of `null`, though its result 0 is the
  in-time flag. It now has `wait` `"timeout"` and the function's
  `timeout_ns`, as a call taken with `result(timeout=...)` does, whose own
  timeout still wins. This holds in formats `/1` and `/2`, and
  `controller.unroll()` keeps it. Other answers export as before.
  `backends.validate` runs one more program, `timeout_function`, which
  branches on such an answer.
- A kernel with more than about 10,000 waits whose length a `float`
  argument sets failed to compile with `RecursionError: maximum recursion
  depth exceeded during compilation` (about 25,000 on Python 3.14 and
  3.15): the check that a call's wait lengths keep the program within the
  most it may last added one term per wait to a single Python expression.
  A rotated surface-code round with a `float` CZ length has about 13,000
  such waits at distance 41. The check now compiles for any number of
  waits and accepts and refuses the same calls as before; waits of one
  length and bounds share one test.
- `TransmonModel(levels={0: 4, "1": 2})`, levels keyed by an int and a key
  of another type, failed with `TypeError: '<' not supported between
  instances of 'str' and 'int'`. It now raises `InvalidValueError` naming
  the bad key (`levels keys are qudit indices (ints from 0), got '1'`), as
  a bad key on its own did.
- Binding no values to the module of one call
  (`kernel.lower(q, 0.3).bind([])`) returned the module without the call's
  values, and without its qudits for a kernel with `Qudit` or `Register`
  parameters: its export had `null` where the values go
  (`"amplitude": null`), a call whose value sets a wait's length raised
  `IndexError`, and a call with runtime qudits or `list[float]` parameters
  could not be exported. It now returns the call itself, with its values
  and qudits. Binding values to a call with runtime qudits or
  `list[float]` parameters raises the `InvalidTypeError` other calls
  raise, where it returned a program without its qudits or with the wrong
  values. One such bind worked before and is now that error: a call with
  `list[float]` parameters bound with as many values as it has
  (`kernel.lower(q, [0.1, 0.2]).bind([0.4, 0.5])`). For other values, lower
  the kernel again with them (`kernel.lower(q, [0.4, 0.5])`).
- Compiling for a `ControlSystem` checked a rolled loop whose lines move by
  periods of their own (lines that do not sync, a measured `if` whose arms
  take different times) iteration by iteration, in time and memory that grew
  with its trip count without bound. It is now checked from one copy
  of its body and each line's period, as a bare `Controller` checks it, in
  the time of a few iterations whatever its trip count. So is a pulse that
  depends on a readout whose line has another period, which drifts towards
  or away from it each iteration: the copies too early for the feedback
  latency are each reported, as before. The checks report the same
  violations as before.
- A controller check paired a pulse in one arm of a measured `if` with the
  pulses of a rolled loop in the other arm, though only one arm plays:
  `if m: drive(d, w)` with `else: for _ in range(10): drive(d, w)` was
  refused under every schedule ("drive at 2400 starts 0 cycles after the
  drive at 2400"), as were loops in both arms or in nested arms, for
  spacing, detectors and calls that hold the lines. The pulses of an arm
  are paired only with those that can play with them, as when the loop is
  unrolled.
- **A function with many augmented assignments (`x += 1`) no longer takes
  time that grows with the square of their number to decode.** For each one
  the decoder looked for the instruction after it from the function's first
  instruction. It now reads that instruction directly. What is decoded is
  the same.
- **A rolled `range()` loop no longer plays its first iteration's value on
  every iteration when its body changes Python state through a call.** A
  loop kept as an `scf.for` is traced once, and only the names, lists and
  dicts it reaches were checked for changes. A body that advanced an
  iterator made before the loop (`next(it)`), called a method that changes
  its object, drew from `random` or changed a NumPy array in place played
  its first value every time, with no error, and one that then failed to
  roll for another reason was unrolled from the second value on. Such a
  body is now unrolled from the state before the loop. A call in the body
  to anything but a builtin, `math`, `cmath`, NumPy outside `numpy.random`
  or cudaq-pulse itself now unrolls the loop too, since it may change state
  the next iteration reads. A helper that runs as plain Python keeps the
  loop rolled when its code, which is read and not run, is known to change
  nothing and to give the same value at each call. Such a helper holds,
  through its arguments, defaults, closure and global names, only numbers,
  strings, bytes, `None`, ranges, and tuples, frozensets, lists, dicts and
  sets of them; calls only a fixed list of builtins (`len`, `range`, `sum`,
  `sorted`, `max`, `int` and the like, not `str` or `bytes`), the functions
  of `math` and `cmath` and other such helpers; and either holds no list,
  dict or set that existed before the call, or has no item assignment, no
  `del` of an item, no augmented assignment and reads no attribute (so
  calls no method) other than a function or constant of `math` or `cmath`.
  Every other helper unrolls the loop, as before: one that touches NumPy
  in any way (calls a NumPy function, or holds, is given or makes a NumPy
  scalar or array), one that reads an object of any other class or calls
  its methods, and one with an assignment to a global or a closure name,
  an import, a `while` loop, a `try` that guards a statement (one whose
  body is only `pass` guards nothing), `with`, a `match` with a sequence,
  mapping or class pattern, a nested function, a lambda or a generator
  expression. A helper that reads a global list or dict and also uses
  `+=` or reads an attribute, as in `"-".join(names)`, is among them,
  though it changes nothing.
- **A call of a method whose object reaches many others no longer takes
  time that grows with the square of their number to trace.** To tell
  whether a method is a pulse helper, the tracer goes through the objects
  its object holds, and it compared each one it found with all it had
  found. It now keeps their identities in a set. The objects are gone
  through in the same order, and the program traced is the same.
- **A NumPy number times a unit is a time.** `np.float64(4) * pulse.ns`,
  which every value of an `np.linspace` sweep gives, was a bare
  `np.float64(4.0)`: NumPy took the time as the float it subclasses, so a
  swept `sigma` or DRAG `beta` was read as that many clock cycles, half the
  width meant on a 2 GHz clock, with no error. NumPy numbers now follow the
  same rules as Python's on either side of a time, and a NumPy array times
  a unit is a `TypeError` that says to multiply its elements, rather than
  an array that lost its unit.
- **`QuantumSystem.as_dict()` writes a calibration that is not shipped.**
  It told a shipped calibration by loading one of the same name, and that
  load raised `NotFoundError` ("no calibration 'lab'") for a calibration
  read from a file, held inline in a system file or made with
  `Calibration(data, name=...)`, so no such system could be saved, and a
  system file with its calibration inline could not be loaded and saved
  again. A shipped calibration is now written by its name and any other by
  its data, with no file read.
- **`calibration.sparse_phase` no longer fails on counts whose phase error
  is zero.** It raised `ValueError: math domain error` for counts such as
  20, 50 and 50 ones of 50 shots (7 of the 132,651 count triples of 50
  shots): the variance of its phase was written as a difference that
  rounded below zero. It is now a sum of squares, and other counts give the
  same error to within rounding.
- **Three more calibration estimators at the edges of their domains.**
  `calibration.decay_time` formed an estimate of some 10^15 spacings from
  counts on the edge of no decay, such as 0, 1 and 3 ones of 5 shots, where
  the ratio it tests rounded to just below 3; it now reports that no
  estimate was formed. `calibration.binary_search_wait` divided by zero for
  a posterior width whose square rounds to zero, and lost digits to a
  difference of nearly equal numbers before that; it now computes the wait
  without the difference, and a narrow posterior's wait tends to the
  coherence time. Its values for wide posteriors are the same to within
  rounding; for narrow ones they are the digits the old ones had lost: at
  the default coherence time, about 1e-11 of the wait at a width of 20 Hz
  and 1e-8 at 1 Hz. Other inputs of `decay_time` give the same results.
- **`calibration.adaptive_t1_update` far from the rate and at its edges.**
  For a 0 after no wait through a readout with no assignment error (which
  50 calibration shots can measure) it divided by zero at most rates and
  returned a changed posterior at the others, and where the wait is far
  shorter or longer than the rate it lost its digits to differences, down
  to a shape of 1e12 or a division by zero. It is now computed from sums of
  terms that are not negative. A 1 through a readout whose `error_0to1` is
  0 gives `(shape, rate + wait)` for every wait, and a 0 through one whose
  `error_1to0` is 0 tends to `(shape + 1, rate)` as the wait tends to 0. A
  shot that says nothing or has no meaning returns the prior, which a
  caller cannot tell from an update that changes nothing: no wait, an
  infinite, negative or NaN wait (a negative or NaN wait gave numbers
  before), a rate or shape that is not positive, and an outcome the readout
  never reports. Shots between these give the same results to within
  rounding.
- **`controller.sample_waveform`, `shape_key` and `shape_known` say what a
  waveform node is.** A node that is not a mapping, or a mapping without a
  `"shape"`, failed with a `TypeError` or a `KeyError` about indexing. It now
  raises `pulse.InvalidTypeError` or `pulse.InvalidValueError` that says a
  waveform node of an exported program is a mapping with a `"shape"` and
  shows what was given. `sample_waveform` refuses a `samples_per_cycle` that
  is NaN, infinite, zero or negative with `pulse.InvalidValueError`. `None`
  is still taken by `shape_key` and `shape_known`.
- **Examples 19, 20 and 21 on a controller of coarser timesteps.** On a
  controller that starts and times operations every 4 cycles
  (`Controller(cycles_per_timestep=4)`), the binary search of
  `examples/21_calibration_protocol.py` did not compile (its first wait was
  275 cycles), and the waits that the estimators of
  `examples/19_classical_calls.py`, `examples/20_adaptive_calibration.py`
  and example 21 choose were any whole number of cycles, which such a
  controller must fail the run on. The kernels now read their line's
  timestep, `pulse.round_duration(line, 1)`, round each answer's wait to the
  nearest whole timestep where they wait, `(w + step // 2) // step * step`,
  and give the estimator the wait that was played; example 21's binary
  search rounds in its estimator, which returns the phase for the wait. On
  a line that takes every cycle a wait is the answer's whole cycles (whole
  ns in examples 19 and 20), where it was the nearest cycle. The Uhrig
  sequence of `examples/13_dynamical_decoupling.py` places its pulses with
  `pulse.round_duration`, which changes nothing on such a line.
- **`shape_key`, `shape_known` and `sample_waveform` refuse a waveform node
  with malformed fields by name.** A node with a shape whose fields were not
  those of an exported waveform failed inside them: a `"scale"` or `"neg"`
  without an operand under `"of"` with `KeyError` or `IndexError`,
  parameters that are not a mapping with `AttributeError`, and samples or
  operands that are not a list with a bare `TypeError`. They now raise
  `InvalidValueError` for a missing operand and `InvalidTypeError` for a
  field of the wrong type, the same from each, naming the node and the
  field. Well-formed nodes give the same keys and samples as before.
## [0.1.0] - 2026-11-13

The first public release, a research preview: APIs, dialects and numerical
behavior may change in any 0.x release.

### Added

- **Gate calibrations.** `pulse.gates` names the gates a quantum system is
  calibrated for (`X`, `X90`, `Y`, `Y90`, `READOUT`, `CZ`), and
  `get_calibration(gate, transition=(0, 1))` gives each one's pulse: in a
  kernel from a line, `get_drive_line(q).get_calibration(pulse.gates.X)` (a
  `DragPulse`, which `drive(line, pulse)` plays) and
  `get_readout_line(q).get_calibration(pulse.gates.READOUT)` (a
  `ReadoutPulse`); outside one from a handle,
  `dev.qudits[i].get_calibration(...)`, and from a coupling,
  `dev.coupling(a, b).get_calibration(pulse.gates.CZ)` (a `FluxCZ`). A
  qudit's `drive` and `readout` (`MicrowaveDrive`, `DispersiveReadout`)
  hold its physics; its tuned pulses are given as `calibrations=`, by gate,
  and read only through `get_calibration`, as a coupling's are.
  What a quantum system does not publish is derived: an `X` amplitude from the
  pulse's area, `X90` at half of it, `Y` and `Y90` at +90 degrees; an
  unpublished `CZ`, `READOUT` or other transition is an error naming the
  coupling or qudit. A qudit's `metadata` holds the user's own JSON
  values, which the library never reads and which do not make two quantum systems
  differ; system files keep them.
- **Shared lines.** A `DriveLine` or `ReadoutLine` may reach several
  qudits and play several tones at once: a readout feedline is
  `ReadoutLine([0, 1, 2, 3], max_concurrent_tones=4)` (1 by default, at most
  the qudits it reaches). Every line has `qudits`; only a dedicated line has
  `qudit`. A kernel's `get_readout_line(q)` of a qudit on it gives one of
  its tones, for `q`. The compiler checks that a line reaching several
  qudits plays at most `max_concurrent_tones` tones at once (a kernel with
  runtime qudits, when a call binds them); spacing and `max_amplitude`
  apply per tone, waveform memory and `max_frequencies_per_line` per physical
  line. Format `/2` of the controller export lists a shared line once,
  with its `max_concurrent_tones`, and gives each event on it its
  `tone_slot` and `qudits`; format `/1` raises `UnsupportedError` for a
  program on a shared line. System files hold one as `{"qudits": [...],
  "max_concurrent_tones": 4, "delay_ns": 12.0}`. A qudit is reached by at
  most one line of each kind. A program on a delayed shared line does not
  export yet.
- **Pickling, for process pools and caches on disk.** Kernels pickle as
  functions do: by reference, or with cloudpickle (Ray, Dask) by value
  when defined in `__main__`, at the prompt or inside a function. Quantum systems, qudit handles and registers
  pickle as what they were built from and unpickle equal, with equal
  hashes; a process builds each quantum system it unpickles once. A quantum system's
  fingerprint covers its calibration: a quantum system with and without one are
  two quantum systems. A shipped calibration pickles as its name, checked against
  the file shipped where it unpickles; any other, as its values. Programs
  (`ck.lower(...)`, bound or not) pickle as MLIR bytecode stamped with the
  build that compiled them (hashes of its native and Python sources, taken
  when it was built) and the Python, and run unpickled (export, simulate, bind)
  without compiling again; another build refuses them with
  `UnsupportedError`, saying to compile again. Errors pickle with what they
  report, so a process pool re-raises them in the parent as they were
  raised. Quantum systems now compare by content.
- **Controllers with their own clocks.** Kernels count cycles of the
  quantum system's program clock, `pulse.quantum_system(..., clock_ghz=)` (or the
  quantum system's own). A controller whose clock is slower starts and times operations
  only every few program cycles: the scheduler puts each line's operations
  on its controller's grid and a `sync` on the grid its lines share, an
  operation off the grid is a compile error naming the line, its controller
  and the nearest valid lengths, and `pulse.cycles_on(line, n)` rounds a
  length onto the grid (`pulse.Rounding`). Controller programs count their
  own cycles, with `"program_clock_ghz"` written when it differs;
  `ControlSystem.reference_clock_ghz` is checked against every controller
  clock and exported; the simulator samples generated waveforms at the
  line's controller clock.
- **Runtime qudits.** A parameter annotated `Qudit` or `Register` (or
  `list[Qudit]`, `tuple[Qudit, ...]`) is bound at each call, like a float:
  the kernel compiles once and runs on any qudits of a quantum system with the same
  structure, including a recalibrated one. An unannotated qudit parameter
  stays static, whatever the call passes. `list[float]` parameters are runtime vectors. Their
  controller exports carry a `program_id`, shared by every call of one
  compile, and `symbols`: each symbol's value in the call, and per event the
  symbols its qudit, frequency, phase and waveform depend on.
- **Variadic qudits.** A kernel may take `*qudits`:
  `def k(tau: float, *qudits: Qudit)` is called as `k(tau, q0, q1, ...)` or
  `k(tau, *dev.qudits[0:4])`, and from another kernel as
  `k(tau, *qudits)`. In the kernel `qudits` is a register of the call's
  qudits, which indexes, slices, iterates and has a `len()`. Annotated
  `Qudit` it is a runtime register, compiled once per number of qudits;
  unannotated, the kernel is specialized on the qudits. A call may pass
  none. A `*` parameter takes only qudit handles: another annotation is a
  `TypeError` when the kernel is defined, another value one when it is
  called. Kernels still cannot take `**kwargs`. A list or tuple of qudit
  handles is not a register: pass a `Register` (`qs.qudits[0:4]`) or use
  `*qudits`. `kernel.static_parameters` and `kernel.runtime_parameters`
  list parameters in the order of the signature.
- **Control systems.** A quantum system can hold the controllers that play it:
  `pulse.Controller` (a controller's limits, the drive and readout lines it
  plays, its peer latency, clock skew and alignment tolerance, its
  `supports`, `backend`, `model` and `version`) and `pulse.ControlSystem`
  (its controllers, its links by name, each `Link` with the `controllers`
  it reaches). `pulse.quantum_system(quantum_system, control_system=...)` checks
  the wiring against the quantum system and raises one
  `QuantumSystemDefinitionError` listing every problem. `compile(kernel, quantum_system=qpu)` checks every program against
  the system: a line on no controller, each controller's own limits, a
  capability (`pulse.Capability`) a controller lacks, and a call over a link
  that does not reach its controllers fail to compile.
  `compile(kernel, control_system=...)` takes a system, or one `Controller`
  that stands for a system of it alone: what that controller cannot take is
  an error that says to describe the whole system. A system without
  controllers states only its links and lanes. A controller that
  supports `loop` holds a rolled loop's body once against `max_pulses`; one
  that does not plays it unrolled, and its limit error names the loop; unrolling adds pulses,
  not waveform memory, which holds each shape once. `rcp` keeps a branch
  on a readout the `feedback_latency_cycles` of the controllers that read out.
  A line's calibrated delay is part of its declaration,
  `Controller(drive_lines=[DriveLine(5, delay_ns=4.0), 6],
  readout_lines=[ReadoutLine(5, delay_ns=12.0)])` (times or numbers of ns;
  a bare carrier index is an undelayed line), and a control system's
  `reference_clock_ghz` is its shared clock; new delays alone schedule its
  programs again without tracing them. Without a
  declared `clock_ghz`, a quantum system's program clock is its fastest
  controller clock when every other one divides it; clocks that do not
  divide evenly are a `QuantumSystemDefinitionError` that lists the program clocks
  that work, and every controller clock must be a whole multiple of the
  reference clock. Each controller of a system may run its own clock: every
  line is scheduled on its own controller's grid, a `sync` and a wait from
  an answer on the grid all lines share, and a runtime qudit's lines on that
  shared grid too, so one schedule fits any qudits a call binds. Each
  controller's limits, line delays and `rcp` readout latency count its own
  cycles, and `custom()` samples an envelope at the rate of the line that
  plays it, while samples given at another rate fail to compile.
  `export_to_controller(controller=k)` and `export_to_emulator(controller=k)`
  export controller `k`'s part of the program in its own cycles: its
  lines, the events it plays, submits or takes the answer of, its calls and
  its limits, with the program's event and line ids. A program that plays
  the lines of more than one controller needs `controller=`; a controller
  the program does not use exports a valid empty program, and a program
  of calls alone is exported by the controller that makes them.
  `Link(per_controller=True)` (`per_controller = true` in a system file)
  gives each controller its own instance of a link, shared by default:
  its own slots, so its calls do not wait for another controller's, its own
  calls in its export (tagged `"controller"`), its own processor to place
  the link on, and no cross-controller start uncertainty in its budgets. A
  call whose measurements and answer are on different controllers fails to
  compile.
  Budgets between controllers add each one's start uncertainty, its
  `clock_skew_cycles` plus one of its own cycles without a
  `reference_clock_ghz`: a pulse that branches on, or computes with,
  another controller's readout waits for the reader's feedback and peer
  latency and both uncertainties (`rcp` waits that long for each pair of
  reader and user, and a pulse on the reader's controller its feedback
  latency alone; starting sooner is a `ControllerLimitError` naming the
  cycle), and an answer taken on another controller than the one that sent
  the request is due that much later (the two controllers' uncertainty; the
  link's worst pair when the scheduler cannot tell which they are). The
  first pulse after a sync of several controllers' lines, on each of them,
  must land within its controller's `alignment_tolerance_cycles`: its start
  uncertainty and its rounded line delay, else a `ControllerLimitError`.
  Under `rcp`, a pulse that follows another controller's on one of the
  `max_concurrent_drives` or `max_concurrent_readouts` lanes starts their
  start uncertainty after it.
- **Processors.** `pulse.Processor` is a classical processor on a
  controller (`Controller(processors=[...])`), which runs the classical
  functions called on its `links`; a link belongs to at most one processor
  of a system (of each controller, for a per-controller link). Compiling checks each function there: an operation in its
  `unsupported` list (named with its line), `max_ops_per_function`,
  `max_state_bytes_per_function`, `fixed_cost_only`, and its compute time at
  the processor's `cycles_per_op` (`pulse.controller.OpCycles(div=20)`, one
  cycle per class not given) and `clock_ghz` against its
  `max_latency_ns`. It checks each processor's `max_ops_total`,
  `max_state_bytes_total`, `max_calls_per_shot`, `max_bytes_per_shot` and
  `max_concurrent_calls` (default 1) across its functions. Operations come
  in the classes of `pulse.controller.OpClass`; `OpClass.LOOP` is a rolled
  loop's counter and jump per iteration, and a processor with it
  `unsupported` runs loops unrolled, so their size counts unrolled.
  `FunctionCost.ops` is an `OpCounts`, and a built-in's `controller_cost`
  hook returns one. `pulse.controller.ExpressionTerm` names the terms of an
  exported run-time expression. `dispatch_keys={"name": key}` gives the
  functions a processor runs fixed dispatch keys. `scheduled.controller_usage` reports
  each processor's functions and totals against its limits
  (`.within_limits`; `print` it for a table). A program over them does not
  compile: its `ControllerLimitError` carries the report as `usage`, every
  limit exceeded with by how much (`usage.exceeded`, `LimitExceeded`), and
  ends its message with the table. Descriptions and system files state
  processors as `[[processors]]` tables.
- **Controller descriptions.** `pulse.controller("vendor.model",
  drive_lines=..., readout_lines=...)` loads a controller from a TOML
  description installed with cudaq-pulse (or one given by path), parsed
  once, with the installation's wiring. `reference.controller` ships.
- **System files.** `QuantumSystem.as_dict()` writes a QPU as one mapping, format
  `cudaq-pulse.system/1`, with the keys of `pulse.quantum_system`'s keywords
  (`"name"`, and `"qudits"`, `"couplings"`, ... for one not registered),
  which `pulse.QuantumSystem.from_dict(data)` reads back,
  and `pulse.QuantumSystem.load(path)` from a JSON file, reporting each problem
  with its line. A file written from
  another version of an installed description is noticed once
  (`UpgradeNotice`). `python -m cudaq_pulse.doctor --system FILE` checks a
  system file and whether its controllers' backends are installed.
- **A bound on how long a program runs.** `Controller` takes
  `max_program_duration`, a time or a number of ns, the longest program the
  controller runs. Building the module sums the program op after op, every
  iteration of its loops, and a program longer than it, or than 2**60
  cycles without one, is a `CompilationError` at the op or loop that passes
  it; trip counts multiply without overflow. A wait whose length a float
  sets is counted at its lowest length, and the call checks the length
  again with its value; in an `if` arm, it counts only as far as it makes
  that arm the longer one. A line's `delay_ns` counts too: a delay longer
  than 2**60 cycles, or one that takes the scheduled program past them, is
  a `CompilationError`.

### Changed

- **Long rolled loops are checked without playing every iteration.** The
  controller check walks a rolled loop of more than 64 iterations three
  times when its iterations play alike one period apart, and finds what it
  found with every iteration played, in the same order. Past 10,000
  violations, `ControllerLimitError.violations` and `check()` give a
  sequence that builds each violation when read, with an exact `len()`;
  `str(error)` is unchanged. `ScheduledKernel.schedule` is a list up to 10,000
  events and past that a sequence that builds each event when read, from
  its op and its loops' iterations, so its type is now
  `Sequence[ScheduledEvent]`; `ScheduledKernel.duration` no longer lists the
  events. `classical_report()` takes a long loop without classical calls
  once instead of once per iteration, with the same report.

- **The simulator says which systems it has no model for.** Simulating a
  system that is not a transmon raises `UnsupportedError` (a
  `NotImplementedError`): export and hardware runs work.
- **A simulation step too coarse for its qudits warns.** A `dt_ns` passed to
  `simulate` that takes fewer than 20 steps per period of the fastest
  frequency the simulation holds (a qudit's level spread with three or more
  levels, or the detuning of coupled qudits) issues a `PulseWarning` at the
  caller's line, naming that frequency and a step that resolves it; such a
  step damped the coherence of levels 0 and 2 silently. Examples 03, 14,
  19, 20 and `transmon/transmon_surface17_evolve_gpu.py` take steps that resolve
  their qudits, so two print converged values: example 14's survival at
  depth 20 is 0.952 (was 0.954), and example 20's level-2 branch
  probabilities change (outcomes `(1, 2, 2)` 0.002, was 0.006).
- **The default simulation step resolves many levels.** Without `dt_ns`,
  `simulate` takes 20 steps per period of a qudit's level spread as well as
  of coupled qudits' detuning: 0.025 ns for a transmon with 6 levels and a
  200 MHz anharmonicity, whose levels spread over 2 GHz and which 0.05 ns
  dephased. Wherever 0.05 ns already resolved the simulation (a transmon
  of up to four levels whose anharmonicity is under 333 MHz, as every
  qudit of `transmon_surface17`), the step and the results are unchanged.
- **A simulation that diverges raises instead of returning NaN.** A step
  too coarse for the integrator (4 transmon levels at `dt_ns=1.0`, about
  two steps per period of their 552 MHz spread) made its state overflow,
  and `simulate` returned a density matrix of NaN or of entries near
  1e234. It now raises `ExecutionError`, naming the qudit or coupled pair
  whose frequency the step misses, the step and one that resolves it, with
  a note giving the line that called `simulate`; on the CPU and on the GPU,
  with no cost to a run that does not diverge.
- **Simulation models are read-only.** A model's levels by qudit are fixed
  when it is made, and `SimulationModel` and `TransmonModel` are immutable,
  as built-in types are: setting or deleting one of their attributes raises
  `TypeError`. Subclass them to change what they give a qudit; a subclass
  is not immutable. `simulate` keeps the step it
  resolves for a quantum system with one of them, so a second call on that
  quantum system skips the checks, and drops it when the quantum system is freed.
- **Calibration on the controller.** `cudaq_pulse.classical.calibration`
  adds the estimators of millisecond on-controller calibration in controller
  form: adaptive T1 tracking with assignment errors (`adaptive_t1_update`,
  `adaptive_t1_wait`), the frequency binary search
  (`binary_search_update`, `binary_search_wait`, `binary_search_phase`),
  the analytical decay estimator (`decay_time`) and the sparse phase
  estimator (`sparse_phase`, `pi_train_amplitude`, `ramsey_detuning`).
  `examples/21_calibration_protocol.py` runs the millisecond calibration
  chain of M. A. Marciniak, R. T. Birke, J. B. Severin, F. Berritta,
  D. Kjær, F. Nilsson, S. N. Themadath, S. Kallatt, J. L. Webb, K. Bentsen,
  T. Madsen, Z. Sun, S. Krøjer, C. W. Warren, J. Hastrup and M. Kjaergaard,
  "Millisecond-Scale Calibration and Benchmarking of Superconducting
  Qubits", arXiv:2602.11912 (2026), as one program with its estimators on
  the controller link, its adaptive T1 step after F. Berritta et al.,
  "Real-time adaptive tracking of fluctuating relaxation rates in
  superconducting qubits", arXiv:2506.09576 (2025);
  `benchmarks/classical/calibration_protocol.py` checks it end to end over
  many seeds against the published numbers.
- **What classical functions cost a controller.** `scheduled.controller_usage`
  reports each classical function's operations (read from its body; an
  expression of constants folds, and dividing by a constant is a multiply),
  state in bytes and compute time against `max_latency_ns` on the
  `Processor` that runs it, and each link's calls, slots and bytes per
  shot. `processor.usage(fn)` is one function's cost on a processor on its
  own: its cycles, and its time when the processor has a clock.
- **Faster simulation of long programs.** Idle waits and square pulses in
  their frame are propagated exactly, at a cost independent of their
  length, and driven stretches on registers of up to four levels by RK4
  maps built at once (a 100 us T1 shot: 104 s to under 1 ms). Idle waits of
  coupled qudits are exact too, in the frame that turns with their
  couplings, and on `backend="gpu"` a long idle stretch is propagated
  exactly on the host while the GPU steps the drives around it.
  `simulate(branches="sampled")` (or `pulse.BranchCoverage.SAMPLED`) follows
  only the branches the shots take, so a program that measures many times in
  one shot does not cost time exponential in its measurements. A loop that waits each round on a variable
  or blocking wait costs the same host time per round at any length (example 19's T1 tracker, 30 to 120
  rounds: about 0.55 ms per interval throughout, was 1.5 to 4.7 ms); other programs with calls are scheduled
  again whole after each answer, so their host time per interval grows with the rounds before it. Finding a
  program's next measurement and next call is now linear in its length.

- **Kernels.** `@pulse.kernel` traces a Python function into Pulse-dialect
  MLIR. Calling a kernel with qudit handles compiles it for their quantum system on
  first use, caches the specialization, and runs it; `kernel.lower(...)`
  stops before running, and `pulse.compile(kernel)` compiles ahead of the
  call. `float` parameters stay symbolic, so a parameter sweep compiles once.
  The module with a call's values substituted, which exports and the LLVM
  stage read, is shared by every call with the same values once they
  recur. Kernels call other kernels, loop with `range`, and branch on measurement
  results. A number the arms of an `if` on a measurement set differently
  (`if m: amp = 0.3` / `else: amp = 0.1`) holds the value of the arm that
  ran, as one `arith.select` on the measurement, in `elif` chains, nested
  ifs and rolled loops too. Lowering keeps the select where the quantum system
  takes that amplitude, phase or frequency at run time, so every use reads
  the one value; otherwise, and for durations and waveform shapes, each op
  that reads it runs in both arms of an `if` on the measurement. No quantum system
  takes one at run time yet. Either way the ops wait for the measurement
  and schedule and simulate alike. A name assigned in only one arm, with no
  value before the
  `if`, raises a `CompilationError` naming it and the line of the `if`.
  Kernels take their qudits as parameters; a call without qudit
  handles raises `NoQuantumSystemError` unless the kernel was compiled for a quantum system
  (`pulse.compile(k, quantum_system=dev)`).
- **Lines and their tones.** `get_drive_line(q)` and `get_readout_line(q)`
  return the line alone, one value that is not unpacked or iterated;
  `line.tone` is its own tone, and `line.tones[(lower, upper)]`, a
  read-only mapping keyed by levels, the tone of each transition of its
  qudit: the line's own tone is that of the model's `default_transition`
  (`(0, 1)` in the shipped models), and another transition's starts at its
  frequency from the model, with phase 0. `drive(line, waveform)` and
  `readout(line, waveform)` play on the line's own tone and, by keyword
  only, `tone=` on another, such as another line's; the frame operations
  take the tone, as in `shift_phase(line.tone, phase)`.
  A transition the qudit does not have raises a `KeyError`
  (`pulse.NotFoundError`) that lists those it has.
- **Loop unrolling.** A `range` loop whose variable is never read is kept
  as one rolled loop, unless its estimated unrolled size (trip count times
  the calls in its body) is at most the unroll threshold: 8 by default, the
  measured break-even point. The threshold is a compile option only, an
  `int` of 0 or more set with `pulse.compile(k, unroll_threshold=)` or
  `@pulse.kernel(unroll_threshold=)`; 0 means never unroll, so every such
  loop stays rolled, even one of no or one iteration. No environment
  variable sets it.
  Lines and tones kept in a list, tuple or dict, retuned with
  `set_frequency` or not, are carried through a rolled loop. A rolled body
  may iterate over qudits (`for q in qs`) and gather their lines in a list.
- **Runtime wait lengths.** A `wait` whose length is computed from `float`
  parameters with `+`, `-`, `*` and `/` (`wait(d, tau)`, `wait(d, tau / 2)`)
  keeps them runtime parameters: a T1, Ramsey or echo sweep compiles once,
  and a call with a new length costs about as much as a cached call. Each
  call rounds the length to the nearest clock cycle (ties up) and schedules
  exactly as the kernel compiled with that length would. The optional
  `wait(line, length, bounds=(lowest, highest))` bounds it in cycles; a
  length that is not finite, is negative or is out of bounds raises
  `ValueError` at the call. A literal length must be a whole number of
  cycles. A length computed from the answer of a classical call makes the
  wait a variable region: it is rounded the same way, clamped to its
  bounds, and opens a new segment (below). A length from both, such as
  `wait(d, answer + tau)`, compiles once too: each call checks that its
  float part (the length with its answers at 0) is finite and at most the
  upper bound, and the whole length is clamped to the bounds at run time.
- **Python in kernels.** List, dict and set comprehensions, set displays
  and generator expressions are unrolled while tracing, so
  `[get_drive_line(q) for q in qubits]` builds a list of lines and
  `sum(a for a in amps)` works; a lambda or nested `def` raises a
  `CompilationError` that says what to write instead. Calls with
  `*args` and `**kwargs` are unpacked
  while tracing, so `sync(*lines)` synchronizes a list of lines built in a
  loop. Helpers called from a kernel may take keyword-only, `*args` and
  `**kwargs` parameters; methods of helper objects, `functools.partial`
  objects and decorated helpers that use pulse ops are inlined too. A
  method is inlined like a plain helper, with its object as `self` (its
  class as `cls`) and the globals of the module that defines it, also when
  it reaches a pulse op only through `self`, `cls` or an object `self`
  holds (`self.wf()`, `self.gates.x90(...)`), when it is inherited, a
  `staticmethod` or `classmethod`, stored as a bound method, or an
  object's `__call__`. Lines
  and tones may be kept in any container, such as a list of lines or a
  dict, and lists of them support `pop`, `insert`, `extend`,
  `remove` and `del xs[i]`. `sync()` takes lists and tuples of lines, as
  in `sync(lines)`. A pulse op given the wrong kind of argument, such as a
  tone where its line belongs, raises a `CompilationError` that names the
  op and the argument when it is traced, not an MLIR verifier error.
  Errors raised while tracing carry a note with the file, line and source
  of the kernel line, and of each helper line, that raised them; a
  misspelled op or attribute gets a "did you mean" suggestion, and
  `pulse.drive(...)` says that the kernel language is in `cudaq_pulse.ops`.
  A failing `assert cond, "msg"` reports "assertion failed in kernel: msg".
  Starred assignment, `first, *rest = xs`, works, and so does slice
  assignment on every supported Python. A construct the tracer does not
  support, such as a `match` class pattern or an assignment to a global,
  is named in the error, with what to write instead, rather than reported
  as an unsupported bytecode instruction. A `float` argument that tracing
  makes static, because `abs`, `min`, `math.*`, a comparison, a `range`
  bound or a waveform duration needs its value, warns once per kernel and
  argument, since each new value then compiles the kernel again. The
  warning, a `UserWarning` that is also a `RuntimeWarning`, names the
  argument, the operation and the kernel line (and the helper's line when
  the value is needed in a helper), and suggests passing a host-computed
  value, annotating the argument as `int`, or giving it a fixed value.
  Compiles of one kernel that trace at once warn once between them, and a
  cached call checks nothing new.
- **Operations.** The kernel language lives in `cudaq_pulse.ops` and is
  used by bare name inside kernels. Drive and readout channels per qudit; `drive`, `readout`,
  `wait` and `sync`; phase and frequency control (`shift_phase` follows the
  McKay et al. 2017 virtual-Z convention); Gaussian, square, DRAG (beta in
  clock cycles), cosine, tanh-ramp, Gaussian-square and sampled waveforms;
  waveform sums, differences, scaling and negation (exact) and products
  (sampled once per clock cycle).
- **Editor support with no configuration.** The wheel installs
  `__builtins__.pyi` at the root of site-packages, generated at build time
  from `cudaq_pulse.ops.__all__`, so Pylance (in VS Code and VS Code-based
  editors), pyright and basedpyright know the operations used by bare name
  inside kernels: no undefined-name warnings, with completion, hover documentation and checked
  arguments. The names are builtins in the whole environment, outside
  kernels too; see the new Editor Support page. The getting-started advice
  to add a `pyrightconfig.json` is gone.
- `python -m cudaq_pulse.doctor --setup-editor` configures mypy and ruff,
  which take no names from an installed package: it shows the change to the
  project's mypy and ruff configuration and writes it when confirmed or
  with `--yes`. The mypy change enables `cudaq_pulse.mypy_plugin`, which
  types the operations in files that import cudaq_pulse; the ruff change
  lists them as `builtins`.
- `cudaq_pulse.ops.__all__` lists the kernel language.
- `ScheduledEvent.start` and `ScheduledEvent.end`: an event's scheduled
  times in clock cycles as `int`, raising `ValueError` on an event that is
  not scheduled yet.
- `Kernel` and `CompiledKernel` are generic in the decorated function's
  parameters, so type checkers check `k(...)`, `k.lower(...)` and
  `pulse.compile(k)(...)` against the kernel's signature.
- `square()` is typed to take the complex and `[re, im]` amplitudes it
  accepts.
- `custom(duration, f)` samples the Python function `f` once per clock cycle
  while the kernel is traced, so custom envelopes compile, schedule and
  simulate like the built-in ones; it takes a callable, not an envelope
  name, and up to 252 clock cycles, like `custom_samples`.
- **Compilation.** Verification, constant and phase folding and pulse
  fusion by default; ASAP, ALAP and resource-constrained schedules
  (`pulse.compile(control_system=...)`); per-kernel schedule policies and
  schedule blocks. `pulse.ScheduledKernel.mlir(level)` returns the module at an IR
  level (`cudaq_pulse.compiler.IRLevel`: `"pulse"`, the scheduled Pulse
  MLIR, `"qop"`, `"cudm"` or `"llvm"`), `ScheduledKernel.schedule` the timed events
  (`cudaq_pulse.compiler.ScheduledEvent`), `ScheduledKernel.duration` how long the
  program runs as a `pulse.Time`, `ScheduledKernel.metrics` the compile
  times (`cudaq_pulse.compiler.CompileMetrics`), and `ScheduledKernel.timeline()` a
  plot (with the `[viz]` extra). `QuantumSystem.qudit(label)` finds a qudit by
  its label and `QuantumSystem.coupling(a, b)` the coupling of two.
- **Optimization passes.** `passes=` takes members of `pulse.Pass`, a
  string enum, or their names, in any order and combination: `VERIFY`,
  `FOLD_CONSTANTS` (constant arithmetic computed at compile time),
  `REMOVE_UNUSED` (operations whose results nothing uses), `MERGE_WAITS`
  (constant waits in a row on one line joined into one),
  `SIMPLIFY_CONTROL_FLOW` (syncs that order nothing, blocks that take no
  time, loops that run once or never), `FOLD_PHASES` (frame changes folded
  into the next drive), `FUSE_PULSES` (square pulses of the same amplitude
  in a row merged) and `HOIST_LOOP_INVARIANTS`. The default is `VERIFY`,
  `FOLD_CONSTANTS`, `REMOVE_UNUSED`, `FOLD_PHASES` and `FUSE_PULSES`. An
  unknown name is a `ValueError` that names the closest member. Pattern
  passes that follow one another run as one rewrite, so compiling, binding
  a call's values and exporting a new binding are faster. When a call binds
  `float` parameters, `FOLD_PHASES` and `FUSE_PULSES` run again, if the
  kernel compiled with them, where the values reach: a phase bound to a
  number folds into the next drive, and square pulses whose amplitudes are
  bound equal fuse. `cudaq-pulse-opt` runs each pass by name
  (`pulse-fold-constants`, `pulse-remove-unused`, `pulse-merge-waits`,
  `pulse-simplify-control-flow`, `pulse-fold-phases`, `pulse-fuse-pulses`,
  `pulse-hoist-loop-invariants`), as well as `pulse-unroll-classical-loops`
  and `pulse-schedule-rcp` with the control system's lanes as options (`max-drives`,
  `max-readouts`, `readout-latency`, `switch-penalty`, `alap`).
- **Quantum systems.** `pulse.quantum_system` is the one quantum system getter: it
  describes a machine's physics and a qudit layout, from a registered
  name (`pulse.quantum_system("transmon_surface17")`) or built directly
  (`pulse.quantum_system(name="chip", qudits={...}, couplings=[...],
  model=...)`), with `layout=`, `calibration=`, `measurement_run=`,
  `control_system=` and `clock_ghz=` keywords, or, with no argument, the
  process quantum system; a string is always a name, and
  `QuantumSystem.load` / `QuantumSystem.from_dict` read system files.
  `qs.replace(...)` makes a variant of a quantum system with the same
  keywords, as `dataclasses.replace` does; a `QuantumSystem` passed to
  `pulse.quantum_system` is a `TypeError`. Quantum systems compare by
  content and share compiled kernels, but handles of two quantum systems, even
  equal ones, do not mix in one call or in a kernel compiled for one
  (`QuantumSystemMismatchError`), and an empty `layout` is a
  `QuantumSystemDefinitionError`. The shipped quantum system,
  `"transmon_surface17"`, is a 17-qubit transmon quantum system built from
  Krinner et al., Nature 605, 669 (2022).
  A quantum system's `model` (`cudaq_pulse.quantum_systems.TransmonModel` by default, a
  `SimulationModel` class or instance, or `None`) says how the simulator
  treats its qudits and which operator its couplings are (the exchange
  g (a^dagger b + a b^dagger), in the rotating-wave approximation, for
  `TransmonModel`); each model class declares its levels (3 for
  transmons), and `TransmonModel(levels={0: 4})` sets a qudit's own. No
  label changes the physics: quantum systems have no `architecture`.
  A coupling is `Coupling(qudits=(a, b), strength_hz, calibrations={})`: the
  qudits it couples, in order (two in this release), the strength in Hz of
  the model's operator (g / 2 pi of the exchange), or `None` when it
  is not measured yet, which compiles, schedules and exports while
  `simulate` refuses it by name, and its tuned gates,
  `{pulse.gates.CZ: FluxCZ(duration_ns, buffer_ns=None,
  interaction_frequency_hz=None)}`; the `transmon_surface17` quantum system gives its
  published CZ values, and `cudaq_pulse.quantum_systems.transmon.CZ_LAYERS` the
  (auxiliary, data) pairs of each of its CZ time steps. A quantum system's
  `residual_zz` lists `ResidualZZ(qudits, rate_hz)` entries, a static ZZ
  rate beyond what the couplings produce; the simulator's module carries
  them as typed static terms of its quantum system
  (`static_terms = [#pulse.static_term<zz, qudits = [a, b], rate_hz = ...>]`,
  checked when parsed), and their Hamiltonian term is `static_zz`. Couplings and residual ZZ entries
  are checked when the system is built, all of them at once: each is
  between two distinct qudits of the system (three or more are refused in
  this release), one per pair in either order, with finite strengths and
  rates (zero and negative allowed), a gate's non-empty name, times of 0 ns
  or more and an interaction frequency above 0 Hz. A config or file with
  problems raises `pulse.QuantumSystemDefinitionError` (a `ValueError`) listing all
  of them in `problems`, each a `pulse.Problem` with its path in the config
  (`layout[2]`), the offending value and a fix, and for a file its line and
  column; an unknown key or quantum system name suggests the closest one, and the
  reserved keys (`zones`, `sites`, `moves`, `transport`) are problems too.
  `python -m cudaq_pulse.doctor --system FILE [--json]` runs the same checks.
- **Calibrations and the transmon model.** `cudaq_pulse.quantum_systems.Calibration`
  loads fitted values, each with its kind, source, uncertainty and measurement run,
  apart from the published quantum system, and `pulse.quantum_system` takes `calibration=`
  and `measurement_run=`. `cudaq_pulse.quantum_systems.transmon_model` computes
  flux-tunable transmon levels and charge-coupled pairs from circuit values.
  The shipped `transmon_surface17` calibration has one system-wide charge coupling,
  fitted to the measured `|11>`-`|20>` coupling of X2-D4, so the
  `transmon_surface17` quantum system's exchange (5.67-6.08 MHz) and idle ZZ (-4.5 to -7.3 kHz) depend on
  each pair's frequencies; calibrated qubits convert detunings to and from flux quanta.
  It also holds in-model sudden-net-zero CZ knobs for all 24 pairs (mean
  duration 65.0 +- 4.8 ns against the published 68(7) ns), each with its
  predicted phase and leakage, flags and alternatives.
- **Simulation.** `pulse.simulate` evolves a compiled call with T1, T2 or
  Hahn-echo dephasing, thermal populations, exchange couplings, residual ZZ
  and any number of transmon levels (by default those the quantum system's model
  declares, 3 for a transmon; `levels=` sets them for every qudit or, as a
  dict, per qudit), either with a NumPy reference
  integrator (`backend="cpu"`) or on NVIDIA GPUs through cuDensityMat
  (`backend="gpu"`, Linux, experimental). Programs that measure and branch
  are evolved as an exact ensemble over outcomes. The simulated space holds
  only the qudits the program gets a line on, whatever their quantum system indices
  (a pair at qudits 13 and 3 is a two-mode problem); `SimulationResult.qudits`
  and `ScheduledKernel.qudits` give the quantum system qudit of each mode, and the other
  qudits are classical spectators. `result.level_population(level, qudit)`
  and `result.level_populations(qudit)` give a qudit's level probabilities
  from its reduced state, for any number of levels; `qudit` (a quantum system index
  or handle) may be left out when the result models one qudit, and a qudit
  or level the result does not have is an `InvalidValueError` listing those
  it has. `result.branches` holds one `Branch` per measurement path: its
  `levels`, `probability` and classical `calls`, with `answers(function)`
  for the answers of one function.
- **Classical calls at QPU runtime.** `classical`, a classical real-time
  dialect for co-processing at QPU runtime: pulse programs call GPU, host or
  FPGA services (decoders, estimators, calibration updates) while the QPU
  runs and use their answers in the same shot. `@pulse.classical` declares a
  function from its type hints (`def decode(syndrome: pulse.Bits) -> bool`),
  with a latency model and a link; a list parameter takes its length from
  the call, each length makes a version of the function (`flip__3`), and
  list results take theirs from the body (and the plain Python helpers it
  calls). `pulse.Length` (`typing.Annotated`)
  states a fixed length where one schema is wanted:
  `pulse.Length[pulse.Bits, 8]` (eight measurements read as bits) and
  `pulse.Length[list[int], 8]` (eight numbers). One readout passed where a
  list is taken is a compile error that gives the fix
  (`decode.submit([m])`). A call record or
  report row names the function (`call.function`, `"flip"`), its version
  (`call.compiled_name`, `"flip__3"`) and the key its requests are
  dispatched by (`call.dispatch_key`: the FNV-1a hash of the compiled name,
  or the key a processor's `dispatch_keys` fixes; the call manifest's
  `"dispatch_key"`). Two names that hash to one key on one link are a
  compile error. An external function's stub is a
  declaration whose body is a placeholder for its result (`return float()`,
  `return syndrome[:2]`); its unsized list parameters make versions as for
  `@pulse.classical`. Simulation and emulation check every answer's list
  lengths. `fn.submit(...).result()` calls it in a kernel, with `timeout=`
  (a time such as `350 * pulse.ns`, or a number of nanoseconds, as the
  declaration's latencies take) for a fallback. Type checkers and editors see
  the function's own signature: a wrong argument is an error where it is
  passed, and
  `.submit()` returns a `Pending` of the result's type. Links are named in
  `ControlSystem(links={...})`. Every schedule budgets the worst-case
  latency, holds link slots and reports each call's slack and its hidden and
  exposed latency (`ScheduledKernel.classical_report()`); `pulse-classical-check`
  verifies slots, deadlines and ordering. A wait whose length is an answer,
  and a blocking wait for an answer, are barriers for the lines that depend
  on them (through a `sync`, a measurement or answer, a branch or a shared
  tone): those lines split into segments (`ScheduledKernel.segments()`) whose start
  shifts with the run-time lengths before them, and other lines keep their
  time, so qubits waiting on answers of their own run side by side.
- **Simulating and emulating calls.** `pulse.simulate` binds answers per
  measurement path, with timeouts from the latency model, assignment errors
  and relaxation during readout, IQ points from a dispersive readout model,
  and `quantum_system=` to simulate a drifted quantum system without compiling again.
  `ScheduledKernel.export_to_emulator()` writes the schedule, segments and call manifest
  for a controller; `classical.emulation.emulate` runs a program in virtual
  time against real services, in process or over UDP. Requests and answers
  use the CUDA-Q real-time wire format (`classical.wire`). The
  cuDensityMat runtime keeps a classical handler table per run.
- **CUDA-Q QEC decoders.** `pulse.classical` takes CUDA-Q QEC's real-time
  decoding functions (`cudaq_qec.qec.enqueue_syndromes`, `get_corrections`,
  `reset_decoder`, cudaq-qec 0.6.0 to 0.8.1): a kernel calls a decoder
  configured in CUDA-Q QEC with CUDA-Q QEC's arguments, its requests are the
  decoding server's messages, and simulation and emulation answer with the
  configured decoders through CUDA-Q QEC's simulation library. Example
  `27_realtime_decoding.py`.
- **Calibrating while the QPU runs.** `classical.calibration` (adaptive T1,
  a frequency binary search, three-point decay and phase estimators,
  golden-section and Nelder-Mead steps), `classical.random_index` (an
  on-device random source), `classical.loop` (a parameter store whose values
  programs read at run time, and an estimate log), and the outcome
  probabilities of those experiments with ideal pulses
  (`survival_probability`, `ramsey_probability`, `rabi_probability`), for
  drawing shots without simulating them. Every time an
  estimator takes is a `pulse.Time` or a number of ns
  (`ramsey_detuning(mean_hz, theta, 2 * pulse.us)`); converting it costs a
  controller nothing. Examples
  `19_classical_calls.py` and `20_adaptive_calibration.py`, and the
  "Classical Calls at QPU Runtime" guide.
- **Parameter drift.** `pulse.quantum_system(..., parameter_drift=True,
  parameter_drift_seed=5)` (or `qs.replace(parameter_drift=...)`) builds a
  simulated quantum system whose qudit frequencies, T1 and drive amplitudes
  drift: `True` for the default `ParameterDrift()` on every qudit, a model
  for every qudit, or `{qudit: model}`. Compiling reads only its calibrated
  values (`qs.physical_qudits`), so it has its non-drifting twin's
  fingerprint, compiled programs and exports; `pulse.simulate` plays its
  true values (`qs.true_qudits`, the same `PhysicalQudit` type), which start
  at the calibration. Drift time follows the run clock: each `simulate`
  advances it by `shots_count` times the program's duration plus
  `reset_time` (a new `simulate` keyword, by default five times the longest
  calibrated T1 of the program's qudits), holding the true values for the
  call and splitting a call longer than the drift's correlation time into
  chunks of shots; `qs.advance(20 * pulse.ms)` moves time on between
  experiments and `qs.parameter_drift_time` reads it. The defaults
  (`cudaq_pulse.quantum_systems.drift`: `OrnsteinUhlenbeck` frequency and
  amplitude, `TelegraphT1`) are slow, transmon-sized drift; a model of your
  own is any object with `start(calibrated, rng)` and
  `advance(true, calibrated, seconds, rng)`. Example
  `26_drift_following.py` follows a drifting qudit by swapping programs.
- **Controller backends.** `ScheduledKernel.export_to_controller()` exports a
  scheduled kernel for an out-of-tree controller backend, format
  `cudaq-pulse.controller/1` (`cudaq_pulse.controller.FORMAT`): the lines
  with their roles, and every drive, readout, wait, sync and classical call
  with its exact start and end, waveform and parameters (and, with
  `sample_rate_ghz=`, its samples), tone frequency and frame phase (including
  the phase a detuned tone gains between drives), segment and the
  measurement- or answer-conditioned branches it lies in. What is known only
  at run time is exported as an expression over readouts and answers: a
  waveform parameter (`runtime`, including a value a measurement selects),
  a variable wait's length and bounds, a submission's operands, and, on a
  tone whose frame depends on run time, the frame changes since its
  previous drive (`tone`, `frame_updates`), each with where it is made
  (`start_cycles`), so a backend can compute them where the answer arrives
  and the phase the frame gains from there, and each such tone's line and
  the frame every shot starts it in (`runtime_tones`). A program that
  computes nothing at run time exports exactly as before. Within a version,
  keys and event kinds are only added. A `Controller(...)`, given to
  `pulse.compile(control_system=...)` alone or in its `ControlSystem`,
  states what a controller can play (clock, issue
  spacing, waveform memory at its `sample_rate_ghz`, tones, the largest
  amplitude, readout detectors, feedback latency, answer timeouts, program
  size; the compiler itself limits no amplitude) and makes compilation fail with
  `ControllerLimitError` when a program exceeds it, parametric kernels
  included: a limit that only some values of a float parameter exceed, such
  as a tone shift, a waveform width or a wait length, is checked at the call
  with its values, so a call that lowers also exports. `cudaq_pulse.backends` finds backends installed under the
  `cudaq_pulse.backends` entry-point group; a backend that fails to load, is
  not a `Backend` or reads none of the export formats raises
  `IncompatibleBackendError`, and an unknown name `BackendNotFoundError`,
  both `BackendError`s. `examples/controller_backend/` is a toy backend, and
  the "Writing a Controller Backend" guide walks through one.
- **Controller programs that keep their loops.**
  `export_to_controller(version=2)` exports format `cudaq-pulse.controller/2`,
  which grows with a program's operations rather than its executions: a
  loop whose iterations repeat is one `loop` event holding its body, with
  its trip count, period and each tone's phase step per iteration; each
  distinct waveform is listed once; and what follows from the rest is left
  out. The program writes the controller's `sample_rate_ghz` beside
  `clock_ghz`, so it states its own timing (a waveform of n samples lasts
  n × clock_ghz / sample_rate_ghz cycles); the two may be in any ratio, and
  the export raises rather than round a waveform that is not a whole number
  of samples. A line lists its qudits and an event its tones, and `programs` and
  `bindings` are reserved for programs shared by several controllers.
  `controller.unroll()` turns it into format /1. The export and the
  controller limit checks are native, and the checks reason about a
  repeating loop from its first two iterations and its last, so checking a
  rolled loop costs the same whatever its trip count. On a 320,000-event
  rolled program, compiling with limits takes 25 ms instead of 6 s,
  and the /2 export 2 ms and 14 KB instead of 117 MB; /1 is built on the
  same walk, 3 to 4 times faster than before. Values known only at run
  time are in /2 as in /1, with references as places in the tree and a
  waveform's run-time parameters as expressions in its entry, so a loop of
  calls whose answers set its amplitudes stays one loop.
- **Frames on the timeline.** Every shot starts from the reset frame. The
  four frame changes (`shift_phase`, `set_phase`, `shift_frequency`,
  `set_frequency`) are points on the timeline, with a start and no
  duration in the scheduled IR; the next drive or readout on the tone takes
  each, in a loop the next iteration does. The compiler keeps every change:
  where nothing takes one on some path, the export gives it as a
  `frame_update` event of its own (`Event.FRAME_UPDATE`), with its change
  and the tone's frame after it. A change nothing takes is one where it is
  made, also in a rolled loop's body; the change a loop carries out of its
  last iteration follows the loop; one made before a branch that only one
  arm takes starts the other arm. A loop kept rolled stays rolled, and no
  event, loop or program starts or lasts otherwise for a change.
  `Controller(persistent_frames=True)` declares a controller whose
  frames persist from shot to shot: such changes then have no event, and
  the export's `frame_state` gives the frame each tone ends the shot in.
  `Controller(blocks_on_calls=True)` declares one that plays nothing while
  a classical call is out: each call holds every line from its submission
  until its answer is due, in every schedule, and its exports list the
  limit. In a control system of several controllers, a call holds those
  that block and issue it, read a measurement it sends or play with its
  answer.
  Programs without such changes export as before.
- **Timing budgets.** `@pulse.kernel(max_duration_cycles=n)` fails
  compilation when an execution of the kernel can take more than `n`
  cycles: each call of a kernel with its own `schedule=` (a loop body that
  must fit its cycle, checked once whatever the trip count), or the whole
  program for the kernel compiled. `@pulse.classical(reaction_deadline_ns=...)`
  fails it when a call's answer is due later than that after the end of
  the readouts its request carries, in any iteration. Waits whose length
  is known only at run time count at their highest length.
- **Waveform memory.** `Controller(waveform_memory_samples=65536,
  waveform_memory="shared")` describes a controller's waveform memory in
  plain values, the same in Python and in a TOML description: its size in
  samples, and whether each line has one (`"per_line"`, the default) or one
  serves every line (`"shared"`, holding a waveform the lines share once);
  `WaveformMemoryScope` names the two. In format /2,
  each waveform has an `id` from its content and a `shape_id` equal for
  waveforms that differ only in amplitude and phase, and `parameters` says
  what each `float` parameter reaches, so a planner can tell which values
  change only amplitudes. The links are written in /2 under their new
  names (`send_ns`, `slots`, ...), what the controller computes as a list
  of `processors`, and the
  quantum system's name as `quantum_system`. Two waveforms of
  one shape at `float` amplitudes share memory, and a limit that only some
  `float` values exceed is checked when a call supplies them.
- **Event kinds.** `pulse.Event` names the kinds of event in format /2 for
  what a controller does, whatever the modality: `play`, `readout`,
  `wait`, `sync`, `loop`, `call` and `answer` (/1 keeps `drive`, `readout`
  and `submit`). The export holds the plain strings.
- **Backend validation.** `backends.validate(backend, controller=...)` runs
  the export test corpus, a program per event kind, through a backend: each
  program must be emitted or refused with `IncompatibleBackendError`, and
  unknown event kinds and newer formats refused. A backend that gives its
  emitted events back (`events()`) is checked for timing, order, program
  count and limits, and one with an emulator (`emulate()`) against the
  simulator. The report's `ok` and `str()` say what failed.
- **Public API.** The top level is exactly:
  - kernels and programs: `kernel`, `Kernel`, `compile`, `CompiledKernel`,
    `ScheduledKernel`, `Pass`, `simulate`, `SimulationResult`,
    `BranchCoverage`;
  - quantum and control systems: `quantum_system`, `QuantumSystem`, `Qudit`,
    `Register`, `Controller`, `ControlSystem`, `Processor`, `Capability`,
    `Link`, and `gates`;
  - time: `Time`, `ns`, `us`, `ms`, `s`, `round_duration`, `RoundDirection`;
  - classical calls and exports: `classical`, `Bits`, `Length`, `Event`;
  - errors and warnings: `PulseError`, `Problem`, `InvalidValueError`,
    `InvalidTypeError`, `NotFoundError`, `IndexOutOfRangeError`,
    `UnsupportedError`, `CompilationError`, `TimingError`, `ExecutionError`,
    `InternalError`, `QuantumSystemDefinitionError`, `NoQuantumSystemError`,
    `NoProcessQuantumSystemError`, `QuantumSystemMismatchError`,
    `GpuRuntimeError`, `PulseWarning`, `UpgradeNotice`;
  - modules: `viz`, `controller` and `backends`;

  plus `__version__`.

  `simulate(program, *args, **options)` is the one way to simulate: it
  takes a kernel and its arguments as `compile` takes a kernel, or a
  program compiled already, such as one a worker process receives pickled,
  without compiling it again. A module with run-time float parameters
  (`scheduled.generic`) takes their values as `bind` does; the module of a
  call, from `kernel.lower(*args)` or `bind`, takes none. `bind(values)`
  takes one real number per parameter, in the order of `parameters`; too
  few or too many values are an `InvalidTypeError` naming the parameters.
  A bool, str or other non-number is an `InvalidTypeError`, and a NaN or
  infinity an `InvalidValueError`, naming the parameter where the module
  is used, as for a kernel call's float arguments.
  Every error cudaq-pulse raises on purpose derives from `PulseError` and
  has the built-in base of its kind: `InvalidValueError` is a `ValueError`,
  `InvalidTypeError` a `TypeError`, `NotFoundError` a `KeyError`,
  `IndexOutOfRangeError` an `IndexError`, `UnsupportedError` a
  `NotImplementedError`, and `CompilationError`, `ExecutionError` and
  `InternalError` are `RuntimeError`s. An
  `InternalError` is a bug in cudaq-pulse, and its message asks for a
  report. `Calibration.load` of a calibration that is neither shipped nor a
  file raises `NotFoundError`, and a malformed request or answer on a
  classical channel an `ExecutionError`. Every warning cudaq-pulse issues
  is a `PulseWarning`.
  `cudaq_pulse.compiler`, `cudaq_pulse.runtime.simulate` and
  `cudaq_pulse.quantum_systems.transmon_model` list their public names in
  `__all__`, as the other documented modules do.
  `cudaq_pulse.quantum_systems.UnknownQuantumSystemError` (an unregistered
  quantum system name) and
  `cudaq_pulse.compiler.UnsupportedInterpreterError` (a Python whose bytecode
  the kernel tracer does not know) are public, and every public name is in
  the API reference, errors on their own page.
- Quantum system registration, the shipped quantum systems and calibrations, and the kernel
  tracer's caches are safe to use from several threads on free-threaded
  CPython: each quantum system and calibration is built once.
- **Dialects and tools.** The Pulse, Classical, QOp and CuDensityMat MLIR
  dialects with their lowerings to LLVM. A module describes the quantum
  system it plays on in `pulse.quantum_system`
  (`#pulse.quantum_system<qudit_frequency_hz = [..], level_counts = [..],
  anharmonicity_hz = [..], t1_ns = [..], t2_ns = [..],
  drive_scale_rad_per_ns = [..], static_terms = [..]>`, lists by qudit,
  each field optional): a compiled module gives the frequencies it is
  compiled for, a module lowered for simulation the simulated system,
  whose frequencies may differ from its tones'. It describes the control
  system in `pulse.control_system` (`#pulse.control_system<clock_period_fs
  = 1250000/3, lines = [#pulse.line<drive, qudits = [0], delay_cycles =
  3>], controllers = [#pulse.controller<grid_cycles = 2, ...>]>`): the
  program clock's period in femtoseconds as an exact fraction, each line's
  qudits, tones at once, delay and controller, and each controller's grid,
  outcome latencies, start spread and uncertainty, persistent frames,
  blocking on calls and `max_duration_cycles`. A function's
  `pulse.schedule_state` (`#pulse.schedule_state<unscheduled|timed|placed>`,
  unscheduled when absent) says how far it is scheduled: scheduling marks it
  `timed`, or `placed` when a line delay moved some op; `pulse-verify`
  requires a start and duration on every timed op of a timed or placed
  function, and `pulse-merge-waits` takes only an unscheduled one. The
  tools: `cudaq-pulse-opt`, the MLIR driver, which
  also loads out-of-tree pass plugins and whose `--version` prints the
  cudaq-pulse version and the LLVM it was built with; `python -m cudaq_pulse.doctor`, which
  reports what an installation contains and whether GPU execution works.
  A program in the dialects keeps its meaning through MLIR's standard
  passes, such as `cse`, `canonicalize` and `inline`: an operator program
  ends in `qop.evolve`, which evolves the state, so the passes keep it.
- **Packaging.** One abi3 wheel per platform for CPython 3.12 and newer:
  Linux x86_64 and aarch64 (manylinux_2_28) with the CUDA 12 and CUDA 13
  GPU runtimes, selected by the `[cu12]` or `[cu13]` extra, and macOS arm64
  (compiler only). The wheels link their own MLIR, so they need neither
  CUDA-Q nor an LLVM installation. Free-threaded CPython 3.14 (3.14t) has
  its own wheel per platform, whose extension runs without the GIL.
  `cudaq-pulse-opt` comes in a distribution of its own, `cudaq-pulse-tools`,
  one `py3-none` wheel per platform for every Python, which
  `pip install cudaq-pulse` installs automatically (`cudaq-pulse` requires
  it at the same version). Each
  wheel carries its license files and `THIRD_PARTY_NOTICES`, generated from
  what its binaries link, with each third-party license's text. The wheels
  are on PyPI (`pip install cudaq-pulse`, with `[cu12]`, `[cu13]` or `[gpu]`
  for GPU simulation); each GitHub release also carries them and the sdist.

### Fixed

- Only the first rolled `range()` loop over a name stayed rolled: every
  later loop over the same name (`for _ in range(n)` twice in a row, or an
  inner loop in each iteration of an unrolled outer one) was unrolled, even
  with `unroll_threshold=0`, because the value the name was left holding
  counted as Python state the body changed. Each such loop now stays
  rolled; the program, its schedule and its simulation are as before.
- A tone that an arm of a measurement-conditioned `if` changed with
  `shift_phase`, `set_phase`, `shift_frequency` or `set_frequency` alone,
  with no drive on it in that arm and no `sync` with the readout line after
  the readout, was scheduled as ready before the measurement: the next drive
  on it started while the readout was still playing (ASAP or ALAP), and ALAP
  could move the readout after that drive. In export and simulation the
  drive used a phase or frequency the measurement had not yet chosen. A
  value an arm of an `if` yields is now ready only once its condition is,
  under every schedule, also in kernels with classical calls. Programs
  without such an arm schedule as before.
- Values no op can take are a `CompilationError` that names the op, the
  value and the kernel line that wrote it, rather than compiling silently
  or failing in an MLIR pass: a NaN or infinite amplitude, sigma, beta,
  phase, frequency or `custom_samples` sample; a sigma that is not
  positive; an amplitude or other float that is not a number, such as
  `None` or a string, even one `float()` would parse (`"0.5"`); and a
  duration outside its cycles. A waveform lasts 1 to 2**53
  cycles, and a wait, a flat top (`gaussian_square` width) or a bound 0 to
  2**53, whether given as an `int`, a time, or an `int` or `float` argument
  the kernel is compiled for. A `range()` loop runs at most 2**63 - 1
  times; a longer one is a `CompilationError` at its line, not an
  `OverflowError`. A controller holds at most
  `Controller.max_instructions` operations (unset: no limit); a loop
  that unrolls past them stops tracing as soon as the program does, with a
  `CompilationError` at the loop's line naming the loop, about how many
  operations it unrolls to and the limit. `simulate(shots_count=...)` and `emulate(shots_count=...)`
  take a positive `int` (`InvalidTypeError` or `InvalidValueError`
  otherwise; `simulate`'s default `None` still samples nothing), and a
  qudit index past a quantum system or register is an `IndexOutOfRangeError`, an
  `IndexError`, that says how many qudits it has. A NaN or infinite float argument is an
  `InvalidValueError` naming the parameter wherever the program is used:
  run, simulated, exported or printed. Finding the line of a value the
  native builder rejects traces the kernel again only up to it, and never
  runs its host code again (Python functions it calls, `custom()`
  envelopes, `print`, `next`, impure functions): when host code comes
  first, the error names that call as the line the value is at or after.

[0.1.0]: https://github.com/NVIDIA/cudaq-pulse/releases/tag/v0.1.0
