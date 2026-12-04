<!-- Entries in each category are sorted by merge time, with the latest PRs appearing first. -->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on a mixture of [Keep a Changelog] and [Common Changelog].
This project adheres to [Semantic Versioning], with the exception that minor
releases may include breaking changes.

## [Unreleased]

### Added

- enabled testing on Python 3.15 ([#693]) ([**@denialhaag**])

### Changed

- update [munich-quantum-toolkit/workflows] to `v3.0.0` ([#702])
  ([**@denialhaag**])
- require Python 3.11.5 or newer ([#687]) ([**@denialhaag**])
- cached the thread-pool controller in dense matrix exponentials ([#655])
  ([**@Pouri96**])

### Fixed

- fixed asymmetric two-qubit gate application in the MPO equivalence backend
  ([#645]) ([**@Pouri96**])
- fixed layer sampling in runs without observables ([#643]) ([**@Pouri96**])
- fixed gate sites in circuits with several quantum registers or none ([#641])
  ([**@Pouri96**])

### Removed

- remove the attributes for querying the version of the Python package ([#702])
  ([**@denialhaag**])

## [0.7.0] - 2026-10-13

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#070)._

### Added

- hardened validation and release checks, removed legacy fallbacks ([#609])
  ([**@aaronleesander**])
- validated input throughout characterization module ([#606])
  ([**@aaronleesander**])
- added validation checks for Hamiltonian inputs and expectation values ([#603])
  ([**@aaronleesander**])
- strengthened validation of simulation inputs ([#602])
  ([**@aaronleesander**])
- added functionality for full-chain MPO expectation values ([#587])
  ([**@aaronleesander**])
- added stronger tracking and validation of orthogonality center ([#575])
  ([**@aaronleesander**])
- added noisy equivalence checking ([#545])
  ([**@yiranwang-phys**])
- added piecewise time-dependent Hamiltonians that switch on the analog `dt`
  grid ([#541]) ([**@linusschulte**])
- added infrastructure for analog-digital simulation ([#525])
  ([**@linusschulte**])
- added native support for gates acting on three or more qubits in circuit
  simulation, including hardcoded CCX, CCZ, and CSWAP gates ([#524])
  ([**@Pouri96**])
- added custom one-site matrix observables for non-qubit local dimensions,
  including named position observables ([#497]) ([**@linusschulte**])
- added direct MPO Process Tensor construction and temporal entanglement
  ([#508]) ([**@aaronleesander**])

### Changed

- refined the public API and reference documentation ([#634])
  ([**@aaronleesander**])
- updated memory characterization backend ([#598])
  ([**@aaronleesander**])
- raised minimum Qiskit version from 1.1.0 to 2.1.0 ([#597]) ([**@denialhaag**])
- split observables to be separate from quantum gates ([#583])
  ([**@aaronleesander**])
- removed redundant center shifting in long-range TEBD swaps ([#571])
  ([**@Pouri96**])
- shifted the orthogonality center left without flipping the network ([#574])
  ([**@Pouri96**])
- localized long-range MPO gate application ([#564]) ([**@Pouri96**])
- sped up normalization in circuit simulation and fixed TDVP state tracking
  ([#560]) ([**@Pouri96**])
- restored testing on Python 3.13 and 3.14 ([#556]) ([**@denialhaag**])
- dropped support for Python 3.10 ([#556]) ([**@denialhaag**])
- updated BUG to use alternating endpoint root ([#539]) ([**@aaronleesander**])
- tested and documented the multi-qubit local noise rule ([#529])
  ([**@Pouri96**])
- hardened stability of noise model, timestep selection, and RNG ([#527])
  ([**@aaronleesander**])
- State.representation set as sole backend selector ([#519])
  ([**@aaronleesander**])
- added QR canonicalization before compression sweep for stability ([#518])
  ([**@aaronleesander**])
- combined WeakSimParams and StrongSimParams into DigitalSimParams ([#516])
  ([**@aaronleesander**])

### Removed

- removed support for generating LaTeX documentation ([#514])
  ([**@denialhaag**])

### Fixed

- avoided process startup for single-worker simulations ([#624])
  ([**@aaronleesander**])
- cleaned up tests and fixed MCWF RNG continuity ([#623])
  ([**@aaronleesander**])
- fixed shot readout progress bar suppression ([#622])
  ([**@aaronleesander**])
- fixed noise characterization iteration limits and initial loss ([#621])
  ([**@aaronleesander**])
- fixed Schmidt spectrum simulation results ([#620])
  ([**@aaronleesander**])
- stabilized direct process tensor characterization ([#601])
  ([**@aaronleesander**])
- fixed inconsistent physical-site ordering across state and Hamiltonian
  representations, analog local observables and jump operators, and
  memory-characterization backends ([#600]) ([**@aaronleesander**])
- fixed small-angle cutoff in MPO rotation gates ([#569]) ([**@Pouri96**])
- fixed gauge-dependent entanglement entropy and Schmidt spectrum observables
  ([#561]) ([**@Pouri96**])
- stabilize digital TDVP by pruning null bond directions ([#567])
  ([**@aaronleesander**])
- fixed MPS norm definition and construction of arbitrary basis state ([#553])
  ([**@Pouri96**])
- fixed single-site MPO addition ([#541]) ([**@linusschulte**])
- fixed descending-site two-qubit gate application in the dense equivalence
  backend ([#528]) ([**@Pouri96**])
- fixed the CZ and CPhase generators used on the TDVP gate application path
  ([#526]) ([**@Pouri96**])
- fixed TJM jump selection to align processes with site-sweep probabilities
  ([#506]) ([**@Pouri96**])

## [0.6.0] - 2026-07-06

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#060)._

### Added

- added analytical noise characterization module and digital twin pipeline
  ([#288]) ([**@aleramos119**], [**@aaronleesander**])
- added memory characterization module for analyzing non-Markovian processes
  ([#482]) ([**@aaronleesander**])
- added an MPO constructor for static one- and two-ion trapped-ion Hamiltonians
  in the position basis ([#476]) ([**@linusschulte**])
- added orthogonality center tracking ([#477]) ([**@aaronleesander**])
- extended get_state functionality to Lindblad ([#475]) ([**@aaronleesander**])
- extended EquivalenceChecker output to include entropy and the resulting diff
  data structure ([#364]) ([**@yiranwang-phys**])
- OpenQASM2 and 3 files can now be read directly by the Simulator and
  EquivalenceChecker ([#464]) ([**@Marerido**])
- improved Qiskit gate compatibility with matrix fallback ([#464])
  ([**@aaronleesander**])
- added MPO zip-up as default long-range gate application method ([#449])
  ([**@aaronleesander**])
- parallelized MPO equivalence checker ([#448]) ([**@aaronleesander**])
- added tebd/hybrid/tdvp options for circuit simulation ([#441])
  ([**@aaronleesander**])
- added Krylov tolerance as high-level parameter ([#439])
  ([**@aaronleesander**])
- added accuracy presets to simulation parameters ([#438])
  ([**@aaronleesander**])
- added [`Simulator`](src/mqt/yaqs/simulator.py) class that owns execution-side
  configuration and dispatches to all simulation backends, and a
  [`Result`](src/mqt/yaqs/core/data_structures/result.py) dataclass returned by
  `Simulator.run` ([#430]) ([**@aaronleesander**])
- added linalg submodule to open a new path for optimizations and stop BLAS
  thread oversubscription for stability ([#429]) ([**@aaronleesander**])
- added high-level State and Hamiltonian classes at user-facing level ([#426])
  ([**@aaronleesander**])
- added Fermionic and Jordan-Wigner MPO encodings of 1D Fermi-Hubbard model
  ([#220]) ([**@thilomueller**])
- added deterministic ensemble evolution with optional autocorrelator and
  two-time correlator outputs, including periodic-wrap two-site observable
  support on `(L-1, 0)` ([#409]) ([**@Gauthameshwar**])

### Changed

- added trapped-ion position-grid guide and `hamiltonians` factory section
  ([#476]) ([**@linusschulte**])
- simplified user-facing top-level imports ([#467]) ([**@aaronleesander**])
- updated documentation structure and content ([#465]) ([**@aaronleesander**])
- changed analog simulation default mode to 2TDVP ([#458])
  ([**@aaronleesander**])
- overhauled TDVP backend ([#457]) ([**@aaronleesander**])
- changed default to TEBD in digital circuit simulation ([#445])
  ([**@aaronleesander**])
- refactored public API to use Simulator, Result, and EquivalenceChecker classes
  ([#430]) ([**@aaronleesander**])
- sped up and stabilized test suite ([#428]) ([**@aaronleesander**])
- changed [`simulator.run`](src/mqt/yaqs/simulator.py) to accept
  `State | list[State]` and `Hamiltonian` for analog simulations instead of
  `MPS` / `MPO` ([#422]) ([**@aaronleesander**])
- changed solver to representation and updated noise-free simulation paths
  ([#422]) ([**@aaronleesander**])

### Removed

- removed the free `mqt.yaqs.simulator.run` function; call sites must migrate to
  `Simulator(...).run(...)` ([#430]) ([**@aaronleesander**])
- removed `show_progress` and (unused) `num_threads` keyword arguments from
  `AnalogSimParams`, `StrongSimParams`, and `WeakSimParams`; pass
  `show_progress` to `Simulator` instead ([#430]) ([**@aaronleesander**])

### Fixed

- fixed mcwf/lindblad ordering not matching tjm ([#481]) ([**@aaronleesander**])
- added regression tests for tjm and mcwf jump probabilities ([#479])
  ([**@aaronleesander**])
- fixed NoiseModel factor order when two-site indices are normalized ([#396])
  ([**@aleramos119**])
- refactored observable handling in simulator to preserve user order ([#447])
  ([**@aaronleesander**])
- added tests to ensure qubit ordering matches Qiskit ([#446])
  ([**@aaronleesander**])
- minor cleanup ([#420]) ([**@aaronleesander**])

## [0.5.0] - 2026-05-12

### Added

- added `MPS(..., state="haar-random")` initializer using Haar-random isometries
  with optional bond-dimension cap via `pad` ([#400]) ([**@Gauthameshwar**])
- added process tomography for non-Markovian noise ([#344])
  ([**@aaronleesander**])
- added ability to measure in X or Y basis ([#339]) ([**@aaronleesander**])
- added Arnoldi iteration as alternative to Lanczos method ([#338])
  ([**@aaronleesander**])
- added Monte Carlo Wavefunction solver ([#333]) ([**@aaronleesander**])
- added MPO.from_matrix() method ([#331]) ([**@lucello**])
- added Lindblad solver for small systems ([#330]) ([**@aaronleesander**])
- Noise model strengths can now be sampled from a normal distribution ([#329])
  ([**@aaronleesander**])

### Changed

- changed Lindblad and MCWF solvers to use sparse implementation ([#338])
  ([**@aaronleesander**])

### Fixed

- fixed numba attempting to parallelize in already parallelized processes
  ([#337]) ([**@aaronleesander**])
- fixed potential memory leak in parallelization ([#336])
  ([**@aaronleesander**])

## [0.4.0] - 2026-02-05

### Added

- added ability to schedule jumps ([#319]) ([**@aaronleesander**])
- added Bose-Hubbard Hamiltonian option ([#309]) ([**@lucello**])
- added multi-threading setting for noise-free ones ([#316])
  ([**@aaronleesander**])
- Minor improvements to TDVP performance ([#311]) ([**@aaronleesander**])
- Improve Lanczos iteration and use numba for significant speedup ([#310])
  ([**@aaronleesander**])

### Changed

- Change Pauli summation to use finite state machine construction ([#308])
  ([**@aaronleesander**])
- Replace `mypy` with `ty` ([#304]) ([**@denialhaag**])

### Removed

- Stop testing on x86 macOS systems ([#310]) ([**@aaronleesander**])

## [0.3.3] - 2026-01-12

### Added

- updated bib and readme with Nature Communications publication ([#298])
  ([**@aaronleesander**])
- updates MPO class to allow construction of arbitrary Pauli Hamiltonians
  ([#216]) ([**@aaronleesander**, **@thilomueller**])
- added faster paths for TDVP dense effective Hamiltonian ([#280])
  ([**@aaronleesander**])
- added more stable and faster SVD and QR implementation ([#278])
  ([**@aaronleesander**])
- TDVP now utilizes a dense Hamiltonian for small tensor sizes (adjusted by
  global variable DENSE_THRESHOLD) ([#261]) ([**@aaronleesander**])
- Updated readability of TDVP subfunctions and Lanczos method ([#261])
  ([**@aaronleesander**])

### Fixed

- Fixed bug where two-site dissipative processes were computed in loop ([#290])
  ([**@aaronleesander**])
- Fixed a truncation bug in TDVP sometimes leading to over-truncation ([#274])
  ([**@aaronleesander**])
- Updated Lanczos method's vdot order to match mathematical expectations
  ([#261]) ([**@aaronleesander**])

## [0.3.2] - 2025-10-16

_If you are upgrading: please see [`UPGRADING.md`](UPGRADING.md#032)._

### Added

- Make it possible to return final state without setting dummy observables
  ([#214]) ([**@aaronleesander**])
- Enable testing on Python 3.14 ([#212]) ([**@denialhaag**])

### Removed

- Drop support for Python 3.9 ([#180]) ([**@denialhaag**])

### Fixed

- Fix project bar of simulator ([#213]) ([**@aaronleesander**])

## [0.3.1] - 2025-08-29

_📚 Refer to the
[GitHub Release Notes](https://github.com/munich-quantum-toolkit/yaqs/releases)
for previous changelogs._

<!-- Version links -->

[Unreleased]: https://github.com/munich-quantum-toolkit/yaqs/compare/v0.7.0...HEAD
[0.7.0]: https://github.com/munich-quantum-toolkit/yaqs/releases/tag/v0.7.0
[0.6.0]: https://github.com/munich-quantum-toolkit/yaqs/releases/tag/v0.6.0
[0.5.0]: https://github.com/munich-quantum-toolkit/yaqs/releases/tag/v0.5.0
[0.4.0]: https://github.com/munich-quantum-toolkit/yaqs/releases/tag/v0.4.0
[0.3.3]: https://github.com/munich-quantum-toolkit/yaqs/releases/tag/v0.3.3
[0.3.2]: https://github.com/munich-quantum-toolkit/yaqs/releases/tag/v0.3.2
[0.3.1]: https://github.com/munich-quantum-toolkit/yaqs/releases/tag/v0.3.1

<!-- PR links (sorted by PR number in descending order) -->

[#702]: https://github.com/munich-quantum-toolkit/yaqs/pull/702
[#693]: https://github.com/munich-quantum-toolkit/yaqs/pull/693
[#687]: https://github.com/munich-quantum-toolkit/yaqs/pull/687
[#655]: https://github.com/munich-quantum-toolkit/yaqs/pull/655
[#645]: https://github.com/munich-quantum-toolkit/yaqs/pull/645
[#643]: https://github.com/munich-quantum-toolkit/yaqs/pull/643
[#641]: https://github.com/munich-quantum-toolkit/yaqs/pull/641
[#634]: https://github.com/munich-quantum-toolkit/yaqs/pull/634
[#624]: https://github.com/munich-quantum-toolkit/yaqs/pull/624
[#623]: https://github.com/munich-quantum-toolkit/yaqs/pull/623
[#622]: https://github.com/munich-quantum-toolkit/yaqs/pull/622
[#621]: https://github.com/munich-quantum-toolkit/yaqs/pull/621
[#620]: https://github.com/munich-quantum-toolkit/yaqs/pull/620
[#609]: https://github.com/munich-quantum-toolkit/yaqs/pull/609
[#606]: https://github.com/munich-quantum-toolkit/yaqs/pull/606
[#603]: https://github.com/munich-quantum-toolkit/yaqs/pull/603
[#602]: https://github.com/munich-quantum-toolkit/yaqs/pull/602
[#601]: https://github.com/munich-quantum-toolkit/yaqs/pull/601
[#600]: https://github.com/munich-quantum-toolkit/yaqs/pull/600
[#598]: https://github.com/munich-quantum-toolkit/yaqs/pull/598
[#597]: https://github.com/munich-quantum-toolkit/yaqs/pull/597
[#587]: https://github.com/munich-quantum-toolkit/yaqs/pull/587
[#583]: https://github.com/munich-quantum-toolkit/yaqs/pull/583
[#575]: https://github.com/munich-quantum-toolkit/yaqs/pull/575
[#574]: https://github.com/munich-quantum-toolkit/yaqs/pull/574
[#571]: https://github.com/munich-quantum-toolkit/yaqs/pull/571
[#569]: https://github.com/munich-quantum-toolkit/yaqs/pull/569
[#567]: https://github.com/munich-quantum-toolkit/yaqs/pull/567
[#564]: https://github.com/munich-quantum-toolkit/yaqs/pull/564
[#561]: https://github.com/munich-quantum-toolkit/yaqs/pull/561
[#560]: https://github.com/munich-quantum-toolkit/yaqs/pull/560
[#556]: https://github.com/munich-quantum-toolkit/yaqs/pull/556
[#553]: https://github.com/munich-quantum-toolkit/yaqs/pull/553
[#545]: https://github.com/munich-quantum-toolkit/yaqs/pull/545
[#541]: https://github.com/munich-quantum-toolkit/yaqs/pull/541
[#539]: https://github.com/munich-quantum-toolkit/yaqs/pull/539
[#529]: https://github.com/munich-quantum-toolkit/yaqs/pull/529
[#528]: https://github.com/munich-quantum-toolkit/yaqs/pull/528
[#527]: https://github.com/munich-quantum-toolkit/yaqs/pull/527
[#526]: https://github.com/munich-quantum-toolkit/yaqs/pull/526
[#525]: https://github.com/munich-quantum-toolkit/yaqs/pull/525
[#524]: https://github.com/munich-quantum-toolkit/yaqs/pull/524
[#519]: https://github.com/munich-quantum-toolkit/yaqs/pull/519
[#518]: https://github.com/munich-quantum-toolkit/yaqs/pull/518
[#516]: https://github.com/munich-quantum-toolkit/yaqs/pull/516
[#514]: https://github.com/munich-quantum-toolkit/yaqs/pull/514
[#508]: https://github.com/munich-quantum-toolkit/yaqs/pull/508
[#506]: https://github.com/munich-quantum-toolkit/yaqs/pull/506
[#497]: https://github.com/munich-quantum-toolkit/yaqs/pull/497
[#482]: https://github.com/munich-quantum-toolkit/yaqs/pull/482
[#481]: https://github.com/munich-quantum-toolkit/yaqs/pull/481
[#479]: https://github.com/munich-quantum-toolkit/yaqs/pull/479
[#477]: https://github.com/munich-quantum-toolkit/yaqs/pull/477
[#476]: https://github.com/munich-quantum-toolkit/yaqs/pull/476
[#475]: https://github.com/munich-quantum-toolkit/yaqs/pull/475
[#467]: https://github.com/munich-quantum-toolkit/yaqs/pull/467
[#465]: https://github.com/munich-quantum-toolkit/yaqs/pull/465
[#464]: https://github.com/munich-quantum-toolkit/yaqs/pull/464
[#458]: https://github.com/munich-quantum-toolkit/yaqs/pull/458
[#457]: https://github.com/munich-quantum-toolkit/yaqs/pull/457
[#449]: https://github.com/munich-quantum-toolkit/yaqs/pull/449
[#448]: https://github.com/munich-quantum-toolkit/yaqs/pull/448
[#447]: https://github.com/munich-quantum-toolkit/yaqs/pull/447
[#446]: https://github.com/munich-quantum-toolkit/yaqs/pull/446
[#445]: https://github.com/munich-quantum-toolkit/yaqs/pull/445
[#441]: https://github.com/munich-quantum-toolkit/yaqs/pull/441
[#439]: https://github.com/munich-quantum-toolkit/yaqs/pull/439
[#438]: https://github.com/munich-quantum-toolkit/yaqs/pull/438
[#430]: https://github.com/munich-quantum-toolkit/yaqs/pull/430
[#429]: https://github.com/munich-quantum-toolkit/yaqs/pull/429
[#428]: https://github.com/munich-quantum-toolkit/yaqs/pull/428
[#426]: https://github.com/munich-quantum-toolkit/yaqs/pull/426
[#422]: https://github.com/munich-quantum-toolkit/yaqs/pull/422
[#420]: https://github.com/munich-quantum-toolkit/yaqs/pull/420
[#409]: https://github.com/munich-quantum-toolkit/yaqs/pull/409
[#400]: https://github.com/munich-quantum-toolkit/yaqs/pull/400
[#396]: https://github.com/munich-quantum-toolkit/yaqs/pull/396
[#364]: https://github.com/munich-quantum-toolkit/yaqs/pull/364
[#344]: https://github.com/munich-quantum-toolkit/yaqs/pull/344
[#339]: https://github.com/munich-quantum-toolkit/yaqs/pull/339
[#338]: https://github.com/munich-quantum-toolkit/yaqs/pull/338
[#337]: https://github.com/munich-quantum-toolkit/yaqs/pull/337
[#336]: https://github.com/munich-quantum-toolkit/yaqs/pull/336
[#333]: https://github.com/munich-quantum-toolkit/yaqs/pull/333
[#331]: https://github.com/munich-quantum-toolkit/yaqs/pull/331
[#330]: https://github.com/munich-quantum-toolkit/yaqs/pull/330
[#329]: https://github.com/munich-quantum-toolkit/yaqs/pull/329
[#319]: https://github.com/munich-quantum-toolkit/yaqs/pull/319
[#316]: https://github.com/munich-quantum-toolkit/yaqs/pull/316
[#311]: https://github.com/munich-quantum-toolkit/yaqs/pull/311
[#310]: https://github.com/munich-quantum-toolkit/yaqs/pull/310
[#309]: https://github.com/munich-quantum-toolkit/yaqs/pull/309
[#308]: https://github.com/munich-quantum-toolkit/yaqs/pull/308
[#304]: https://github.com/munich-quantum-toolkit/yaqs/pull/304
[#298]: https://github.com/munich-quantum-toolkit/yaqs/pull/298
[#290]: https://github.com/munich-quantum-toolkit/yaqs/pull/290
[#288]: https://github.com/munich-quantum-toolkit/yaqs/pull/288
[#280]: https://github.com/munich-quantum-toolkit/yaqs/pull/280
[#278]: https://github.com/munich-quantum-toolkit/yaqs/pull/278
[#274]: https://github.com/munich-quantum-toolkit/yaqs/pull/274
[#261]: https://github.com/munich-quantum-toolkit/yaqs/pull/261
[#220]: https://github.com/munich-quantum-toolkit/yaqs/pull/220
[#216]: https://github.com/munich-quantum-toolkit/yaqs/pull/216
[#214]: https://github.com/munich-quantum-toolkit/yaqs/pull/214
[#213]: https://github.com/munich-quantum-toolkit/yaqs/pull/213
[#212]: https://github.com/munich-quantum-toolkit/yaqs/pull/212
[#180]: https://github.com/munich-quantum-toolkit/yaqs/pull/180

<!-- Contributor -->

[**@aaronleesander**]: https://github.com/aaronleesander
[**@denialhaag**]: https://github.com/denialhaag
[**@Gauthameshwar**]: https://github.com/Gauthameshwar
[**@thilomueller**]: https://github.com/thilomueller
[**@lucello**]: https://github.com/lucello
[**@Marerido**]: https://github.com/Marerido
[**@yiranwang-phys**]: https://github.com/yiranwang-phys
[**@aleramos119**]: https://github.com/aleramos119
[**@linusschulte**]: https://github.com/linusschulte
[**@Pouri96**]: https://github.com/Pouri96

<!-- General links -->

[Keep a Changelog]: https://keepachangelog.com/en/1.1.0/
[Common Changelog]: https://common-changelog.org
[Semantic Versioning]: https://semver.org/spec/v2.0.0.html
[munich-quantum-toolkit/workflows]: https://github.com/munich-quantum-toolkit/workflows
