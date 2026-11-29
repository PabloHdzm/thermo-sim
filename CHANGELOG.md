# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- Rigorous column specifications: distillate flow, condenser duty, reboiler duty, boil-up ratio
  (vapor of the last stage over the bottoms), mole fraction of a component in the distillate,
  component recovery in the distillate or in the bottoms, and the temperature of any stage. One
  specification per side; invalid combinations raise `ValueError`.
- Eight DWSIM 10.2.12.0 runs with these specifications (`reference_data/dwsim/rigorous_column_*.json`)
  and their tests: temperatures within 5 mK, flows within 1.4e-4, compositions within 1.7e-4,
  duties within 1.1e-4.
- `reference_data/dwsim/pending_cases.json`: thermo-sim predictions for benzene recovery with
  boil-up ratios 2, 2.5 and 3, which DWSIM could not converge.
- Round-trip, guard and robustness tests for every specification type.

### Changed
- The rigorous column limits each Newton step per variable (flow logarithms, temperatures,
  distillate fraction) instead of scaling the whole step by its worst component, with a damping
  floor, non-monotone acceptance and stall detection. Boil-up ratios and recoveries that
  stalled now converge directly in 6 to 14 iterations; a continuation from reflux
  ratio and bottoms flow remains as a fallback.
- Rigorous column speed: each stage evaluates one phase with a single cubic solve and caches
  everything that depends only on temperature (`StageThermo.phase`), the Jacobian re-evaluates
  only the phase whose composition is perturbed, and the initial estimate uses a warm-started
  bubble-point iteration. Results are unchanged (the tutorial case still agrees with DWSIM to the
  same digits); a 30-stage benzene/toluene column drops from about 2 s to 0.3 to 0.5 s.

### Planned
- Column: pressure profile, subcooling, partial condenser, Murphree efficiency, several feeds and
  side draws, mass-basis fractions.
- Inside-Out solver and column internals (height and diameter).
- DWSIM cascade of compressor and cooler blocks to validate the multistage compressor train.

## [0.1.0] - 2026-11-23

First public release.

### Added
- Cubic equations of state (Peng-Robinson, SRK, SRK with Soave's 1972 kappa, RK) with
  interchangeable alpha functions, including PRSV2 as implemented by DWSIM.
- Phase equilibrium: Michelsen stability test, TP, PH, PS and vapor-fraction flashes, bubble and
  dew points, P-T phase envelopes by continuation, gamma-phi liquid model.
- `Stream` with enthalpy, entropy, heat capacity, fugacity coefficients, density, viscosity and
  thermal conductivity, and stream algebra.
- Unit operations: compressor (isentropic and polytropic), compressor train, cooler and heater,
  valve, flash drum, heat exchanger, stoichiometric, equilibrium and Gibbs reactors, recycle
  solver, shortcut column (DSTWU) and rigorous column (MESH, Naphtali-Sandholm).
- `StageThermo`: fast per-stage K values and enthalpies for column solvers.
- Validation against DWSIM 10.2.12.0 and CoolProp, with reference data and provenance in
  `reference_data/dwsim/` and notes in `docs/`.
- Public-hygiene test and continuous integration.