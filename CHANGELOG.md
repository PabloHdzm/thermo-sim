# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `benchmarks/column_bench.py`: robustness benchmark of the rigorous column over about 210 generated columns
  (binary, light alkanes, polar mixture, petroleum cuts with side draws), with the success rate of plain Newton, the
  fallback used, other-root detection and the margin to the edge of the basin of convergence (perturbed initial
  estimates). Baseline in `benchmarks/results/baseline.json`; a smoke test runs two cases.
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
- Rigorous column pressure profile: `pressure_drop` is the total drop in bar, distributed linearly
  from the condenser to the reboiler (negative or non-finite values raise `ValueError`).
- `thermo_sim.petroleum`: characterization of a TBP curve into pseudocomponents with published
  correlations (Riazi-Daubert critical properties, Riazi molecular weight, Lee-Kesler acentric
  factor, Kesler-Lee ideal-gas Cp, constant Watson K for the specific gravity) and
  `component_table` to build the component database from them.
- Rigorous column liquid side draws: `side_draws=[(stage, flow in mol/s), ...]` (stages 2 to N - 1, one
  per stage). Each draw has the composition and temperature of its stage, `ColumnResult.L` is the liquid
  that continues down (DWSIM convention), the energy balance includes the draws and
  `ColumnResult.side_streams` holds one `Stream` per draw.
- `ColumnResult.method_used` and `ColumnResult.notes`: the solver now says when plain Newton failed and the
  solution comes from a continuation (in the specifications or in the side-draw flows), or when the
  convergence was accepted at the numerical floor. The continuation also raises a `RuntimeWarning`.
- DWSIM 10.3.0 reference of the same column with kerosene (83.5 mol/s, stage 6) and diesel (90.3 mol/s,
  stage 11) side draws and bottoms of 29.6354 mol/s (temperatures within 0.001 K, flows within 5e-5,
  duties within 4e-5, mole fractions within 3e-4).
- DWSIM 10.3.0 references for the distillate tutorial: nine cuts, feed flash and a 20-stage
  column of those pseudocomponents without side draws (temperatures within 0.01 K, duties within
  1e-5, flows within 5e-5, mole fractions within 2.1e-4), with their tests.

### Changed
- Rigorous column initial estimate (checked against DWSIM profiles of two polar columns, which are roots of the
  same equations): the bubble point of the estimate no longer accepts spurious roots of the saturation solver, there are
  two composition profiles (through the feed composition, and from product to product) tried in sequence, a patient
  Newton pass handles columns that creep towards the solution, and both continuations start from either profile.
  Columns of the benchmark without a solution go from 24 to 3 and those solved from 164 to 184, none lost.
  `stage_temperature` below the lightest boiling point is now a warning (azeotropes), not an error.
- Rigorous column: continuation in the bottoms flow (`method_used = 'bottoms continuation'`, with a `RuntimeWarning`) when
  plain Newton fails with reflux ratio + bottoms flow. A bottoms flow smaller than the heavy cuts of a wide-boiling feed
  (petro-006 with 20 mol/s, six DWSIM pseudocomponents) is out of reach of Newton from the initial estimate, and of the DWSIM
  solver in 200 iterations, while the solution exists and varies smoothly with the split (found from 30 mol/s down to 20).
  The three benchmark columns that had no solution now have one (also with other pairs of specifications: the same
  continuation starts the homotopy), so every generated column has a reference. Solved with the fallbacks: 184 to 187 of 204, none lost.
- Reference data and test for the properties of six DWSIM 10.3.0 petroleum pseudocomponents (feed flash, bubble points and
  liquid and vapor enthalpies at the conditions of a 25-stage column, up to 416 C): they agree within 0.01 %. DWSIM does not
  converge the column itself for any of the specifications tried, so the profiles are not compared.
- `benchmarks/column_bench.py` skips columns that are infeasible by mass balance (vapor feed with (R + 1) D not above the
  vapor fed) and sets one BLAS thread per process.
- Rigorous column robustness, found with the benchmark (24 more of 210 generated columns now have a solution): the
  bubble point of the initial estimate starts from Wilson's K-values and never fails (the general saturation
  solver finds no bubble point for water-rich liquids with PR), the flows of the estimate stay positive (a saturated
  vapor feed left no vapor below the feed), the line search tries a second pass with a damping floor of 0.02 before
  giving up, and a residual below 1e-7 is judged on the best point of the iteration, not on the last one.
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
- The column stall detector waits 40 iterations instead of 15 before giving up (a column of nine
  wide-boiling pseudocomponents plateaus at the start), and a residual below 1e-7 that no longer
  improves is accepted as converged (rounding floor with trace flows of 1e-12 mol/s).

### Planned
- Column: vapor side draws, subcooling, partial condenser, Murphree efficiency, several feeds,
  mass-basis fractions.
- Distillation curves (TBP, D86, D2887, D1160, EFV) and secondary specifications on product
  properties.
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
