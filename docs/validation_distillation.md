# Validation of distillation columns

This document records how the shortcut column (`DSTWU`, `ShortcutColumn`) and the rigorous
column (`RigorousColumn`, Naphtali-Sandholm) of `thermo-sim` were compared with DWSIM 10.2.12.0
on the benzene/toluene system, what agrees, what does not and why. Every number is checked by
a test (section 9).

> **Scope.** One binary (benzene/toluene) with Peng-Robinson and DWSIM's constants, at 1 atm and
> at 2 bar. The shortcut column is compared in nine configurations (feed state, composition,
> reflux, pressure, condenser type). The rigorous column is compared on the DWSIM tutorial
> (30 stages, total condenser), on eight further DWSIM runs with other specification types
> (section 5) and, for robustness only, on variants with no DWSIM data.
> Height and diameter of the rigorous column are not computed yet; they will come with column
> internals. Agreement with DWSIM validates this implementation, not accuracy against
> experiment.

## 1. Shortcut column (DSTWU)

DWSIM's Shortcut Column was run behind a heater that sets the feed condition: 100 mol/s of
benzene/toluene at 300 K, heated to 370 K, total condenser, reflux ratio 3, 5 % of the light
key in the bottoms and 5 % of the heavy key in the distillate, 1.01325 bar.

The algorithm was recovered from DWSIM's numbers and then reproduced:

* **One relative volatility, taken at the feed state.** DWSIM evaluates `alpha = K_LK / K_HK`
  once, at 370 K and 1.01325 bar, and uses it in both Fenske (minimum stages 6.76391) and
  Underwood (theta 1.61215, minimum reflux 1.84130). The mean of the values at the top and
  bottom would give 6.7007 and 1.8225, which the tests show are not DWSIM's numbers.
* **For a single-phase feed**, the K values use the stability trial phase: `K = phi_L(x*) /
  phi_V(z)` for a vapor feed, with `x*` the incipient liquid (the fugacity coefficients are in
  DWSIM's stream table), and `phi_L(z) / phi_V(y*)` for a liquid feed.
* **Gilliland in the Eduljee form**, `Y = 0.75 (1 - X^0.5668)`, gives 11.49027 stages (DWSIM
  11.4903). The Molokanov form would give 11.699.
* **Feed stage** is `N n_S / (n_R + n_S)`, with `n_R` and `n_S` the Fenske minimum stages of the
  rectifying and stripping sections using the same alpha. Kirkbride is 8 % off for the 70/30
  feed and 15 % off for the 90/10 feed.

| Case | Compared | Tolerance |
|---|---|---|
| 50/50, two-phase feed (tutorial case) | minimum reflux, minimum stages | 1e-4 absolute |
| | stages, feed stage | 1e-3 |
| | internal flows (rectifying) | 1e-9 mol/s |
| | internal flows (stripping) | 5e-3 mol/s |
| | condenser duty, reboiler duty | 1e-4, 3e-4 relative |
| | product temperatures | 0.01 K |
| 70/30 and 90/10 as 100 % vapor at 370 K | all of the above | 5e-4 relative; duties 2e-4 and 3e-4 |
| 90/10 as subcooled liquid at 300 K (no heater) | minimum reflux (negative: q = 1) | 2e-4 |
| | stages, flows, duties | as above, reboiler 1e-3 |
| Reflux ratio 2 and 10 | stages and feed stage | 5e-5 relative |
| Column pressure 2 bar, and 1.01325 bar top with 1.2 bar bottom | all of the above | as the base case |
| Partial condenser (vapor distillate) | stages, flows, duties, distillate temperature | as the base case |

Further behavior, checked against DWSIM or against the definitions:

* A reflux ratio below the minimum is refused (DWSIM raises an error at R = 1.5 for a minimum of
  1.8413), and so is a condenser pressure above the reboiler pressure.
* The Underwood equations and the Fenske equation hold for the solution; the mass and energy
  balances close; the flows follow from `q`; the recovery specification is equivalent to the
  composition one; giving the number of stages returns the reflux ratio, and the reflux can be
  given as a multiple of the minimum.
* **Height.** DWSIM's single reported estimate is reproduced by `0.5 (N + 2)` m for a 0.5 m
  tray spacing (the tutorial case and the reflux 2 and 10 cases, to 1e-4). It is a hypothesis
  fitted to those points. The estimated diameter is not compared.
* Options that DWSIM does not have (Winn alpha, averaged alpha, Molokanov, number of stages as
  input, several components) are tested for internal consistency, not for agreement with a
  simulator.

## 2. Rigorous column: model

`RigorousColumn` solves the full MESH equations with the Naphtali-Sandholm method: component
balances, phase equilibrium, summation of fractions and energy balances on every stage.

* **Unknowns** per stage: the logarithms of the component flows of the liquid and of the vapor,
  and the temperature. The condenser uses the logarithm of the total condensate, the fractions
  of the incipient vapor and the temperature.
* **Equations**: component balances; equilibrium in logarithmic form, `ln(y/x) = ln K` with
  `K = phi_L(x) / phi_V(y)` from the equation of state; energy balances. The reboiler replaces
  its energy balance with its specification; a duty that is not specified is an output of the
  energy balance of its stage.
* **Specifications**: one per side. The distillate fraction `phi` of the condensate is one extra
  unknown and the condenser-side specification one extra equation (reflux ratio:
  `phi - 1/(1+R)`; distillate flow, duty, mole fraction, recovery, temperature are the
  corresponding residuals), which borders the banded Jacobian; the reboiler-side specification
  replaces the energy row of the last stage. A temperature specification is linear in the stage
  temperature, so its Jacobian row is exact. See section 5.
* **Newton method** with a backtracking line search on the 2-norm of the residual. The step is
  limited **per variable** (logarithms of flows within +-3, temperatures within +-15 K, the
  distillate fraction within (0, 1) and +-0.25) instead of scaling the whole step by its worst
  component: a trace flow that asks for a change of hundreds in its logarithm used to shrink the
  step of the other 150 variables to 1e-3 and stall the iteration (boil-up ratios above 2.33,
  recoveries, mole fractions). The line search stops at a damping floor of 0.25 of the limited
  step, as recommended for this method, and then accepts the step unless the residual would
  grow by more than a factor of 100 (non-monotone); the best point is kept and the iteration
  stops after 15 iterations without improvement. The Jacobian is built by finite differences with
  stage coloring: stage `j` couples only to `j-1`, `j` and `j+1`, so the cost of a Jacobian does
  not grow with the number of stages. Energy and flow scales are chosen so that all residuals
  are of order one.
* **Fallback**: if plain Newton fails, a continuation solves reflux ratio and bottoms flow
  first (for a boil-up ratio, with the constant-molar-overflow estimate of the split) and moves
  the two specifications to their values with an adaptive step, a loose tolerance (1e-6) on the
  intermediate steps and the requested one on the last. With per-variable limits the fallback
  is rarely needed.
* **Initial estimate**: a sharp split by volatility at the feed, linear interpolation of
  `ln x` between top and bottom compositions, bubble-point temperature per stage, constant
  molar overflow.
* **`StageThermo`** evaluates K values and phase enthalpies for a stage directly from the
  equation of state, without building a `Stream`. It is identical to `Stream` to 1e-12 in
  enthalpy and about 1 ms per evaluation against tens of ms for a `Stream`.
* **Supported now**: the specifications of section 5, total condenser, uniform pressure,
  efficiency 1. Anything else raises `NotImplementedError` (see section 8).

Because the converged MESH equations have the same solution whichever algorithm solves them
(DWSIM offers Wang-Henke, Naphtali-Sandholm and Inside-Out, with a tolerance of 1e-5), the
validation compares profiles and not iteration paths. The DWSIM "Iterations Taken: 0" entry is
meaningless for this case and is not compared.

## 3. Rigorous column: DWSIM conventions found

* Stage 1 is the condenser and stage N the reboiler, and N = 30 counts both.
* The feed enters stage 15 as a whole, liquid and vapor together (the stage balance of 351.732
  mol/s closes on both sides).
* The reported liquid flow `L` is the liquid leaving the stage (for stage 1, the reflux of 150
  mol/s; the distillate leaves separately) and `V` the vapor leaving it (zero for a total
  condenser).
* DWSIM prints the reboiler duty as a negative number (heat added); thermo-sim reports both
  duties as positive magnitudes.
* The tutorial feed at 370 K is two-phase (vapor fraction 0.721625) although the tutorial text
  calls it saturated liquid, and the comparison uses the real state.

## 4. Rigorous column: results

DWSIM tutorial: benzene/toluene, 100 mol/s at 370 K, 30 stages, feed at stage 15, total
condenser, reflux ratio 3, bottoms 50 mol/s, 1.01325 bar, Peng-Robinson with DWSIM's
constants.

| Quantity | Difference | Test tolerance |
|---|---:|---:|
| Stage temperatures | 0.0012 K | 0.004 K |
| Liquid and vapor flows | 7e-5 relative | 3e-4 |
| Compositions x and y | 4.5e-5 absolute | 2e-4 |
| Composition of the minority component | 4e-4 relative | 2e-3 |
| Condenser duty | +0.0055 % | 2e-4 relative |
| Reboiler duty | -0.0017 % | 2e-4 relative |
| Product temperatures | below 0.004 K | 0.004 K |
| Product densities | | 2e-4 relative |
| Preheated feed, vapor fraction | | 1e-4 |
| Preheated feed, y/x | | 1e-5 |

The solver needs 6 Newton iterations. Independently of DWSIM, the solution closes its own
equations: component and stage balances, equilibrium, sum of fractions and the overall energy
balance (below 1e-5 kW); the condenser liquid is at its bubble point; temperature decreases
monotonically from reboiler to condenser; and a higher reflux gives a purer distillate with
higher duties.

### What the remaining difference is

The residual difference to DWSIM is the ideal-gas heat capacity. DWSIM uses
`A + exp(B/T + C + D T + E T^2)`, the library a polynomial fitted to CoolProp. Applying DWSIM's
polynomial through a diagnostic hook (`h_ig_correction`, to the enthalpy of every stage and of
the feed, which must be corrected consistently) improves every figure by a factor of 2 to 10:

| Quantity | Plain | With DWSIM Cp |
|---|---:|---:|
| Temperatures | 0.0012 K | 0.0005 K |
| Flows | 7e-5 | 9e-6 |
| Compositions | 4.5e-5 | 4e-6 |

That is down to the digits DWSIM prints. What remains in the minority component
(3e-4 relative) is DWSIM's own tolerance and the sharp split of the initial estimate. The hook
is a diagnostic, not a model option: the effect of the Cp polynomial on a column is about
0.007 %, so no override is needed. (An earlier estimate of 0.1 to 0.3 % was conservative.)

### Robustness

Without DWSIM data, six variants converge and keep every balance: other feed states (liquid and
vapor), feed stages, reflux ratios and column sizes. In a wider run, 36 random variants of these
converged.

## 5. Rigorous column: other specifications

DWSIM does not accept two specifications on the same side of the column (reflux ratio with
distillate flow, for example). Each run below gives one specification on each side, on the same
feed (100 mol/s at 370 K), 30 stages, feed stage 15, 1.01325 bar, Peng-Robinson with DWSIM's
constants. The reference profiles are stored in `reference_data/dwsim/`.

| Specifications | DWSIM result | thermo-sim | Iterations |
|---|---|---|---:|
| R = 3, Qr = 3500 kW | Qc 5783.13 kW, D 47.6989 | Qc +6.8e-5, D +0.0002 | 11 |
| R = 3, boil-up 2.5 | Qc 6304.57, Qr 4025.78, D 51.648 | Qc +7.6e-5, Qr +2.6e-5, D +0.0013 | 10 |
| R = 3, boil-up 3 | Qc 6786.35, Qr 4500.25, D 54.957 | Qc +6.2e-5, Qr +1.9e-5, D +0.0014 | 12 |
| D = 45, boil-up 2.5 | Qc 6879.38, Qr 4587.81, reflux 181.967 | Qc +3.2e-5, Qr -1.3e-5, reflux -0.0056 | 7 |
| x(benzene, distillate) = 0.98, B = 50 | R 2.2054, Qc 4878.61, Qr 2597.65 | R 2.2053, Qc +1.5e-5, Qr -1.1e-4 | 10 |
| R = 3, toluene recovery in bottoms 0.95 | D 52.4919, Qc 6427.95, Qr 4147.25 | D +6e-6, Qc +4.0e-5, Qr -2.5e-5 | 11 |
| T(condenser) = 353.5 K, B = 50 | R 2.1114, Qc 4748.5, Qr 2463.67 | R 2.1113, Qc +1.6e-5, Qr -1.0e-4 | 9 |
| T(reboiler) = 382.5 K, R = 3 | B 51.4626, Qc 5884.85, Qr 3604.55 | B 51.4626, Qc +5.4e-5, Qr -1.1e-5 | 10 |

Profile differences over the 30 stages (largest in each run): temperature 0.8 to 4.7 mK, liquid
and vapor flows 5e-5 to 1.4e-4 relative, compositions 1.2e-5 to 1.7e-4 absolute. They are of the
same size as in the tutorial and have the same origin (section 4). The test tolerances are
5 to 10 mK, 3e-4 to 4e-4, 1e-4 to 5e-4 and 2e-4 to 3e-4 for the duties.

Definitions found by these runs:

* **Boil-up ratio** is the vapor leaving the last stage over the bottoms flow (`V_N / B`):
  120.88 / 48.352 = 2.5000 and 135.128 / 45.0428 = 3.0000 in the DWSIM profiles.
* **Mole fraction** (`distillate_fraction`) is the mole fraction of the component in the
  distillate stream, on the basis chosen in the DWSIM specification (a mole basis here). A mass
  basis is not implemented and raises `NotImplementedError`.
* **Recovery** is the flow of the component in the product over its flow in the feed (47.5 of
  50 mol/s of toluene in the bottoms for 0.95).
* **Stage temperature**: DWSIM only offers the condenser and the reboiler. thermo-sim accepts
  any stage; a tray takes the side that is left free. Values outside the pure-component boiling
  points at the column pressure are rejected, and values within 0.05 K of one of them warn,
  because the temperature hardly changes with composition there.
* The vapor composition table of the DWSIM report repeats the liquid one in the recovery run,
  so only liquid compositions are used there. The duty sign convention is the one of section 3.

The solver reaches these cases directly (6 to 14 iterations, about 2 s). Before the step
limits were applied per variable, a boil-up ratio above 2.33 needed 114 iterations through the
continuation, and a boil-up ratio of 3 or a recovery did not converge, although DWSIM did solve
them. Boil-up ratio 3 is now a test, and the benzene recovery with boil-up ratios 2, 2.5 and 3,
which DWSIM could not converge, is solved too (`reference_data/dwsim/pending_cases.json` stores
the predictions for a comparison with another solver).

Combinations that are rejected: distillate flow with bottoms flow, condenser duty with reboiler
duty, two specifications on one side, a fraction or recovery that the other specification makes
unreachable (a fraction above `F z / D`, for example), and a temperature outside the boiling
range. Round trips (imposing a duty, boil-up ratio, recovery or distillate flow computed from
the tutorial solution) recover the tutorial profile to 1e-4 K.

## 6. Reading the results

* **The equations agree.** The temperature profile to 1 mK, flows and compositions to 1e-4 and
  the duties to a few parts in 1e4, with 30 stages of two components, validates the K values,
  the enthalpies, the stage assembly and the Naphtali-Sandholm solver together.
* **The shortcut column reproduces DWSIM's algorithm, not only its results.** The choices
  (alpha at the feed state, trial phase for single-phase feeds, Eduljee form, feed stage rule)
  were recovered from the numbers and each one is tested against the alternative that does
  not reproduce them.
* **Differences are the ideal-gas Cp** in both columns (section 4), and the DWSIM printing
  digits. None of the differences is unexplained.

## 7. Known differences and open points

* DWSIM's feed-stage rule and height estimate for the shortcut column are recovered
  hypotheses, fitted to several points.
* The rigorous column has a total condenser only. The partial condenser of the shortcut column
  is validated; the rigorous one is not implemented yet.
* The benzene recovery with a boil-up ratio (the only DWSIM runs that did not converge) has
  thermo-sim predictions but no reference yet.
* A specification that the column cannot reach with the other one (a stage temperature above
  what the bottoms purity allows, for example) is detected only as non-convergence.

## 8. Limitations and next steps

The rigorous column supports the specifications of section 5, a total condenser, uniform
pressure and efficiency 1. Next, with DWSIM runs for each:

1. Fractions on a mass basis, and the recovery and fraction of a component in the other
   product.
2. Pressure profile, subcooling, partial condenser.
3. Murphree efficiency.
4. Several components, several feeds and side draws.
5. An Inside-Out solver, then column internals (height and diameter).

Rate-based models, secondary specifications, absorber modes and dynamics are out of scope.

## 9. Reproducing

```bash
pip install -e ".[dev]"
pytest tests/test_dstwu.py tests/test_column.py -v
```

Reference data and provenance:
[`reference_data/dwsim/dstwu_benzene_toluene.json`](../reference_data/dwsim/dstwu_benzene_toluene.json)
and
[`reference_data/dwsim/rigorous_column_benzene_toluene.json`](../reference_data/dwsim/rigorous_column_benzene_toluene.json),
plus one file per run of section 5 (`rigorous_column_*.json`).
DWSIM is an independent open-source project; its results are used here only as reference
numbers, and no DWSIM code is used or distributed.