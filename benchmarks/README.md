# Column solver benchmark

`column_bench.py` measures the robustness of `RigorousColumn` over a population of columns instead of one or two
tutorial cases. Use it before and after any change of the initial estimate, the step control or the stopping
criteria, and judge the change by the rates below.

```
python benchmarks/column_bench.py                       # about 10 min on two cores, writes results/baseline.json
python benchmarks/column_bench.py --quick               # 22 cases, about 1 min
python benchmarks/column_bench.py --tag after_change --compare benchmarks/results/baseline.json
```

## Population

About 210 columns in four families: benzene/toluene (1 atm), propane/butane/pentane (8 bar), ethanol/water/acetone/methanol
(1 atm) and petroleum cuts (5 to 12 pseudocomponents from synthetic TBP curves, 0 to 2 liquid side draws, pressure drop).
Number of stages, feed stage, feed state (vapor fraction 0 to 1), reflux ratio and bottoms flow vary at random with a fixed
seed, so every run poses the same cases. A column with a vapor feed and (R + 1) D <= vapor fed has no stripping vapor under
constant molar overflow (the stages below the feed dry up) and no simulator solves it: those cases are generated, marked
`infeasible` and not run (4 of 210).

The benchmark sets one BLAS thread per process (`OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, unless you
already defined them): with several workers, each one starting all the threads of the machine, the run was 10 times slower on Windows.

## Method

The reference of a case is its own solution with the standard pair (reflux ratio and bottoms flow), solved with every
fallback allowed. The case is then posed with another pair of specifications whose values are read from that
solution (distillate flow, boil-up ratio, duties, recoveries, distillate fraction, a stage temperature), so a solution
is known to exist. Columns whose reference does not converge are counted as `ref_fail` and left out of the rates:
the cause (solver or infeasible specification) is not known.

Columns of the report:

* `direct%` plain Newton from the initial estimate, without fallbacks, reaches the reference profile (1e-3 K).
* `full%` the same with the fallbacks of `solve()` (`method_used` says which one was needed).
* `oroot` the solver converged (residual 1e-10 or the numerical floor) to a profile that differs from the reference.
  Recovery, composition and temperature specifications can have several roots, so this is not always a bug.
* `it med`, `it max` iterations of the plain Newton when it succeeds.
* `sat0 med` variables whose first Newton step is clipped (|step in ln| above 3): how far the initial estimate is.
* `m1e-13%`, `m1e-08%`, `m0.001%` plain Newton from the initial estimate multiplied by (1 + eps) still reaches the
  reference: the margin to the edge of the basin of convergence.

## Results

`results/baseline.json`: before any change (the 37 cases whose reference did not converge are explained below).
`results/after_fixes.json`: after four fixes found by looking at those 37 cases.
`results/robust_v1.json`: after the changes of the initial estimate described at the end (two starts, a patient pass).
`results/robust_v3.json`: the same plus the continuation in the bottoms flow.

```
baseline
family   cases ref_fail  direct%   full% oroot it med it max sat0 med  m1e-13%  m1e-08%  m0.001%
btx         56        4       95      96     0     11     24       16       95       95       95
light       30        0       73      80     3     18     39       62       77       80       80
petro       79       10       75      89     5     48    119      181       76       81       77
polar        7       23       57      71     1     30     34      150       43       57       86
ALL        172       37       80      89     9     20    119       86       81       84       84

after_fixes
family   cases ref_fail  direct%   full% oroot it med it max sat0 med  m1e-13%  m1e-08%  m0.001%
btx         56        4       96      98     0     11     24       16       96       96       96
light       30        0       73      87     3     18     39       62       77       80       80
petro       84        4       79      88     6     44    103      182       80       81       80
polar       14       16       50      64     4     33     43      109       36       50       71
ALL        184       24       81      89    13     21    103       92       81       83       84
```

```
robust_v1 (202 feasible columns with a runnable specification pair)
family   cases ref_fail  direct%   full% oroot it med it max sat0 med  m1e-13%  m1e-08%  m0.001%
btx         56        0       93     100     0     11     26       12       93       93       93
light       30        0       80      90     3     15     38       88       83       83       87
petro       86        3       70      91     7     40     98      209       70       72       74
polar       30        0       63      77     5     20     51       98       63       63       60
ALL        202        3       77      91    15     19     98      104       77       78       79
```

On the 172 cases that had a reference in both runs, plain Newton gained 4 cases and lost none. The polar family now
counts 14 cases instead of 7: the added ones are the hardest, so its rates went down while the solver improved.

## The 37 columns whose standard specification did not converge (baseline)

| Cause | Cases | Fix |
| --- | --- | --- |
| Initial estimate: no bubble point for water-rich liquids (`bubble_T` returns `no_crossing` with PR) | 17 polar | Wilson-based bubble point as start and as fallback |
| Saturated vapor feed: constant molar overflow leaves no vapor below the feed (log of 0) | 4 benzene/toluene | floor of 5 % of the top vapor on every flow of the estimate (the NaN is gone; they still do not converge) |
| The line search gave up at the first iteration | 8 | second pass with a damping floor of 0.02 |
| Residual of 1e-7 to 2e-7 not accepted: the numerical floor was judged before taking the best point | 3 petroleum | best point first |
| No convergence with anything tried | 3 petroleum | open |
| Stopping criterion too short for 35 stages | 1 polar | open (40 iterations) |
| The stage-temperature specification is rejected for a stage colder than every pure component (an azeotrope) | 1 polar | open |

After the fixes 24 columns still have no reference: 16 polar (14 of them with a bottoms flow of 40 % of the feed), 4 benzene/toluene
with a saturated vapor feed and 4 petroleum. Whether they are solver failures or unreachable specifications is not known yet.

## Initial estimate, second start and patient pass (robust_v1)

DWSIM and thermo-sim agree on the equations: the DWSIM profile of two of the polar columns (15 and 35 stages) is a root of
the thermo-sim residual (Newton from it converges in 3 and 20 iterations, temperatures within 0.4 K, duties within 0.1 %).
The failures were the start of the iteration:

| Cause | Cases | Change |
| --- | --- | --- |
| The bubble point of the initial estimate accepted a spurious low-temperature root of the general saturation solver (153 K, 286 K in the middle of a column at 340 K) | most of the 15 polar | the root is accepted only within 30 % of Wilson's estimate |
| The composition profile interpolated from product to product leaves the middle of a non-ideal column far from any real profile | polar | second profile through the feed composition at the feed stage; `solve()` tries it first and the old one second |
| Neither profile is better everywhere (picking by the initial residual is worse than trying both: 157 against 168 of 199 columns) | all | both starts, in sequence |
| A column that creeps towards the solution (a 10 % improvement needs more than 40 iterations) | polar-005 | one patient pass (stall window 250, damping floor 0.02) from the closer start |
| The continuations started only from the first profile | petro-039 | the homotopy and the draw continuation try both |
| `stage_temperature` below the lightest component was an error | 1 polar | warning (a minimum-boiling azeotrope can reach it); only a temperature above the heaviest component is an error |

Result: columns without a reference solution 24 to 3 (`petro-000`, `petro-006`, `petro-089`, not yet checked against a
simulator), columns solved with the fallbacks 164 to 184, none lost. The plain-Newton rate with other specifications moves
by a few cases in both directions (gains 6, loses 12): it measures one start only, and the 12 are recovered by the second start or the
continuations. Of the 18 columns that `solve()` does not reproduce, 15 converge to another root of the same equations.

## Continuation in the bottoms flow (robust_v3)

The three columns without a reference (`petro-000`, `petro-006`, `petro-089`) are real solutions that Newton does not find
from the initial estimate. With the six pseudocomponents of the DWSIM 10.3.0 assistant (feed flash 267.018 C, the same as thermo-sim),
petro-006 converges with 30 mol/s of bottoms and not with 20, and DWSIM does not converge any of the five specifications tried
(reflux ratio 1.5, 3 and 5 with 20 mol/s, 1.5 with 10 and with 30 mol/s) in 200 iterations, even with a tolerance of 1e-3. Moving the bottoms
flow from 30 to 20 mol/s in steps of 1 mol/s keeps Newton at 7 to 31 iterations per step, with smooth duties and temperatures (no fold):
the solution exists. `solve()` now does that automatically (`method_used = 'bottoms continuation'`, with a warning).

The easy column that starts the homotopy for other pairs of specifications uses the same continuation when Newton cannot solve it.

Result: columns without a reference 3 to 0, columns solved with the fallbacks 184 of 202 to 187 of 204 (92 %), none lost; the
three new columns pose D + boil-up ratio, stage temperature and condenser duty with bottoms flow, and are solved by the homotopy.
Of the 17 columns that `solve()` still does not reproduce, 14 converge to another root of the same equations.
`dwsim_petro006.py` runs the case with the DWSIM table.

DWSIM does not solve this column with the six pseudocomponents (Naphtali-Sandholm and two Wang-Henke variants, reflux ratio 1.5 to 10,
bottoms 10 to 41.7 mol/s, tolerance 1e-3, thermo-sim profiles as initial estimates; the final objective function is 1e16 to 1e17), so
the columns of this family are not compared profile by profile. What is compared, in `tests/test_column.py` against
`reference_data/dwsim/petro006_properties.json`, are the properties the column depends on: the feed flash (267.018 C, 67333.9 kJ/kmol:
thermo-sim 267.026 C, 67335.9), the bubble points of the distillate and bottoms (108.313 and 330.726 C: 108.313 and 330.729) and the
enthalpy of liquid and vapor at both (differences of 0.2 to 4.7 kJ/kmol in values of -19019 to 249147, at most 0.01 %).