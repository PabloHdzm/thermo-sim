"""Robustness benchmark of the rigorous column solver (``RigorousColumn``).

Purpose: measure how the solver behaves over a population of columns, not on one or two tutorial cases, so that
changes to the initial estimate, the step control or the stopping criteria are judged by success rates and margins.

Method (no external reference needed):
  1. A column is built from a family (binary, light alkanes, polar mixture, petroleum cuts) with a standard pair of
     specifications (reflux ratio + bottoms flow, optionally with liquid side draws) and solved with ``solve()``
     (all fallbacks allowed). This is the reference profile of the case; if it does not converge the case is
     reported as ``ref_failed`` and left out of the rates.
  2. The same column is posed with another pair of specifications whose values are read from the reference
     profile (distillate flow, boil-up ratio, duties, recoveries, a stage temperature, ...). The solution is
     therefore known to exist and to be the reference one.
  3. Measured per case: plain Newton from the initial estimate (``_newton``, no fallback): success, iterations,
     time, number of variables whose first step is clipped; ``solve()`` with the fallbacks (``method_used``);
     agreement with the reference profile (a converged but different profile is flagged ``wrong_solution`` and shown
     as ``oroot``: another root of the same equations, which the recovery, composition and temperature
     specifications can have, or a false convergence); and the
     margin: plain Newton from the initial estimate multiplied by (1 + eps), eps in 1e-13, 1e-8, 1e-3.

Usage (from the repository root):
    python benchmarks/column_bench.py                      # full population, writes benchmarks/results/<tag>.json
    python benchmarks/column_bench.py --quick              # a few cases of every family
    python benchmarks/column_bench.py --tag after_fenske --compare benchmarks/results/baseline.json
"""
from __future__ import annotations

import os

# one BLAS thread per process: the matrices of a column are small, and with several worker processes every one of
# them starting all the BLAS threads of the machine can slow the run down by an order of magnitude (seen on Windows).
# Set before numpy is imported; a value already defined by the user is respected.
for _var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import argparse
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

EPS = (1e-13, 1e-8, 1e-3)
T_TOL = 1e-3                      # K, agreement with the reference profile
SPEC_PAIRS = ('std', 'R+BR', 'D+BR', 'Qc+B', 'R+Qr', 'rec+B', 'R+brec', 'xD+B', 'Tst+B')


# ----------------------------------------------------------------------------------------------------------------
# case population
# ----------------------------------------------------------------------------------------------------------------
def _cases(quick: bool) -> list[dict]:
    rng = np.random.default_rng(20261201)
    cases = []

    def add(**c):
        c['id'] = f"{c['family']}-{len([k for k in cases if k['family'] == c['family']]):03d}"
        # a vapor feed needs (R + 1) D > vapor fed for a positive stripping vapor (constant molar overflow); with
        # less the stages below the feed dry up and no simulator can solve the column (checked with two simulators)
        c['infeasible'] = (not c.get('draws')) and (c['R'] + 1.0) * (1.0 - c['B_frac']) <= c['vf']
        cases.append(c)

    def pick(seq):
        return seq[int(rng.integers(len(seq)))]

    n_btx, n_light, n_polar, n_petro = (6, 4, 4, 8) if quick else (60, 30, 30, 90)
    for k in range(n_btx):                                      # benzene / toluene, 1 atm
        add(family='btx', N=pick((12, 20, 30, 40)), jf_frac=pick((0.3, 0.5, 0.7)), R=pick((1.0, 2.0, 3.5, 5.0)),
            B_frac=pick((0.3, 0.5, 0.7)), vf=pick((0.0, 0.4, 1.0)), zl=pick((0.2, 0.5, 0.8)), pair=pick(SPEC_PAIRS),
            P=1.01325, draws=[])
    for k in range(n_light):                                    # propane / butane / pentane, 8 bar
        add(family='light', N=pick((15, 25, 35)), jf_frac=pick((0.3, 0.5, 0.7)), R=pick((1.5, 3.0, 5.0)),
            B_frac=pick((0.3, 0.5)), vf=pick((0.0, 0.3, 1.0)), zl=pick((0.2, 0.4)), pair=pick(SPEC_PAIRS),
            P=8.0, draws=[])
    for k in range(n_polar):                                    # ethanol / water / acetone / methanol
        add(family='polar', N=pick((15, 25, 35)), jf_frac=pick((0.4, 0.6)), R=pick((2.0, 4.0, 6.0)),
            B_frac=pick((0.4, 0.6)), vf=pick((0.0, 0.5)), zl=pick((0.2, 0.4)), pair=pick(SPEC_PAIRS),
            P=1.01325, draws=[])
    for k in range(n_petro):                                    # petroleum cuts, wide boiling range
        n_draw = pick((0, 0, 1, 2))
        N = pick((15, 20, 25, 30))
        add(family='petro', N=N, jf_frac=pick((0.4, 0.55, 0.7)), R=pick((1.5, 3.0, 5.0)),
            B_frac=pick((0.15, 0.25)) if n_draw else pick((0.2, 0.35, 0.5)), vf=pick((0.0, 0.4, 0.7)),
            ncuts=pick((5, 7, 9, 12)), t_lo=pick((30.0, 60.0, 120.0)), t_hi=pick((300.0, 400.0, 500.0)),
            curve=pick((0.7, 1.0, 1.4)), pair=pick(SPEC_PAIRS[:6] + ('Tst+B',)) if n_draw else pick(SPEC_PAIRS),
            P=pick((1.5, 2.0)), draws=[(pick((0.3, 0.45, 0.6, 0.7)), pick((0.08, 0.12, 0.18)))
                                       for _ in range(n_draw)])
    if quick:
        return cases
    return cases


def _build(c: dict):
    """(feed Stream, kwargs of the standard column) of a case."""
    from thermo_sim import METHODS, Stream, load_database
    method = METHODS['PR']
    fam = c['family']
    if fam == 'petro':
        from thermo_sim.petroleum import characterize_tbp, component_table
        n = c['ncuts']
        v = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100], float)
        t = c['t_lo'] + (c['t_hi'] - c['t_lo']) * (v / 100.0) ** c['curve']
        cuts_t = np.linspace(t[0], t[-1] * 0.97, n + 1)
        cuts = characterize_tbp(v, t, cuts_t, watson_k=11.8)
        cd = component_table(cuts, cp_b1_scale=1e-4)
        z = {r.Component.lower(): p.mole_fraction for r, p in zip(cd.itertuples(), cuts)}
        db = cd
    else:
        db = load_database()
        if fam == 'btx':
            zl = c['zl'] + 0.0
            z = {'benzene': zl, 'toluene': 1.0 - zl}
        elif fam == 'light':
            zl = c['zl']
            z = {'propane': zl, 'butane': 0.5 * (1.0 - zl), 'pentane': 0.5 * (1.0 - zl)}
        else:
            zl = c['zl']
            z = {'ethanol': 0.4 - zl / 2, 'water': 0.3, 'acetone': zl, 'methanol': 0.3 - zl / 2}
    guess = {'btx': 365.0, 'light': 330.0, 'polar': 350.0, 'petro': 450.0}[fam]       # T is the initial guess of the VF-P flash
    s = Stream('feed', fm=None, comp_mass=None, fn=0.1, comp_mol=z, V_frac=c['vf'], T=guess, P=c['P'], Tref=298.15,
               Pref=1.01325, psat_factor=None, gamma=None, component_data=db, kij=None, method=method,
               emit_warnings=False)
    N = c['N']
    jf = int(np.clip(round(c['jf_frac'] * (N - 1)) + 1, 2, N - 1))
    F = float(s.fn) * 1000.0
    kw = dict(n_stages=N, feed_stage=jf, P_top=c['P'], reflux_ratio=c['R'], bottoms_flow=c['B_frac'] * F,
              pressure_drop=0.0 if fam != 'petro' else 0.3)
    draws, used = [], set()
    for sf, ff in c['draws']:
        st = int(np.clip(round(sf * (N - 1)) + 1, 2, N - 1))
        if st in used:
            continue
        used.add(st)
        draws.append((st, ff * F))
    if draws:
        kw['side_draws'] = draws
    return s, kw


def _alt_kwargs(kw: dict, res, pair: str, c: dict, names) -> dict | None:
    """Specifications of ``pair`` with the values read from the reference result."""
    k = dict(kw)
    N = kw['n_stages']
    if pair == 'std':
        return k
    for key in ('reflux_ratio', 'bottoms_flow'):
        k.pop(key, None)
    ic = 0                                           # lightest component for composition-type specifications
    ir = len(names) - 1
    nm = lambda i: str(names[i])
    if pair == 'R+BR':
        k.update(reflux_ratio=res.reflux_ratio, boilup_ratio=res.boilup_ratio)
    elif pair == 'D+BR':
        k.update(distillate_flow=res.D, boilup_ratio=res.boilup_ratio)
    elif pair == 'Qc+B':
        k.update(condenser_duty=res.Qc_kW, bottoms_flow=res.B)
    elif pair == 'R+Qr':
        k.update(reflux_ratio=res.reflux_ratio, reboiler_duty=res.Qr_kW)
    elif pair == 'rec+B':
        F = float(res.D + res.B + sum(f for _, f in res.side_draws))
        rec = float(res.D * res.x[0, ic] / (F * float(np.asarray(res.feed_z)[ic])))
        if not 0.0 < rec < 1.0:
            return None
        k.update(distillate_recovery=(nm(ic), rec), bottoms_flow=res.B)
    elif pair == 'R+brec':
        F = float(res.D + res.B + sum(f for _, f in res.side_draws))
        rec = float(res.B * res.x[-1, ir] / (F * float(np.asarray(res.feed_z)[ir])))
        if not 0.0 < rec < 1.0:
            return None
        k.update(reflux_ratio=res.reflux_ratio, bottoms_recovery=(nm(ir), rec))
    elif pair == 'xD+B':
        xd = float(res.x[0, ic])
        if not 0.0 < xd < 1.0:
            return None
        k.update(distillate_fraction=(nm(ic), xd), bottoms_flow=res.B)
    elif pair == 'Tst+B':
        st = max(2, min(N - 1, N // 3))
        k.update(stage_temperature=(st, float(res.T[st - 1])), bottoms_flow=res.B)
    else:
        raise ValueError(pair)
    return k


# ----------------------------------------------------------------------------------------------------------------
# one case
# ----------------------------------------------------------------------------------------------------------------
def run_case(c: dict) -> dict:
    from thermo_sim.unitops.column import RigorousColumn
    out = dict(id=c['id'], family=c['family'], pair=c['pair'], N=c['N'], draws=len(c['draws']))
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            feed, kw = _build(c)
        except Exception as exc:
            return dict(out, status='build_failed', error=repr(exc)[:120])
        out['nC'] = int(feed.z.size)
        try:
            ref = RigorousColumn(**kw).solve(feed)
        except Exception as exc:
            return dict(out, status='ref_failed', error=repr(exc)[:120])
        if not ref.converged:
            return dict(out, status='ref_failed', error='reference did not converge')
        out['ref_method'] = ref.method_used
        ref.feed_z = np.asarray(feed.z, float)
        kw2 = _alt_kwargs(kw, ref, c['pair'], c, ref.names)
        if kw2 is None:
            return dict(out, status='skipped_spec')
        try:
            col = RigorousColumn(**kw2)
            col._prepare(feed)
            u0 = col._initial()
        except Exception as exc:
            return dict(out, status='ref_failed', error='alt spec: ' + repr(exc)[:100])

        def attempt(u):
            t = time.perf_counter()
            try:
                u1, th, nF, it, ok = col._newton(u.copy(), quiet=True)
            except Exception as exc:                                  # noqa: BLE001
                return dict(ok=False, it=0, nF=float('nan'), err=repr(exc)[:80], T=None, t=time.perf_counter() - t)
            T = col._split(u1)[2]
            return dict(ok=bool(ok), it=int(it), nF=float(nF), T=T, t=time.perf_counter() - t)

        def same(T):
            return T is not None and float(np.max(np.abs(T - ref.T))) < T_TOL

        # saturated variables of the very first step
        try:
            th0 = col._thermo_all(u0)
            F0 = col._residual(u0, th0)
            du = np.linalg.solve(col._jacobian(u0, th0, F0), -F0)
            nb = 2 * col.C + 1
            D = du[:col.N * nb].reshape(col.N, nb)
            out['sat0'] = int((np.abs(D[:, :2 * col.C]) > 3.0).sum())
        except Exception:                                             # noqa: BLE001
            out['sat0'] = -1
        d = attempt(u0)
        out.update(direct_ok=d['ok'] and same(d['T']), direct_it=d['it'], direct_t=round(d['t'], 3))
        out['wrong_solution'] = bool(d['ok'] and not same(d['T']))
        if out['direct_ok']:
            out.update(full_ok=True, full_method='newton', full_it=d['it'])
        else:
            try:
                r = RigorousColumn(**kw2).solve(feed)
                out.update(full_ok=bool(r.converged and same(r.T)), full_method=r.method_used, full_it=int(r.iterations))
                out['wrong_solution'] = bool(out['wrong_solution'] or (r.converged and not same(r.T)))
            except Exception as exc:                                  # noqa: BLE001
                out.update(full_ok=False, full_method='error', full_it=0, error=repr(exc)[:100])
        margin = {}
        for e in EPS:
            m = attempt(u0 * (1.0 + e))
            margin[str(e)] = dict(ok=bool(m['ok'] and same(m['T'])), it=m['it'])
        out['margin'] = margin
    out['status'] = 'ok'
    out['t_total'] = round(time.perf_counter() - t0, 2)
    return out


# ----------------------------------------------------------------------------------------------------------------
# report
# ----------------------------------------------------------------------------------------------------------------
def summarize(rows: list[dict]) -> str:
    lines = []
    fams = sorted({r['family'] for r in rows})
    head = (f"{'family':8s} {'cases':>5s} {'ref_fail':>8s} {'direct%':>8s} {'full%':>7s} {'oroot':>5s} "
            f"{'it med':>6s} {'it max':>6s} {'sat0 med':>8s} " + ' '.join(f'm{e:g}%'.rjust(8) for e in EPS))
    lines += [head, '-' * len(head)]
    for fam in fams + ['ALL']:
        rs = [r for r in rows if fam == 'ALL' or r['family'] == fam]
        ok = [r for r in rs if r['status'] == 'ok']
        n = max(len(ok), 1)
        pct = lambda f: 100.0 * sum(1 for r in ok if f(r)) / n
        its = [r['direct_it'] for r in ok if r['direct_ok']] or [0]
        sat = [r['sat0'] for r in ok if r['sat0'] >= 0] or [0]
        mg = ' '.join(f"{pct(lambda r, e=e: r['margin'][str(e)]['ok']):8.0f}" for e in EPS)
        lines.append(f"{fam:8s} {len(ok):5d} {sum(1 for r in rs if r['status'] == 'ref_failed'):8d} "
                     f"{pct(lambda r: r['direct_ok']):8.0f} {pct(lambda r: r['full_ok']):7.0f} "
                     f"{sum(1 for r in ok if r['wrong_solution']):5d} {int(np.median(its)):6d} {max(its):6d} "
                     f"{int(np.median(sat)):8d} {mg}")
    meth = {}
    for r in rows:
        if r['status'] == 'ok' and not r['direct_ok']:
            meth[r['full_method']] = meth.get(r['full_method'], 0) + 1
    lines.append(f"cases that needed a fallback: {meth if meth else 'none'}")
    lines.append(f"total time {sum(r.get('t_total', 0.0) for r in rows):.0f} s over {len(rows)} cases")
    return '\n'.join(lines)


def compare(new: list[dict], old: list[dict]) -> str:
    o = {r['id']: r for r in old if r['status'] == 'ok'}
    gained = [r['id'] for r in new if r['status'] == 'ok' and r['id'] in o and r['direct_ok'] and not o[r['id']]['direct_ok']]
    lost = [r['id'] for r in new if r['status'] == 'ok' and r['id'] in o and not r['direct_ok'] and o[r['id']]['direct_ok']]
    return f"direct Newton gained on {len(gained)} cases {gained[:12]}, lost on {len(lost)} cases {lost[:12]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--tag', default='baseline')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--compare', default=None)
    a = ap.parse_args()
    all_cases = _cases(a.quick)
    cases = [c for c in all_cases if not c['infeasible']]
    print(f"{len(all_cases) - len(cases)} of {len(all_cases)} cases skipped: infeasible by mass balance")
    t0 = time.perf_counter()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            rows = list(ex.map(run_case, cases, chunksize=1))
    else:
        rows = [run_case(c) for c in cases]
    print(summarize(rows))
    bad = [r for r in rows if r['status'] == 'ok' and (not r['direct_ok'] or r['wrong_solution'])]
    for r in bad[:25]:
        print(f"  direct failed: {r['id']:11s} pair {r['pair']:7s} N {r['N']:2d} nC {r['nC']:2d} draws {r['draws']} "
              f"-> fallback {r['full_method']} ok={r['full_ok']} wrong={r['wrong_solution']}")
    if a.compare:
        print(compare(rows, json.loads(Path(a.compare).read_text())['rows']))
    outdir = ROOT / 'benchmarks' / 'results'
    outdir.mkdir(exist_ok=True)
    (outdir / f'{a.tag}.json').write_text(json.dumps(dict(cases=all_cases, rows=rows), indent=1, default=str))
    print(f'wall time {time.perf_counter() - t0:.0f} s; results in benchmarks/results/{a.tag}.json')


if __name__ == '__main__':
    main()