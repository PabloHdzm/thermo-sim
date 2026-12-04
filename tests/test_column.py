"""Rigorous column (MESH, Naphtali-Sandholm) against the DWSIM 10.2.12.0 benzene/toluene tutorial.

Reference data: reference_data/dwsim/rigorous_column_benzene_toluene.json (30 stages, feed at stage 15 preheated to
370 K, total condenser, reflux ratio 3, bottoms 50 mol/s, 1 atm, Peng-Robinson with the DWSIM constants).

What is checked
  - the solution closes its own equations (component and energy balances, equilibrium, sum of fractions) to solver
    precision, independently of DWSIM;
  - the whole DWSIM profile (T, L, V, x, y), the duties and the products;
  - that the small remaining difference to DWSIM is the ideal-gas Cp polynomial: with the DWSIM polynomial applied
    through ``h_ig_correction`` (to the stages and to the feed) the agreement improves by a factor of 2 to 10, down to
    the digits DWSIM prints. This is a diagnostic, not a model option.
  - robustness on other feed states, feed stages, reflux ratios and sizes (internal consistency only, no DWSIM data).
DWSIM prints the reboiler duty as a negative number; thermo-sim reports positive heat added.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from thermo_sim import METHODS, Stream, load_database, methods
from thermo_sim.stage_thermo import StageThermo
from thermo_sim.stream import _cp_ext, _cp_gas_coeffs, _cp_gas_limits
from thermo_sim.unitops.column import RigorousColumn

HERE = Path(__file__).resolve().parent.parent / 'reference_data' / 'dwsim'
REF = HERE / 'rigorous_column_benzene_toluene.json'
PURE = HERE / 'pure_component_properties_benzene_toluene.json'
CONSTANTS = HERE / 'dstwu_benzene_toluene.json'
P0 = 1.01325


@pytest.fixture(scope='module')
def database():
    db = load_database()
    if not {'benzene', 'toluene'} <= set(db['Component'].astype(str).str.lower()):
        pytest.skip('benzene or toluene is not in the properties database')
    return db


@pytest.fixture(scope='module')
def dwsim_method(tmp_path_factory, database):
    consts = json.loads(CONSTANTS.read_text())['constants_dwsim']
    rows = [dict(table='dwsim_bt', Component=n, Tc=c['Tc'], Pc=c['Pc'], omega=c['omega'], Vc=c['Vc'], Zra=c['Zra'],
                 fitted_with='', source='DWSIM 10.2.12.0') for n, c in consts.items()]
    path = tmp_path_factory.mktemp('ov') / 'overrides.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    old = methods.OVERRIDES_CSV_PATH
    methods.OVERRIDES_CSV_PATH = path
    methods.reload_overrides()
    yield METHODS['PR'].but(constants='dwsim_bt')
    methods.OVERRIDES_CSV_PATH = old
    methods.reload_overrides()


def _feed(database, method, T, z_b=0.5, fn=0.1):
    return Stream('feed', fm=None, comp_mass=None, fn=fn, comp_mol={'benzene': z_b, 'toluene': 1.0 - z_b},
                  V_frac=None, T=T, P=P0, Tref=298.15, Pref=1.01325, psat_factor=None, gamma=None,
                  component_data=database, kij=None, method=method, emit_warnings=False)


@pytest.fixture(scope='module')
def ref():
    return json.loads(REF.read_text())


@pytest.fixture(scope='module')
def feed(database, dwsim_method, ref):
    return _feed(database, dwsim_method, ref['streams']['preheated']['T_K'])


@pytest.fixture(scope='module')
def cp_correction(feed):
    """Ideal-gas enthalpy difference DWSIM minus thermo-sim per component [J/mol], zero at 280 K."""
    pure = json.loads(PURE.read_text())['ideal_gas_cp_dwsim']['coefficients']
    cd = feed.component_data
    C, lo, hi = _cp_gas_coeffs(cd), *_cp_gas_limits(cd)
    names = [str(n).lower() for n in cd['Component']]
    grid = np.arange(280.0, 460.0, 0.25)
    cp_dw = np.array([[(pure[n]['A'] + np.exp(pure[n]['B'] / t + pure[n]['C'] + pure[n]['D'] * t
                                              + pure[n]['E'] * t ** 2)) / 1000.0 for n in names] for t in grid])
    cp_ts = np.array([_cp_ext(C, lo, hi, t) for t in grid])
    d = cp_dw - cp_ts
    cum = np.vstack([np.zeros(len(names)), np.cumsum(0.5 * (d[1:] + d[:-1]) * 0.25, axis=0)])
    return lambda T: np.array([np.interp(T, grid, cum[:, i]) for i in range(len(names))])


@pytest.fixture(scope='module')
def tutorial(feed):
    col = RigorousColumn(30, 15, P0, reflux_ratio=3.0, bottoms_flow=50.0)
    return col, col.solve(feed)


@pytest.fixture(scope='module')
def tutorial_cp(feed, cp_correction):
    col = RigorousColumn(30, 15, P0, reflux_ratio=3.0, bottoms_flow=50.0, h_ig_correction=cp_correction)
    return col.solve(feed)


# ---------------------------------------------------------------------------------------------------------------------
# stage thermodynamics
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('T, z_b, phase', [(340.0, 0.5, 'liquid'), (350.0, 0.9, 'liquid'), (390.0, 0.5, 'vapor'),
                                           (400.0, 0.2, 'vapor')])
def test_stage_enthalpy_is_the_stream_enthalpy(database, dwsim_method, T, z_b, phase):
    s = _feed(database, dwsim_method, T, z_b)
    assert str(s.props.phase) == phase
    th = StageThermo(s)
    x = np.array([z_b, 1.0 - z_b])
    h = th.h_liquid(T, P0, x) if phase == 'liquid' else th.h_vapor(T, P0, x)
    assert h == pytest.approx(s.props.H_total_mix, rel=1e-12)


@pytest.mark.parametrize('T, x_b', [(340.0, 0.5), (352.0, 0.9), (372.0, 0.2), (395.0, 0.4)])
def test_fast_stage_path_equals_the_reference_functions(database, dwsim_method, T, x_b):
    """StageThermo.phase (one cubic solve, cached a(T)) gives the same ln phi and enthalpy as the reference
    functions that the stage enthalpy test ties to the Stream."""
    th = StageThermo(_feed(database, dwsim_method, 370.0))
    x = np.array([x_b, 1.0 - x_b])
    for _ in range(2):                                   # the second pass goes through the caches
        lpl, hl = th.phase(T, P0, x, False)
        lpv, hv = th.phase(T, P0, x, True)
        assert lpl == pytest.approx(th.ln_phi_liquid(T, P0, x), rel=0, abs=1e-13)
        assert lpv == pytest.approx(th.ln_phi_vapor(T, P0, x), rel=0, abs=1e-13)
        assert hl == pytest.approx(th.h_liquid(T, P0, x), rel=1e-13)
        assert hv == pytest.approx(th.h_vapor(T, P0, x), rel=1e-13)
    assert np.isnan(th.phase(T, P0, x, True, want_h=False)[1])


@pytest.mark.parametrize('x_b', [0.001, 0.2, 0.5, 0.8, 0.999])
def test_initial_bubble_point_matches_the_saturation_solver(feed, x_b):
    col = RigorousColumn(30, 15, P0, reflux_ratio=3.0, bottoms_flow=50.0)
    col._prepare(feed)
    x = np.array([x_b, 1.0 - x_b])
    T, y = col._bubble(P0, x, 370.0)
    sat = col.th.eng.bubble_T(P0, x)
    assert T == pytest.approx(float(sat.T), abs=1e-6)
    assert y == pytest.approx(np.asarray(sat.w) / np.sum(sat.w), abs=1e-8)


def test_solve_time_budget(feed):
    """Guards against a performance regression (the solver used to take about 2 s here); generous margin for slow CI."""
    import time
    t0 = time.perf_counter()
    r = RigorousColumn(30, 15, P0, reflux_ratio=3.0, boilup_ratio=2.5).solve(feed)
    assert r.converged
    assert time.perf_counter() - t0 < 3.0


# ---------------------------------------------------------------------------------------------------------------------
# the solution satisfies its own equations
# ---------------------------------------------------------------------------------------------------------------------

def test_converged_and_specifications_met(tutorial):
    _, r = tutorial
    assert r.converged and r.iterations <= 12 and r.residual < 1e-9
    assert r.D == pytest.approx(50.0, rel=1e-10)
    assert r.B == pytest.approx(50.0, rel=1e-10)
    assert r.L[0] == pytest.approx(3.0 * r.D, rel=1e-10)                 # reflux ratio
    assert r.V[1] == pytest.approx(4.0 * r.D, rel=1e-10)                 # total condenser: all the vapor condensed
    assert r.V[0] == 0.0


def test_overall_and_stage_balances(tutorial, feed):
    col, r = tutorial
    z = np.asarray(feed.z, float)
    xD, xB = r.x[0], r.x[-1]
    assert np.allclose(100.0 * z, r.D * xD + r.B * xB, rtol=0, atol=1e-8)
    assert abs(r.energy_balance_error_kW) < 1e-5
    N = len(r.T)
    for j in range(1, N):                               # every stage below the condenser; the reboiler leaves L = B
        lin = r.L[j - 1] * r.x[j - 1]                   # for j = 1 this is the reflux
        vin = r.V[j + 1] * r.y[j + 1] if j < N - 1 else 0.0
        assert np.allclose(lin + vin + col.f[j], r.L[j] * r.x[j] + r.V[j] * r.y[j], rtol=0, atol=1e-8), j


def test_equilibrium_and_sum_of_fractions(tutorial):
    col, r = tutorial
    for j in range(1, len(r.T)):
        lnK = col.th.ln_K(r.T[j], r.P[j], r.x[j], r.y[j])
        assert np.allclose(np.log(r.y[j]) - np.log(r.x[j]), lnK, atol=1e-8), j
        assert r.x[j].sum() == pytest.approx(1.0, abs=1e-12)
        assert r.y[j].sum() == pytest.approx(1.0, abs=1e-8)


def test_condenser_liquid_is_at_its_bubble_point(tutorial):
    col, r = tutorial
    sat = col.th.eng.bubble_T(r.P[0], r.x[0])
    assert r.T[0] == pytest.approx(float(sat.T), abs=1e-7)
    assert np.allclose(r.x[0], r.y[1], atol=1e-12)                       # total condenser: x1 = y2


def test_temperature_profile_is_monotonic(tutorial):
    _, r = tutorial
    assert np.all(np.diff(r.T) > 0)


# ---------------------------------------------------------------------------------------------------------------------
# DWSIM profile, duties and products
# ---------------------------------------------------------------------------------------------------------------------

def _dev(r, prof):
    T, L, V = np.array(prof['T_K']), np.array(prof['L_mol_s']), np.array(prof['V_mol_s'])
    xb, yb = np.array(prof['x_benzene']), np.array(prof['y_benzene'])
    ib = r.names.index('benzene')
    dx = np.abs(r.x[:, ib] - xb)
    dy = np.abs(r.y[:, ib] - yb)
    mx, my = np.minimum(xb, 1 - xb), np.minimum(yb, 1 - yb)
    return dict(T=np.abs(r.T - T).max(), L=np.abs(r.L / L - 1).max(),
                V=np.abs(r.V[1:] / V[1:] - 1).max(), x=dx.max(), y=dy.max(),
                xrel=(dx / mx).max(), yrel=(dy / my).max())


def test_profile_against_dwsim(tutorial, ref):
    """Observed: T 1.2 mK, L and V 7e-5, x and y 4.5e-5 (4e-4 relative on the minority component, which is where DWSIM's
    1e-5 convergence tolerance and the sharp split show)."""
    _, r = tutorial
    d = _dev(r, ref['profile'])
    assert d['T'] < 0.004
    assert d['L'] < 3e-4 and d['V'] < 3e-4
    assert d['x'] < 2e-4 and d['y'] < 2e-4
    assert d['xrel'] < 2e-3 and d['yrel'] < 2e-3


def test_duties_against_dwsim(tutorial, ref):
    _, r = tutorial
    assert r.Qc_kW == pytest.approx(ref['duties']['condenser_kW'], rel=2e-4)
    assert r.Qr_kW == pytest.approx(ref['duties']['reboiler_kW'], rel=2e-4)
    # DWSIM streams: Qr - Qc = E_out - E_in of the column, sign convention positive for heat added
    s = ref['streams']
    e = s['distillate']['energy_flow_kW'] + s['bottoms']['energy_flow_kW'] - s['preheated']['energy_flow_kW']
    assert r.Qr_kW - r.Qc_kW == pytest.approx(e, abs=1.0)


def test_products_against_dwsim(tutorial, ref):
    _, r = tutorial
    for key, stream, stage in (('distillate', r.distillate, 0), ('bottoms', r.bottoms, -1)):
        s = ref['streams'][key]
        assert stream.T == pytest.approx(s['T_K'], abs=0.004)
        assert stream.fn * 1000.0 == pytest.approx(s['molar_flow_mol_s'], rel=1e-9)
        assert r.x[stage, 0] == pytest.approx(s['x_benzene'], abs=2e-6)
        assert stream.props.dens_mix == pytest.approx(s['density_kg_m3'], rel=2e-4)
        assert str(stream.props.phase) == 'liquid'


def test_preheated_feed_against_dwsim(feed, ref):
    s = ref['streams']['preheated']
    assert float(feed.V_frac) == pytest.approx(s['vapor_fraction'], abs=1e-4)
    assert float(feed.props.yi[0]) == pytest.approx(s['y_benzene'], abs=1e-5)
    assert float(feed.props.xi[0]) == pytest.approx(s['x_benzene_liquid'], abs=1e-5)


def test_remaining_difference_is_the_ideal_gas_cp(tutorial, tutorial_cp, ref):
    """With the DWSIM ideal-gas Cp polynomial in the stages and in the feed the agreement is 2 to 10 times better and
    reaches the digits DWSIM prints."""
    plain = _dev(tutorial[1], ref['profile'])
    corr = _dev(tutorial_cp, ref['profile'])
    assert corr['T'] < 0.001
    assert corr['L'] < 3e-5 and corr['V'] < 3e-5
    assert corr['x'] < 2e-5 and corr['y'] < 2e-5
    for k in ('T', 'L', 'V', 'x', 'y'):
        assert corr[k] < plain[k], k
    assert tutorial_cp.Qr_kW == pytest.approx(ref['duties']['reboiler_kW'], rel=2e-4)


# ---------------------------------------------------------------------------------------------------------------------
# robustness and guards (internal consistency, no DWSIM data)
# ---------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize('T_feed, stage, R, N, B', [
    (300.0, 15, 3.0, 30, 50.0),        # subcooled liquid, no preheater
    (365.2, 8, 6.0, 30, 50.0),         # at the bubble point, high reflux, sharp split
    (380.0, 22, 1.5, 30, 40.0),        # superheated vapor, low reflux, unequal split
    (370.0, 15, 3.0, 20, 50.0),        # fewer stages
    (300.0, 15, 6.0, 40, 55.0),        # more stages, bottoms above the toluene content
    (370.0, 8, 3.0, 30, 40.0),         # feed above the optimum
])
def test_other_feeds_and_specifications_converge_and_close(database, dwsim_method, T_feed, stage, R, N, B):
    f = _feed(database, dwsim_method, T_feed)
    col = RigorousColumn(N, stage, P0, reflux_ratio=R, bottoms_flow=B)
    r = col.solve(f)
    assert r.converged and r.residual < 1e-9
    assert r.B == pytest.approx(B, rel=1e-10) and r.D == pytest.approx(100.0 - B, rel=1e-9)
    assert r.L[0] == pytest.approx(R * r.D, rel=1e-9)
    assert abs(r.energy_balance_error_kW) < 1e-4
    assert np.allclose(100.0 * np.asarray(f.z), r.D * r.x[0] + r.B * r.x[-1], atol=1e-7)
    assert np.all(np.diff(r.T) > -1e-9)
    assert r.Qc_kW > 0 and r.Qr_kW > 0


def test_more_reflux_improves_purity_and_costs_energy(database, dwsim_method):
    f = _feed(database, dwsim_method, 370.0)
    lo = RigorousColumn(30, 15, P0, reflux_ratio=2.0, bottoms_flow=50.0).solve(f)
    hi = RigorousColumn(30, 15, P0, reflux_ratio=4.0, bottoms_flow=50.0).solve(f)
    assert hi.x[0, 0] > lo.x[0, 0] and hi.x[-1, 1] > lo.x[-1, 1]
    assert hi.Qr_kW > lo.Qr_kW and hi.Qc_kW > lo.Qc_kW


@pytest.mark.parametrize('kwargs, exc', [
    (dict(reflux_ratio=3.0), ValueError),                                           # needs a reboiler specification
    (dict(reflux_ratio=3.0, bottoms_flow=50.0, condenser='partial'), NotImplementedError),
    (dict(reflux_ratio=3.0, bottoms_flow=50.0, pressure_drop=-0.2), ValueError),
    (dict(reflux_ratio=3.0, bottoms_flow=50.0, efficiency=0.7), NotImplementedError),
    (dict(reflux_ratio=3.0, bottoms_flow=50.0, solver='wang_henke'), NotImplementedError),
    (dict(reflux_ratio=-1.0, bottoms_flow=50.0), ValueError),
    (dict(distillate_flow=50.0, bottoms_flow=50.0), ValueError),                    # D + B fix the same split
    (dict(condenser_duty=6000.0, reboiler_duty=3800.0), ValueError),                # Qc + Qr ill-posed
    (dict(reflux_ratio=3.0, distillate_flow=50.0, bottoms_flow=50.0), ValueError),  # two condenser specifications
    (dict(reflux_ratio=3.0, bottoms_flow=50.0, boilup_ratio=2.0), ValueError),      # two reboiler specifications
    (dict(bottoms_flow=50.0), ValueError),                                          # no condenser specification
    (dict(distillate_fraction=('benzene', 1.2), bottoms_flow=50.0), ValueError),   # fraction outside (0, 1)
    (dict(distillate_fraction=('benzene', 0.98), distillate_flow=50.0, bottoms_flow=40.0), ValueError),
    (dict(distillate_fraction=('benzene', 0.98), bottoms_flow=50.0, fraction_basis='mass'), NotImplementedError),
    (dict(distillate_recovery=('benzene', 1.0), bottoms_flow=50.0), ValueError),              # recovery must be < 1
    (dict(distillate_recovery=('benzene', 0.95), reflux_ratio=3.0, boilup_ratio=2.0, bottoms_flow=50.0), ValueError),
    (dict(bottoms_recovery=('toluene', 0.95), reboiler_duty=3500.0, reflux_ratio=3.0), ValueError),  # two reboiler specs
    (dict(stage_temperature=(31, 360.0), bottoms_flow=50.0), ValueError),           # stage out of range
    (dict(stage_temperature=(1, 353.5), reflux_ratio=3.0, bottoms_flow=50.0), ValueError),  # two condenser specs
    (dict(stage_temperature=(10, 369.0), reflux_ratio=3.0, bottoms_flow=50.0), ValueError),  # no free side for a tray
])
def test_unsupported_and_invalid_options(kwargs, exc):
    with pytest.raises(exc):
        RigorousColumn(30, 15, P0, **kwargs)


@pytest.mark.parametrize('stage', [1, 30, 0, 31])
def test_feed_stage_must_be_a_tray(stage):
    with pytest.raises(ValueError):
        RigorousColumn(30, stage, P0, reflux_ratio=3.0, bottoms_flow=50.0)


def test_bottoms_flow_must_be_smaller_than_the_feed(feed):
    with pytest.raises(ValueError):
        RigorousColumn(30, 15, P0, reflux_ratio=3.0, bottoms_flow=100.0).solve(feed)


# ---------------------------------------------------------------------------------------------------------------------
# phase 2a: other specification types. Round trip: the tutorial solution gives the value of each new specification,
# and imposing it must recover the same profile.
# ---------------------------------------------------------------------------------------------------------------------
_ROUND_TRIP = {
    'R+Qr': dict(reflux_ratio=3.0, reboiler_duty='Qr'),
    'R+boil': dict(reflux_ratio=3.0, boilup_ratio='boil'),
    'D+Qr': dict(distillate_flow=50.0, reboiler_duty='Qr'),
    'D+boil': dict(distillate_flow=50.0, boilup_ratio='boil'),
    'Qc+B': dict(condenser_duty='Qc', bottoms_flow=50.0),
    'Qc+boil': dict(condenser_duty='Qc', boilup_ratio='boil'),
}


@pytest.mark.parametrize('name', list(_ROUND_TRIP))
def test_specification_round_trip_recovers_the_tutorial(feed, tutorial, name):
    _, base = tutorial
    vals = {'Qr': base.Qr_kW, 'Qc': base.Qc_kW, 'boil': base.boilup_ratio}
    kw = {k: (vals[v] if isinstance(v, str) else v) for k, v in _ROUND_TRIP[name].items()}
    r = RigorousColumn(30, 15, P0, **kw).solve(feed)
    assert r.converged
    assert np.max(np.abs(r.T - base.T)) < 1e-4
    assert abs(r.D - base.D) < 1e-5 and abs(r.reflux_ratio - 3.0) < 1e-6
    assert abs(r.Qc_kW - base.Qc_kW) < 1e-3 and abs(r.Qr_kW - base.Qr_kW) < 1e-3


def test_dwsim_duties_as_specifications_recover_the_dwsim_profile(feed, ref):
    """The DWSIM duties (Qr 3787.81 kW) imposed as specifications land on the DWSIM split within the column tolerance."""
    r = RigorousColumn(30, 15, P0, reflux_ratio=3.0, reboiler_duty=3787.81).solve(feed)
    assert r.converged
    assert abs(r.B - 50.0) < 0.02 and abs(r.Qc_kW - 6062.86) / 6062.86 < 5e-4


@pytest.mark.parametrize('kw, check', [
    (dict(reflux_ratio=3.0, reboiler_duty=3500.0), lambda r: abs(r.Qr_kW - 3500.0) < 1e-3 and abs(r.reflux_ratio - 3.0) < 1e-6),
    (dict(distillate_flow=45.0, reboiler_duty=3787.744), lambda r: abs(r.D - 45.0) < 1e-6 and abs(r.Qr_kW - 3787.744) < 1e-3),
    (dict(reflux_ratio=3.0, boilup_ratio=2.5), lambda r: abs(r.boilup_ratio - 2.5) < 1e-8 and abs(r.reflux_ratio - 3.0) < 1e-6),
    (dict(condenser_duty=5800.0, bottoms_flow=48.0), lambda r: abs(r.Qc_kW - 5800.0) < 1e-3 and abs(r.B - 48.0) < 1e-6),
])
def test_off_tutorial_specifications_are_met_and_balances_close(feed, kw, check):
    r = RigorousColumn(30, 15, P0, **kw).solve(feed)
    assert r.converged and check(r)
    assert abs(r.D + r.B - 100.0) < 1e-6
    assert abs(r.energy_balance_error_kW) < 1e-4
    assert r.x[0, 0] > 0.9 and r.x[-1, 1] > 0.9


def test_reboiler_duty_specification_against_dwsim(feed):
    """DWSIM run with reflux ratio 3 and reboiler duty 3500 kW (new simulation, not the tutorial). Observed: T 1.9 mK,
    L 7.6e-5, V 0.012 mol/s, x and y 6e-5, Qc +6.8e-5, D +2e-4 mol/s."""
    d = json.loads((HERE / 'rigorous_column_rr3_qr3500.json').read_text())
    p = d['profile']
    r = RigorousColumn(30, 15, P0, reflux_ratio=3.0, reboiler_duty=3500.0).solve(feed)
    assert r.converged
    assert np.abs(r.T - np.array(p['T_K'])).max() < 0.005
    L, V = np.array(p['L_mol_s']), np.array(p['V_mol_s'])
    assert np.abs(r.L / L - 1).max() < 3e-4 and np.abs(r.V[1:] - V[1:]).max() < 0.05
    assert np.abs(r.x[:, 0] - p['x_benzene']).max() < 2e-4 and np.abs(r.y[:, 0] - p['y_benzene']).max() < 2e-4
    assert r.Qc_kW == pytest.approx(d['duties']['condenser_kW'], rel=2e-4)
    assert r.D == pytest.approx(d['products']['distillate_mol_s'], abs=1e-3)


def test_boilup_ratio_specification_against_dwsim(feed):
    """DWSIM run with reflux ratio 3 and boil-up ratio 2.5. DWSIM defines the boil-up ratio as V_N / B (120.88 / 48.352
    = 2.5000), which confirms the definition used here. Observed: T 4.7 mK, L 7.9e-5, V 0.013 mol/s, x 1.7e-4,
    y 1.4e-4, Qc +7.6e-5, Qr +2.6e-5, D +1.3e-3 mol/s. This point needs the continuation fallback (plain Newton stalls)."""
    d = json.loads((HERE / 'rigorous_column_rr3_boilup2p5.json').read_text())
    p = d['profile']
    r = RigorousColumn(30, 15, P0, reflux_ratio=3.0, boilup_ratio=2.5).solve(feed)
    assert r.converged
    assert np.abs(r.T - np.array(p['T_K'])).max() < 0.01
    L, V = np.array(p['L_mol_s']), np.array(p['V_mol_s'])
    assert np.abs(r.L / L - 1).max() < 3e-4 and np.abs(r.V[1:] - V[1:]).max() < 0.05
    assert np.abs(r.x[:, 0] - p['x_benzene']).max() < 5e-4 and np.abs(r.y[:, 0] - p['y_benzene']).max() < 5e-4
    assert r.Qc_kW == pytest.approx(d['duties']['condenser_kW'], rel=2e-4)
    assert r.Qr_kW == pytest.approx(d['duties']['reboiler_kW'], rel=2e-4)
    assert r.D == pytest.approx(d['products']['distillate_mol_s'], abs=5e-3)


def test_high_boilup_ratio_against_dwsim(feed):
    """DWSIM run with reflux ratio 3 and boil-up ratio 3 (D = 54.96 mol/s: the bottoms benzene drops to ~1e-4, the case
    where a global step scaling stalled). Compared on T, L, V and the duties (the DWSIM report has no compositions).
    Observed: T 2.4 mK, L and V 7e-5, Qc +6.2e-5, Qr +1.9e-5, D +1.4e-3 mol/s, 12 iterations.
    Plain Newton must converge on its own, without the continuation fallback."""
    d = json.loads((HERE / 'rigorous_column_rr3_boilup3.json').read_text())
    p = d['profile']
    col = RigorousColumn(30, 15, P0, reflux_ratio=3.0, boilup_ratio=3.0)
    r = col.solve(feed)
    assert r.converged and r.iterations <= 20
    assert np.abs(r.T - np.array(p['T_K'])).max() < 0.01
    L, V = np.array(p['L_mol_s']), np.array(p['V_mol_s'])
    assert np.abs(r.L / L - 1).max() < 3e-4 and np.abs(r.V[1:] / V[1:] - 1).max() < 3e-4
    assert r.Qc_kW == pytest.approx(d['duties']['condenser_kW'], rel=2e-4)
    assert r.Qr_kW == pytest.approx(d['duties']['reboiler_kW'], rel=2e-4)
    assert r.D == pytest.approx(d['products']['distillate_mol_s'], abs=5e-3)


def test_distillate_flow_specification_against_dwsim(feed):
    """DWSIM run with distillate flow 45 mol/s and boil-up ratio 2.5 (the distillate specification, first one not tied
    to the reflux ratio). Observed: T 1.0 mK, L 5.3e-5, V 7.4e-5, x 2.1e-5, y 1.6e-5, Qc +3.2e-5, Qr -1.3e-5, reflux
    -0.0056 mol/s, 7 iterations."""
    d = json.loads((HERE / 'rigorous_column_d45_boilup2p5.json').read_text())
    p = d['profile']
    r = RigorousColumn(30, 15, P0, distillate_flow=45.0, boilup_ratio=2.5).solve(feed)
    assert r.converged and r.iterations <= 15
    assert np.abs(r.T - np.array(p['T_K'])).max() < 0.005
    L, V = np.array(p['L_mol_s']), np.array(p['V_mol_s'])
    assert np.abs(r.L / L - 1).max() < 3e-4 and np.abs(r.V[1:] / V[1:] - 1).max() < 3e-4
    assert np.abs(r.x[:, 0] - p['x_benzene']).max() < 1e-4 and np.abs(r.y[:, 0] - p['y_benzene']).max() < 1e-4
    assert r.Qc_kW == pytest.approx(d['duties']['condenser_kW'], rel=2e-4)
    assert r.Qr_kW == pytest.approx(d['duties']['reboiler_kW'], rel=2e-4)
    assert r.B == pytest.approx(55.0, abs=1e-6)


def test_distillate_fraction_against_dwsim(feed):
    """DWSIM run with benzene mole fraction 0.98 in the distillate and B = 50 mol/s: DWSIM finds R = 2.2054 (110.27 /
    50) and thermo-sim 2.2053. This also fixes the DWSIM definition (mole fraction of the component in the distillate).
    Observed: T 1.1 mK, L 8.9e-5, V 1.4e-4, x 2.1e-5, y 3.0e-5, Qc +1.5e-5, Qr -1.1e-4, reflux -0.005 mol/s."""
    d = json.loads((HERE / 'rigorous_column_xd098_b50.json').read_text())
    p = d['profile']
    r = RigorousColumn(30, 15, P0, distillate_fraction=('benzene', 0.98), bottoms_flow=50.0).solve(feed)
    assert r.converged and r.iterations <= 20
    assert r.x[0, 0] == pytest.approx(0.98, abs=1e-9)
    assert np.abs(r.T - np.array(p['T_K'])).max() < 0.005
    L, V = np.array(p['L_mol_s']), np.array(p['V_mol_s'])
    assert np.abs(r.L / L - 1).max() < 3e-4 and np.abs(r.V[1:] / V[1:] - 1).max() < 4e-4
    assert np.abs(r.x[:, 0] - p['x_benzene']).max() < 1e-4 and np.abs(r.y[:, 0] - p['y_benzene']).max() < 1e-4
    assert r.Qc_kW == pytest.approx(d['duties']['condenser_kW'], rel=2e-4)
    assert r.Qr_kW == pytest.approx(d['duties']['reboiler_kW'], rel=3e-4)
    assert r.L[0] == pytest.approx(110.27, abs=0.02)


@pytest.mark.parametrize('kw', [
    dict(distillate_fraction=('benzene', 0.98), boilup_ratio=2.0),
    dict(distillate_fraction=('benzene', 0.99), reboiler_duty=3500.0),
    dict(distillate_fraction=('toluene', 0.02), bottoms_flow=50.0),           # same spec through the other component
])
def test_distillate_fraction_other_pairings(feed, kw):
    r = RigorousColumn(30, 15, P0, **kw).solve(feed)
    comp, val = kw['distillate_fraction']
    i = list(r.names).index(comp)
    assert r.converged
    assert r.x[0, i] == pytest.approx(val, abs=1e-9)
    assert abs(r.D + r.B - 100.0) < 1e-6 and abs(r.energy_balance_error_kW) < 1e-4


def test_unreachable_distillate_fraction_is_rejected(feed):
    """B = 45 leaves D = 55 and only 50 mol/s of benzene: x_D cannot exceed 50 / 55."""
    with pytest.raises(ValueError, match='cannot be reached'):
        RigorousColumn(30, 15, P0, distillate_fraction=('benzene', 0.95), bottoms_flow=45.0).solve(feed)
    with pytest.raises(ValueError, match='not in the feed'):
        RigorousColumn(30, 15, P0, distillate_fraction=('water', 0.5), bottoms_flow=50.0).solve(feed)


def test_bottoms_recovery_against_dwsim(feed):
    """DWSIM run with toluene recovery in the bottoms 0.95 (toluene leaving in the bottoms / toluene fed) and R = 3.
    Observed: T 0.8 mK, L 6.1e-5, V 8.2e-5, x 1.2e-5, Qc +4.0e-5, Qr -2.5e-5, D +6e-6 mol/s, reflux -3e-4 mol/s.
    The profile starts with a Newton step of ln-flow size ~1500: it converges only with the per-variable step limits
    and a stall criterion that tolerates the initial transient."""
    d = json.loads((HERE / 'rigorous_column_tolrec095_r3.json').read_text())
    p = d['profile']
    r = RigorousColumn(30, 15, P0, bottoms_recovery=('toluene', 0.95), reflux_ratio=3.0).solve(feed)
    assert r.converged and r.iterations <= 20
    assert r.B * r.x[-1, 1] / 50.0 == pytest.approx(0.95, abs=1e-9)
    assert np.abs(r.T - np.array(p['T_K'])).max() < 0.005
    L, V = np.array(p['L_mol_s']), np.array(p['V_mol_s'])
    assert np.abs(r.L / L - 1).max() < 3e-4 and np.abs(r.V[1:] / V[1:] - 1).max() < 3e-4
    assert np.abs(r.x[:, 0] - p['x_benzene']).max() < 1e-4
    assert r.Qc_kW == pytest.approx(d['duties']['condenser_kW'], rel=2e-4)
    assert r.Qr_kW == pytest.approx(d['duties']['reboiler_kW'], rel=2e-4)
    assert r.D == pytest.approx(d['products']['distillate_mol_s'], abs=5e-3)


def test_distillate_recovery_round_trip(feed, tutorial):
    """Benzene recovery and toluene recovery of the tutorial solution, imposed back, recover the tutorial profile."""
    _, base = tutorial
    rb = base.D * base.x[0, 0] / 50.0
    rt = base.B * base.x[-1, 1] / 50.0
    for kw in (dict(distillate_recovery=('benzene', rb), bottoms_flow=50.0),
               dict(reflux_ratio=3.0, bottoms_recovery=('toluene', rt)),
               dict(distillate_recovery=('benzene', rb), boilup_ratio=base.boilup_ratio)):
        r = RigorousColumn(30, 15, P0, **kw).solve(feed)
        assert r.converged
        assert np.abs(r.T - base.T).max() < 1e-4
        assert abs(r.Qc_kW - base.Qc_kW) < 1e-3 and abs(r.Qr_kW - base.Qr_kW) < 1e-3


@pytest.mark.parametrize('boilup', [2.0, 2.5, 3.0])
def test_benzene_recovery_with_boilup_ratio_is_solved(feed, boilup):
    """Cases DWSIM could not converge (benzene recovery 0.95 with boil-up ratio 2, 2.5, 3): the predictions are stored
    in reference_data/dwsim/pending_cases.json to be compared with another solver."""
    pend = json.loads((HERE / 'pending_cases.json').read_text())['cases']
    case = next(c for c in pend if c['specs']['boilup_ratio'] == boilup)
    r = RigorousColumn(30, 15, P0, distillate_recovery=('benzene', 0.95), boilup_ratio=boilup).solve(feed)
    assert r.converged
    assert r.D * r.x[0, 0] / 50.0 == pytest.approx(0.95, abs=1e-9)
    assert r.boilup_ratio == pytest.approx(boilup, abs=1e-8)
    assert r.D == pytest.approx(case['distillate_mol_s'], abs=2e-3)
    assert r.Qc_kW == pytest.approx(case['condenser_kW'], abs=0.05)
    assert r.Qr_kW == pytest.approx(case['reboiler_kW'], abs=0.05)
    assert abs(r.energy_balance_error_kW) < 1e-4


@pytest.mark.parametrize('fname, kw, key', [
    ('rigorous_column_tcond3535_b50.json', dict(stage_temperature=(1, 353.5), bottoms_flow=50.0), 'condenser'),
    ('rigorous_column_treb3825_r3.json', dict(stage_temperature=(30, 382.5), reflux_ratio=3.0), 'reboiler'),
])
def test_stage_temperature_against_dwsim(feed, fname, kw, key):
    """DWSIM runs with the temperature of the condenser (353.5 K, B = 50) and of the reboiler (382.5 K, R = 3) specified.
    Observed: T 1.3-1.7 mK, L 7e-5 to 8e-5, V 1.1e-4 to 1.2e-4, x 2e-5 to 6e-5, y 3e-5 to 4e-5, Qc 2e-5 to 5e-5,
    Qr 1e-5 to 1e-4; R = 2.1114 (DWSIM) and 2.1113, B = 51.4626 and 51.4626."""
    d = json.loads((HERE / fname).read_text())
    p = d['profile']
    r = RigorousColumn(30, 15, P0, **kw).solve(feed)
    st, Tv = kw['stage_temperature']
    assert r.converged and r.iterations <= 20
    assert r.T[st - 1] == pytest.approx(Tv, abs=1e-8)
    assert np.abs(r.T - np.array(p['T_K'])).max() < 0.005
    L, V = np.array(p['L_mol_s']), np.array(p['V_mol_s'])
    assert np.abs(r.L / L - 1).max() < 3e-4 and np.abs(r.V[1:] / V[1:] - 1).max() < 3e-4
    assert np.abs(r.x[:, 0] - p['x_benzene']).max() < 2e-4 and np.abs(r.y[:, 0] - p['y_benzene']).max() < 2e-4
    assert r.Qc_kW == pytest.approx(d['duties']['condenser_kW'], rel=2e-4)
    assert r.Qr_kW == pytest.approx(d['duties']['reboiler_kW'], rel=2e-4)
    assert r.B == pytest.approx(d['products']['bottoms_mol_s'], abs=2e-3)


@pytest.mark.parametrize('kw', [
    dict(stage_temperature=(10, 369.0), bottoms_flow=50.0),             # a tray takes the condenser side
    dict(stage_temperature=(10, 369.0), reflux_ratio=3.0),              # ... or the reboiler side
    dict(stage_temperature=(20, 372.0), boilup_ratio=2.5),
    dict(stage_temperature=(10, 369.0), reboiler_duty=3500.0),
])
def test_tray_temperature_specification(feed, kw):
    r = RigorousColumn(30, 15, P0, **kw).solve(feed)
    st, Tv = kw['stage_temperature']
    assert r.converged
    assert r.T[st - 1] == pytest.approx(Tv, abs=1e-8)
    assert abs(r.D + r.B - 100.0) < 1e-6 and abs(r.energy_balance_error_kW) < 1e-4


def test_stage_temperature_outside_the_boiling_range(feed):
    # above the heaviest boiling point nothing can reach it: error
    with pytest.raises(ValueError, match='above the boiling point of the heaviest'):
        RigorousColumn(30, 15, P0, stage_temperature=(30, 390.0), reflux_ratio=3.0).solve(feed)
    # below the lightest one only a minimum-boiling azeotrope can: warning, not an error
    with pytest.warns(RuntimeWarning, match='below the boiling point of the lightest'):
        RigorousColumn(30, 15, P0, stage_temperature=(1, 340.0), bottoms_flow=50.0)._prepare(feed)


# ----------------------------------------------------------------------------------------------------------------
# robustness of the initial estimate (found with benchmarks/column_bench.py)
# ----------------------------------------------------------------------------------------------------------------
def _polar_feed(database):
    from thermo_sim import METHODS
    return Stream('feed', fm=None, comp_mass=None, fn=0.1,
                  comp_mol={'acetone': 0.25, 'methanol': 0.25, 'ethanol': 0.25, 'water': 0.25}, V_frac=0.0, T=340.0,
                  P=P0, Tref=298.15, Pref=1.01325, psat_factor=None, gamma=None, component_data=database, kij=None,
                  method=METHODS['PR'], emit_warnings=False)


@pytest.mark.parametrize('x_water', [0.6, 0.9, 0.997])
def test_initial_bubble_point_of_water_rich_liquids(database, x_water):
    """The general saturation solver finds no bubble point for water-rich liquids with PR; the estimate must."""
    col = RigorousColumn(20, 10, P0, reflux_ratio=3.0, bottoms_flow=5.0)
    col._prepare(_polar_feed(database))
    names = list(col.th.names)
    x = np.full(4, (1.0 - x_water) / 3.0)
    x[names.index('water')] = x_water
    for T0 in (185.0, 340.0, 600.0):                      # also from a bad neighbouring-stage temperature
        T, y = col._bubble(P0, x, T0)
        assert 300.0 < T < 400.0
        assert y.shape == (4,) and np.all(np.isfinite(y)) and y.sum() == pytest.approx(1.0)


def test_initial_estimate_with_saturated_vapor_feed_is_finite(database, dwsim_method):
    """A vapor feed with R + 1 close to F / D leaves no vapor in the stripping section at constant molar overflow."""
    feed = Stream('feed', fm=None, comp_mass=None, fn=0.1, comp_mol={'benzene': 0.5, 'toluene': 0.5}, V_frac=1.0,
                  T=380.0, P=P0, Tref=298.15, Pref=1.01325, psat_factor=None, gamma=None, component_data=database,
                  kij=None, method=dwsim_method, emit_warnings=False)
    col = RigorousColumn(20, 10, P0, reflux_ratio=1.0, bottoms_flow=50.0)
    col._prepare(feed)
    u = col._initial()
    assert np.all(np.isfinite(u))
    assert np.all(np.isfinite(col._residual(u, col._thermo_all(u))))


def _petro006_feed():
    """Feed of petro-006 with the six pseudocomponents of the DWSIM 10.3.0 petroleum assistant (reference_data/dwsim/
    petro006_properties.json): 100 mol/s, 70 % vapor at 1.5 bar. Returns the stream, the component table and the data."""
    from thermo_sim.petroleum import Pseudocomponent, component_table, critical_volume, zc_from_omega
    ref = json.loads((Path(__file__).resolve().parents[1] / 'reference_data' / 'dwsim' /
                      'petro006_properties.json').read_text())
    K = 273.15
    cuts = []
    for name, x, tb, sg, mw, tc, pc, w in ref['pseudocomponents']['rows']:
        zc = float(zc_from_omega(w))
        cuts.append(Pseudocomponent(name, tb + K, sg, mw, tc + K, pc, w, zc,
                                    float(critical_volume(tc + K, pc * 1e5, zc)), 0.0, 0.0, x))
    table = component_table(cuts, cp_b1_scale=1e-4)
    names = [r.Component.lower() for r in table.itertuples()]

    def stream(x, vf, P):
        return Stream('s', fm=None, comp_mass=None, fn=0.1, comp_mol=dict(zip(names, map(float, x))), V_frac=vf,
                      T=450.0, P=P, Tref=298.15, Pref=1.01325, psat_factor=None, gamma=None, component_data=table,
                      kij=None, method=METHODS['PR'], emit_warnings=False)
    return stream, [c.mole_fraction for c in cuts], ref


def test_petroleum_pseudocomponent_properties_match_dwsim():
    """Feed flash and enthalpies of liquid and vapor at the distillate (108 to 152 C) and bottoms (331 to 416 C)
    conditions of a column of the six DWSIM pseudocomponents agree with DWSIM 10.3.0 (relative 1e-4 or better)."""
    stream, z, ref = _petro006_feed()
    f = stream(z, ref['feed_flash']['vapor_fraction'], ref['feed_flash']['P_bar'])
    assert f.T - 273.15 == pytest.approx(ref['feed_flash']['T_C'], abs=0.02)
    assert f._props.H_total_mix == pytest.approx(ref['feed_flash']['molar_enthalpy_kJ_per_kmol'], rel=1e-4)
    for st in ref['streams']:
        s = stream(st['x'], st['vapor_fraction'], st['P_bar'])
        if st['T_C'] is not None:
            assert s.T - 273.15 == pytest.approx(st['T_C'], abs=0.01), st['name']
        assert s._props.H_total_mix == pytest.approx(st['H_kJ_per_kmol'], rel=1e-4, abs=5.0), st['name']


def test_bottoms_continuation_for_a_split_far_from_the_natural_cut():
    """Six DWSIM 10.3.0 pseudocomponents (petro-006 of the benchmark, TBP 30-500 C): with 20 mol/s of bottoms, less than
    the heavy cuts hold, plain Newton from the initial estimate fails (so does DWSIM, in 200 iterations) while the
    solution exists: it is found by moving the bottoms flow from 30 mol/s, where Newton converges, down to 20."""
    stream, z, _ = _petro006_feed()
    feed = stream(z, 0.7, 1.5)
    assert feed.T == pytest.approx(540.18, abs=0.05)                 # DWSIM: 267.018 C
    col = RigorousColumn(25, 11, 1.5, reflux_ratio=1.5, bottoms_flow=30.0, pressure_drop=0.3)
    assert col.solve(feed).method_used == 'newton'                    # the neighbouring split is easy
    col = RigorousColumn(25, 11, 1.5, reflux_ratio=1.5, bottoms_flow=20.0, pressure_drop=0.3)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r0 = col.solve(feed)                                              # whichever path solves it on this platform
    print('bottoms 20 mol/s solved by', r0.method_used, 'in', r0.iterations, 'iterations;', r0.notes)    # pytest -rP
    assert r0.converged and r0.residual < 1e-8 and r0.B == pytest.approx(20.0)
    assert abs(r0.energy_balance_error_kW) < 1e-4
    assert r0.Qc_kW == pytest.approx(15842.0, rel=2e-4) and r0.Qr_kW == pytest.approx(12829.0, rel=2e-4)
    # which attempt solves the column (second start, patient pass) depends on the BLAS build; to test the continuation
    # itself the first three Newton calls (two starts and the patient pass of solve()) are made to fail, as in the draw
    # continuation test; if solve() gets another attempt before the continuation, raise the 3
    col = RigorousColumn(25, 11, 1.5, reflux_ratio=1.5, bottoms_flow=20.0, pressure_drop=0.3)
    orig, calls = col._newton, []

    def failing_first(u, quiet=False, tol=None):
        calls.append(1)
        out = orig(u, quiet=quiet, tol=tol)
        return out[:4] + (False,) if len(calls) <= 3 else out
    col._newton = failing_first
    with pytest.warns(RuntimeWarning, match='continuation in the bottoms flow'):
        r = col.solve(feed)
    assert r.converged and r.residual < 1e-8 and 'bottoms continuation' in r.method_used
    assert r.B == pytest.approx(20.0) and r.D == pytest.approx(80.0)
    assert abs(r.energy_balance_error_kW) < 1e-4
    assert r.Qc_kW == pytest.approx(15842.0, rel=2e-4) and r.Qr_kW == pytest.approx(12829.0, rel=2e-4)