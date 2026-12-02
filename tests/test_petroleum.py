"""Petroleum characterization against the pseudocomponents of the DWSIM distillate tutorial (script route).

Reference: reference_data/dwsim/petroleum_distillate_cuts.json (TBP curve, nine cuts, constant Watson K 11.8).
Every constant is compared to the digits DWSIM prints; the mole fractions of the feed to 1e-8. The ideal-cut molar
flows of the tutorial (light gas oil 29.6, kerosene 83.5, diesel 90.3 mol/s for 60 kg/s) follow from them.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from thermo_sim.petroleum import (characterize_tbp, cp_ideal_gas_kesler_lee, critical_volume, monotone_interpolate, mw_riazi, omega_lee_kesler,
                                  sg_from_watson, watson_k, zc_from_omega)

REF = json.loads((Path(__file__).resolve().parent.parent / 'reference_data' / 'dwsim'
                  / 'petroleum_distillate_cuts.json').read_text())
INP = REF['inputs']


@pytest.fixture(scope='module')
def cuts():
    return characterize_tbp(INP['tbp_volume_percent'], INP['tbp_C'], INP['cut_points_C'], watson_k=INP['watson_k'])


def test_nine_cuts_with_dwsim_names(cuts):
    assert [c.name for c in cuts] == [r['name'] for r in REF['pseudocomponents']]


@pytest.mark.parametrize('i', range(9))
def test_constants_match_dwsim(cuts, i):
    c, r = cuts[i], REF['pseudocomponents'][i]
    assert c.MW == pytest.approx(r['MW'], rel=5e-6)  # DWSIM prints six digits
    assert c.Tc - 273.15 == pytest.approx(r['Tc_C'], abs=1e-3)
    assert c.Pc == pytest.approx(r['Pc_bar'], rel=2e-5)
    assert c.omega == pytest.approx(r['omega'], abs=1e-6)
    assert c.Zc == pytest.approx(r['Zc'], abs=2e-6)
    # DWSIM computes Vc = Zc R Tc / Pc with R = 8314 J/(kmol K)
    assert float(critical_volume(c.Tc, c.Pc * 1e5, c.Zc, R=8314.0)) == pytest.approx(r['Vc_m3_kmol'], rel=5e-6)


def test_feed_mole_fractions_match_dwsim(cuts):
    x = np.array([c.mole_fraction for c in cuts])
    assert x.sum() == pytest.approx(1.0, abs=1e-14)
    assert x == pytest.approx([r['mole_fraction'] for r in REF['pseudocomponents']], abs=1e-8)


def test_ideal_cut_rates_of_the_tutorial(cuts):
    """Mass 60 kg/s -> molar flow of each cut; the tutorial gives the rates of an ideal cut by boiling range."""
    mass = np.array([c.mass_fraction for c in cuts]) * 60.0
    mol = mass / np.array([c.MW for c in cuts]) * 1000.0                  # mol/s
    tb = np.array([c.Tb for c in cuts]) - 273.15
    cut = lambda lo, hi: mol[(tb >= lo) & (tb < hi)].sum()
    ideal = REF['tutorial_ideal_cut_rates_mol_s']
    assert cut(360, 2000) == pytest.approx(ideal['light_gas_oil_above_360C'], abs=0.05)
    assert cut(175, 245) == pytest.approx(ideal['kerosene_175_to_245C'], abs=0.05)
    assert cut(245, 360) == pytest.approx(ideal['diesel_245_to_360C'], abs=0.05)


def test_zc_is_linear_in_omega_and_vc_follows_from_it():
    assert float(zc_from_omega(0.0)) == pytest.approx(0.291)
    assert float(zc_from_omega(1.0)) == pytest.approx(0.211)
    assert float(critical_volume(500.0, 30e5, 0.27, R=8314.0)) == pytest.approx(0.27 * 8314.0 * 500.0 / 30e5)


def test_zc_of_dwsim_uses_R_8314():
    """Consistency of the reference data: Zc = Pc Vc / (R Tc) with the DWSIM gas constant."""
    for r in REF['pseudocomponents']:
        zc = r['Pc_bar'] * 1e5 * r['Vc_m3_kmol'] / (8314.0 * (r['Tc_C'] + 273.15))
        assert zc == pytest.approx(r['Zc'], abs=2e-6)


# ---------------------------------------------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------------------------------------------
def test_monotone_interpolation_passes_through_the_data_and_stays_monotone():
    x, y = np.array(INP['tbp_volume_percent'], float), np.array(INP['tbp_C'], float)
    assert monotone_interpolate(x, y, x) == pytest.approx(y, abs=1e-12)
    xs = np.linspace(0, 100, 2001)
    ys = monotone_interpolate(x, y, xs)
    assert np.all(np.diff(ys) >= -1e-12)
    assert ys.min() >= y.min() - 1e-12 and ys.max() <= y.max() + 1e-12


def test_monotone_interpolation_of_a_straight_line_is_exact_and_flat_data_does_not_overshoot():
    assert monotone_interpolate([0, 1, 2, 4], [1, 3, 5, 9], [0.5, 3.0]) == pytest.approx([2.0, 7.0], abs=1e-12)
    ys = monotone_interpolate([0, 1, 2, 3], [0, 0, 1, 1], np.linspace(0, 3, 301))
    assert ys.min() >= 0 and ys.max() <= 1


def test_watson_factor_round_trip():
    tb = np.array([330.0, 450.0, 600.0])
    assert watson_k(tb, sg_from_watson(tb, 11.8)) == pytest.approx(11.8, rel=1e-14)


def test_given_sg_replaces_the_watson_factor():
    sg = [0.72, 0.75, 0.78, 0.80, 0.82, 0.84, 0.86, 0.88, 0.90]
    out = characterize_tbp(INP['tbp_volume_percent'], INP['tbp_C'], INP['cut_points_C'], sg=sg)
    assert [c.sg for c in out] == pytest.approx(sg)
    assert out[0].MW == pytest.approx(float(mw_riazi(out[0].Tb, 0.72)))
    assert sum(c.mole_fraction for c in out) == pytest.approx(1.0)


def test_heavier_cuts_have_higher_constants_and_acentric_factors(cuts):
    for key in ('Tb', 'MW', 'Tc', 'omega'):
        v = [getattr(c, key) for c in cuts]
        assert v == sorted(v)
    assert [c.Pc for c in cuts] == sorted((c.Pc for c in cuts), reverse=True)


def test_acentric_factor_of_a_known_compound():
    """Lee-Kesler omega of n-octane (Tc 568.7 K, Pc 24.9 bar, Tb 398.8 K) is close to the tabulated 0.399."""
    assert float(omega_lee_kesler(568.7, 24.9e5, 398.8)) == pytest.approx(0.399, abs=0.01)


@pytest.mark.parametrize('kw', [dict(cut_points_C=[36]), dict(cut_points_C=[80, 36, 120])])
def test_bad_cut_points_are_rejected(kw):
    with pytest.raises(ValueError):
        characterize_tbp(INP['tbp_volume_percent'], INP['tbp_C'], **kw)


def test_sg_length_must_match_the_cuts():
    with pytest.raises(ValueError, match='one value per cut'):
        characterize_tbp(INP['tbp_volume_percent'], INP['tbp_C'], INP['cut_points_C'], sg=[0.8, 0.8])


# ---------------------------------------------------------------------------------------------------------------
# ideal-gas heat capacity (Kesler-Lee)
# ---------------------------------------------------------------------------------------------------------------
def _pure_fluid(name):
    CP = pytest.importorskip('CoolProp.CoolProp')
    Tb = CP.PropsSI('T', 'P', 101325, 'Q', 0, name)
    sg = CP.PropsSI('D', 'T', 288.706, 'P', 101325, name) / 999.0
    return CP, (1.8 * Tb) ** (1 / 3) / sg, CP.PropsSI('acentric', name)


@pytest.mark.parametrize('name, tol', [('n-Hexane', 0.04), ('n-Octane', 0.04), ('n-Decane', 0.04),
                                       ('n-Dodecane', 0.04), ('Toluene', 0.05), ('Benzene', 0.05),
                                       ('Cyclohexane', 0.10), ('o-Xylene', 0.05)])
@pytest.mark.parametrize('T', [350.0, 450.0, 600.0])
def test_kesler_lee_cp_against_coolprop_ideal_gas(name, tol, T):
    """The correlation reproduces the ideal-gas Cp of pure hydrocarbons within its known accuracy."""
    CP, Kw, w = _pure_fluid(name)
    ref = CP.PropsSI('Cp0mass', 'T', T, 'P', 101325, name) / 1000.0
    assert float(cp_ideal_gas_kesler_lee(Kw, w, T)) == pytest.approx(ref, rel=tol)


def test_dwsim_form_of_the_b1_coefficient_misses_naphthenes():
    """With B1 scaled 1e-4 (as coded in DWSIM 10.x) cyclohexane is about 20% low, which is why thermo-sim keeps
    1e-3 by default and offers the other value only to reproduce DWSIM."""
    CP, Kw, w = _pure_fluid('Cyclohexane')
    ref = CP.PropsSI('Cp0mass', 'T', 400.0, 'P', 101325, 'Cyclohexane') / 1000.0
    assert abs(float(cp_ideal_gas_kesler_lee(Kw, w, 400.0, b1_scale=1e-4)) / ref - 1.0) > 0.15
    assert abs(float(cp_ideal_gas_kesler_lee(Kw, w, 400.0)) / ref - 1.0) < 0.10


def test_kesler_lee_cp_only_differs_through_b1():
    a = float(cp_ideal_gas_kesler_lee(11.8, 0.3, 400.0))
    b = float(cp_ideal_gas_kesler_lee(11.8, 0.3, 400.0, b1_scale=1e-4))
    assert a != b
    assert float(cp_ideal_gas_kesler_lee(11.8, 0.3, 400.0, b1_scale=1e-3)) == a
    c = ((12.8 - 11.8) * (10.0 - 11.8) / (10.0 * 0.3)) ** 2
    assert a - b == pytest.approx(c * (3.434 - 7.14 * 0.3) * (1e-3 - 1e-4) * 400.0, rel=1e-12)


# ---------------------------------------------------------------------------------------------------------------
# the feed of the DWSIM tutorial: nine pseudocomponents, 250 C, 2 bar, Peng-Robinson
# ---------------------------------------------------------------------------------------------------------------
FEED = json.loads((Path(__file__).resolve().parent.parent / 'reference_data' / 'dwsim'
                   / 'petroleum_distillate_feed_flash.json').read_text())


def _feed_stream(cuts, b1_scale):
    from thermo_sim import METHODS, Stream
    from thermo_sim.petroleum import component_table
    cd = component_table(cuts, cp_b1_scale=b1_scale)
    z = {r.Component.lower(): c.mole_fraction for r, c in zip(cd.itertuples(), cuts)}
    s = Stream('feed', fm=None, comp_mass=None, fn=FEED['molar_flow_mol_s'] / 1000.0, comp_mol=z, V_frac=None,
               T=FEED['T_K'], P=FEED['P_bar'], Tref=298.15, Pref=1.01325, psat_factor=None, gamma=None,
               component_data=cd, kij=None, method=METHODS['PR'].but(R=8.314), emit_warnings=False)
    return s, cd


def test_component_table_cp_polynomial_is_the_correlation(cuts):
    from thermo_sim.petroleum import component_table, watson_k
    for b1 in (1e-3, 1e-4):
        cd = component_table(cuts, cp_b1_scale=b1)
        for T in (250.0, 523.15, 1500.0):
            for (_, r), c in zip(cd.iterrows(), cuts):
                cp = r['A_Cp_Gas'] + r['B_Cp_Gas'] * T + r['C_Cp_Gas'] * T ** 2
                want = float(cp_ideal_gas_kesler_lee(watson_k(c.Tb, c.sg), c.omega, T, b1_scale=b1)) * c.MW
                assert cp == pytest.approx(want, rel=1e-9)


def test_feed_flash_against_dwsim(cuts):
    """Equilibrium (vapor fraction, compositions) and enthalpies of the tutorial feed. The Cp is the DWSIM form."""
    s, cd = _feed_stream(cuts, 1e-4)
    pr = s.props
    assert str(pr.phase) == 'two_phase'
    assert float(pr.V_frac) == pytest.approx(FEED['vapor_mole_fraction'], abs=1e-4)
    assert np.asarray(pr.yi) == pytest.approx(FEED['y'], abs=2e-5)
    assert np.asarray(pr.xi) == pytest.approx(FEED['x'], abs=3e-5)
    assert float(pr.H_total_mix) == pytest.approx(FEED['mixture']['molar_enthalpy_kJ_kmol'], rel=1e-4)
    mw = cd['MM'].to_numpy()
    assert np.asarray(pr.yi) @ mw == pytest.approx(FEED['vapor']['MW'], rel=1e-4)
    assert np.asarray(pr.xi) @ mw == pytest.approx(FEED['liquid']['MW'], rel=1e-4)


def test_feed_phase_enthalpies_and_ideal_gas_cp_against_dwsim(cuts):
    from thermo_sim.stage_thermo import StageThermo
    s, cd = _feed_stream(cuts, 1e-4)
    th = StageThermo(s)
    y, x = np.asarray(s.props.yi), np.asarray(s.props.xi)
    assert th.h_vapor(FEED['T_K'], FEED['P_bar'], y) == pytest.approx(FEED['vapor']['molar_enthalpy_kJ_kmol'], rel=1e-4)
    assert th.h_liquid(FEED['T_K'], FEED['P_bar'], x) == pytest.approx(FEED['liquid']['molar_enthalpy_kJ_kmol'], rel=1e-4)
    cp_i = cd['A_Cp_Gas'] + cd['B_Cp_Gas'] * FEED['T_K'] + cd['C_Cp_Gas'] * FEED['T_K'] ** 2      # J/(mol K)
    cp_vap = float(y @ cp_i.to_numpy()) / float(y @ cd['MM'].to_numpy())                         # kJ/(kg K)
    assert cp_vap == pytest.approx(FEED['vapor']['ideal_gas_cp_kJ_kg_K'], rel=1e-4)


def test_cp_variant_changes_enthalpy_not_equilibrium(cuts):
    """The Cp form moves the enthalpy by a few percent (about 3% here) but not the phase equilibrium."""
    s4, _ = _feed_stream(cuts, 1e-4)
    s3, _ = _feed_stream(cuts, 1e-3)
    assert float(s3.props.V_frac) == pytest.approx(float(s4.props.V_frac), abs=1e-12)
    assert np.asarray(s3.props.yi) == pytest.approx(np.asarray(s4.props.yi), abs=1e-12)
    ratio = float(s3.props.H_total_mix) / float(s4.props.H_total_mix)
    assert 1.02 < ratio < 1.05


# ----------------------------------------------------------------------------------------------------------------
# Rigorous column with the nine pseudocomponents (DWSIM 10.3.0, Naphtali-Sandholm, no side draws)
# ----------------------------------------------------------------------------------------------------------------
COL = json.loads((Path(__file__).resolve().parent.parent / 'reference_data' / 'dwsim'
                  / 'rigorous_column_pseudocomponents_part1.json').read_text())


@pytest.fixture(scope='module')
def column_result(cuts):
    from thermo_sim.unitops.column import RigorousColumn
    s, _ = _feed_stream(cuts, 1e-4)
    i = COL['inputs']
    col = RigorousColumn(i['n_stages'], i['feed_stage'], i['P_top_bar'], reflux_ratio=i['reflux_ratio'],
                         bottoms_flow=i['bottoms_mol_s'], pressure_drop=i['pressure_drop_bar'], max_iter=300)
    return col.solve(s)


def test_column_pseudocomponents_converges_with_pressure_profile(column_result):
    r = column_result
    assert r.converged
    assert r.P[0] == pytest.approx(1.5) and r.P[-1] == pytest.approx(2.0)
    assert np.all(np.diff(r.P) > 0)                                  # linear profile, top to bottom


def test_column_pseudocomponents_temperature_profile_and_duties(column_result):
    r = column_result
    assert r.T - 273.15 == pytest.approx(COL['T_C'], abs=0.05)
    assert r.D == pytest.approx(COL['D_mol_s'], rel=1e-5)
    assert r.Qc_kW == pytest.approx(COL['Qc_kW'], rel=1e-4)
    assert r.Qr_kW == pytest.approx(COL['Qr_kW'], rel=1e-4)


def test_column_pseudocomponents_flows_compositions_and_k_values(column_result):
    r = column_result
    Lc = np.asarray(COL['L_mol_s_by_component'])
    Vc = np.asarray(COL['V_mol_s_by_component'])
    # DWSIM stops at its own tolerance: flows agree to 5e-5 (relative), mole fractions to 2.1e-4 (absolute)
    assert r.L == pytest.approx(Lc.sum(axis=1), rel=2e-4)
    assert r.V[1:] == pytest.approx(Vc.sum(axis=1)[1:], rel=2e-4)
    assert r.x == pytest.approx(np.asarray(COL['x']), abs=3e-4)
    assert r.y[1:] == pytest.approx(np.asarray(COL['y'])[1:], abs=3e-4)


# ----------------------------------------------------------------------------------------------------------------
# The same column with two liquid side draws (kerosene on stage 6, diesel on stage 11)
# ----------------------------------------------------------------------------------------------------------------
SIDE = json.loads((Path(__file__).resolve().parent.parent / 'reference_data' / 'dwsim'
                   / 'rigorous_column_pseudocomponents_side_draws.json').read_text())


@pytest.fixture(scope='module')
def side_result(cuts):
    from thermo_sim.unitops.column import RigorousColumn
    s, _ = _feed_stream(cuts, 1e-4)
    i = SIDE['inputs']
    col = RigorousColumn(i['n_stages'], i['feed_stage'], i['P_top_bar'], reflux_ratio=i['reflux_ratio'],
                         bottoms_flow=i['bottoms_mol_s'], pressure_drop=i['pressure_drop_bar'],
                         side_draws=[tuple(d) for d in i['side_draws']], max_iter=300)
    return col.solve(s)


def test_side_draws_converge(side_result):
    r = side_result
    assert r.converged
    assert r.method_used in ('newton', 'draw continuation')   # which one depends on rounding in the initial estimate
    assert abs(r.energy_balance_error_kW) < 1e-5


def test_continuation_in_the_draws_is_reported(cuts, monkeypatch):
    """When plain Newton fails the continuation is used and the user is told (warning, notes, method_used)."""
    from thermo_sim.unitops.column import RigorousColumn
    s, _ = _feed_stream(cuts, 1e-4)
    i = SIDE['inputs']
    col = RigorousColumn(i['n_stages'], i['feed_stage'], i['P_top_bar'], reflux_ratio=i['reflux_ratio'],
                         bottoms_flow=i['bottoms_mol_s'], pressure_drop=i['pressure_drop_bar'],
                         side_draws=[tuple(d) for d in i['side_draws']], max_iter=300)
    orig, calls = col._newton, []

    def failing_first(u, quiet=False, tol=None):
        calls.append(1)
        out = orig(u, quiet=quiet, tol=tol)
        return out[:4] + (False,) if len(calls) <= 3 else out      # both starts and the patient pass fail, then the continuation runs

    monkeypatch.setattr(col, '_newton', failing_first)
    with pytest.warns(RuntimeWarning, match='continuation'):
        r = col.solve(s)
    assert r.converged and r.method_used == 'draw continuation'
    assert any('continuation' in n for n in r.notes)
    assert r.T - 273.15 == pytest.approx(SIDE['T_C'], abs=0.01)


def test_side_draws_profiles_and_duties_against_dwsim(side_result):
    r = side_result
    assert r.T - 273.15 == pytest.approx(SIDE['T_C'], abs=0.01)
    assert r.L == pytest.approx(SIDE['L_total_mol_s'], rel=2e-4)
    assert r.V[1:] == pytest.approx(SIDE['V_total_mol_s'][1:], rel=2e-4)
    assert r.Qc_kW == pytest.approx(SIDE['Qc_kW'], rel=1e-4)
    assert r.Qr_kW == pytest.approx(SIDE['Qr_kW'], rel=1e-4)
    assert r.x == pytest.approx(np.asarray(SIDE['x']), abs=3e-4)
    assert r.y[1:] == pytest.approx(np.asarray(SIDE['y'])[1:], abs=3e-4)


def test_side_draws_streams(side_result):
    r = side_result
    assert len(r.side_streams) == 2 and r.side_draws == [(6, 83.5), (11, 90.3)]
    for s, (stage, flow) in zip(r.side_streams, r.side_draws):
        assert float(s.fn) * 1000.0 == pytest.approx(flow)
        assert float(s.T) == pytest.approx(r.T[stage - 1])
        assert float(s.P) == pytest.approx(r.P[stage - 1])
        assert np.asarray(s.z) == pytest.approx(r.x[stage - 1], abs=1e-12)
    # the products close the mass balance with the feed
    total = r.D + r.B + sum(f for _, f in r.side_draws)
    assert total == pytest.approx(355.693, rel=1e-9)


@pytest.mark.parametrize('kw', [dict(side_draws=[(1, 10.0)]), dict(side_draws=[(20, 10.0)]), dict(side_draws=[(5, -1.0)]),
                                dict(side_draws=[(5, 1.0), (5, 2.0)]), dict(side_draws=[5])])
def test_side_draw_guards(kw):
    from thermo_sim.unitops.column import RigorousColumn
    with pytest.raises(ValueError):
        RigorousColumn(20, 11, 1.5, reflux_ratio=3.0, bottoms_flow=29.0, **kw)


def test_component_table_rejects_a_template_without_the_needed_columns(cuts):
    from thermo_sim.database import load_database
    from thermo_sim.petroleum import component_table
    tpl = load_database().rename(columns={'hf_298_k': 'hf_renamed'})
    with pytest.raises(KeyError, match='hf_298_k'):
        component_table(cuts, template=tpl)


def test_component_table_zeroes_every_higher_order_cp_coefficient(cuts):
    """A database with more Cp polynomial columns than A..G (here H) must not leave NaN in them."""
    from thermo_sim.database import load_database
    from thermo_sim.petroleum import component_table
    tpl = load_database().copy()
    tpl['H_Cp_Gas'] = np.nan
    cols = list(tpl.columns)
    cols.insert(cols.index('G_Cp_Gas') + 1, cols.pop(cols.index('H_Cp_Gas')))
    cd = component_table(cuts, cp_b1_scale=1e-4, template=tpl[cols])
    for letter in 'DEFGH':
        assert (cd[f'{letter}_Cp_Gas'] == 0.0).all()
    s, _ = _feed_stream(cuts, 1e-4)
    from thermo_sim import METHODS, Stream
    z = {r.Component.lower(): c.mole_fraction for r, c in zip(cd.itertuples(), cuts)}
    s8 = Stream('feed', fm=None, comp_mass=None, fn=0.355693, comp_mol=z, V_frac=None, T=523.15, P=2.0, Tref=298.15,
                Pref=1.01325, psat_factor=None, gamma=None, component_data=cd, kij=None,
                method=METHODS['PR'].but(R=8.314), emit_warnings=False)
    assert float(s8.props.H_total_mix) == pytest.approx(float(s.props.H_total_mix), rel=1e-12)