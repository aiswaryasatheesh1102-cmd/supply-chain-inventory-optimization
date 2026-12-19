"""Unit tests for the maths and the simulation invariants. Run: pytest -q"""
import math

import numpy as np
import pytest

from src import abc_xyz, config as C, inventory_policy as ip, policies
from src.data_io import load_data
from src.generate_data import generate
from src.simulation import build_sim_inputs, simulate


@pytest.fixture(scope="module")
def data():
    if not (C.DATA_DIR / "daily_demand.csv").exists():
        generate()
    return load_data()


def test_eoq_known_value():
    # sqrt(2 * 3650 * 1000 / (0.22 * 100)) = 576.0
    assert ip.eoq(3650, 1000, 100, 0.22) == pytest.approx(576.0, abs=0.1)


def test_safety_stock_zero_without_variability():
    assert ip.safety_stock(10, 0, 5, 0, 0.95) == 0


def test_safety_stock_matches_formula():
    z = 1.6449  # 95%
    expected = z * math.sqrt(4 * 3 ** 2 + 20 ** 2 * 1 ** 2)
    assert ip.safety_stock(20, 3, 4, 1, 0.95) == pytest.approx(expected, rel=1e-3)


def test_higher_service_level_needs_more_safety_stock():
    assert ip.safety_stock(20, 5, 7, 2, 0.98) > ip.safety_stock(20, 5, 7, 2, 0.90)


def test_order_qty_respects_pack_and_moq():
    q = ip.round_order_qty(37, case_pack=12, moq=48)
    assert q == 48 and q % 12 == 0
    q = ip.round_order_qty(130, case_pack=12, moq=24)
    assert q == 132


def test_abc_shares_sum_to_one(data):
    cls = abc_xyz.classify(data)
    assert cls["rev_share"].sum() == pytest.approx(1.0)
    assert set(cls["abc"]) == {"A", "B", "C"}
    assert cls.loc[cls["abc"] == "A", "rev_share"].sum() >= 0.80


def test_simulation_conserves_demand_and_is_deterministic(data):
    cls = abc_xyz.classify(data)
    sim = build_sim_inputs(data)
    fn = policies.make_optimized_fn(data, cls)
    a = simulate(data, sim, fn, C.FY1_END, C.N_DAYS)
    b = simulate(data, sim, fn, C.FY1_END, C.N_DAYS)
    assert np.allclose(a["demanded"], a["sold"] + a["lost_units"])
    assert (a["avg_on_hand"] >= 0).all()
    assert a["fill_rate"].between(0, 1).all()
    assert a.equals(b)


def test_policies_face_identical_demand(data):
    cls = abc_xyz.classify(data)
    sim = build_sim_inputs(data)
    a = simulate(data, sim, policies.make_uniform_fn(data, *C.UNIFORM_BASELINE), C.FY1_END, C.N_DAYS)
    b = simulate(data, sim, policies.make_optimized_fn(data, cls), C.FY1_END, C.N_DAYS)
    assert np.allclose(a["demanded"], b["demanded"])


def test_policy_only_sees_demand_before_the_review_day():
    """The history handed to a policy must be exactly the 90 days *before* day t (no look-ahead)."""
    data = load_data()
    sim = build_sim_inputs(data)
    checked = []

    def spy(i, t, hist):
        assert np.array_equal(hist, data.demand[i, t - C.LOOKBACK_DAYS:t])
        checked.append(t)
        return 10, 10

    simulate(data, sim, spy, C.FY1_END, C.FY1_END + 60)
    assert len(checked) > 0
