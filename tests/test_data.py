"""Self-checks. Run from the project root:  python -m pytest -q tests

NumPy tests cover the generator / validator / heuristic. Torch tests are in test_model.py.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrptw.generator import (GenConfig, count_overlap, generate_dataset,  # noqa: E402
                             generate_dataset_fast, get_instance, split_seed)
from vrptw.heuristics import nearest_neighbour  # noqa: E402
from vrptw.local_search import local_search  # noqa: E402
from vrptw.validator import validate_solution  # noqa: E402


def test_generator_reference_routes_are_feasible():
    data = generate_dataset(120, seed=7, keep_routes=True)
    for i in range(120):
        res = validate_solution(get_instance(data, i), data["ref_routes"][i])
        assert res["feasible"], res["violations"]
        assert abs(res["distance"] - data["ref_distance"][i]) < 1e-9
    cust = data["due"][:, 1:], data["ready"][:, 1:]
    assert (cust[0] >= cust[1]).all() and (cust[1] >= 0).all() and (cust[0] <= 3.0).all()


def test_validator_detects_violations():
    data = generate_dataset(1, seed=3, keep_routes=True)
    inst, routes = get_instance(data, 0), data["ref_routes"][0]
    assert validate_solution(inst, routes)["feasible"]
    assert not validate_solution(inst, routes[:-1])["feasible"]                 # customers missing
    assert not validate_solution(inst, routes + [routes[0][:1]])["feasible"]    # served twice
    assert not validate_solution(inst, [sum(routes, [])])["feasible"]           # capacity
    late = dict(inst, due=np.where(np.arange(21) > 0, 0.0, inst["due"]))
    assert not validate_solution(late, routes)["feasible"]                      # time windows


def test_nearest_neighbour_is_feasible():
    data = generate_dataset(60, seed=11)
    for i in range(60):
        inst = get_instance(data, i)
        assert validate_solution(inst, nearest_neighbour(inst))["feasible"]




def test_solomon_profile_is_feasible_and_has_both_time_regimes():
    cfg = GenConfig(n_customers=50, capacity=50.0, profile="solomon")
    data = generate_dataset(120, split_seed("val", 1), cfg, keep_routes=True)
    assert set(np.unique(data["horizon"])) == {2.4, 12.0}
    for i in range(120):
        inst = get_instance(data, i)
        assert validate_solution(inst, data["ref_routes"][i])["feasible"]
        assert validate_solution(inst, nearest_neighbour(inst))["feasible"]


@pytest.mark.parametrize("make", [generate_dataset, generate_dataset_fast])
def test_solomon2_profile(make):
    cfg = GenConfig(n_customers=40, capacity=50.0, profile="solomon2")
    assert cfg.cluster_params()[0] == 4                       # about n / 10 clusters
    data = make(720, split_seed("train", 9, 1), cfg, keep_routes=True)
    assert sorted(np.unique(data["pattern"])) == [0, 1, 2]    # uniform, clustered, mixed
    assert sorted(np.unique(data["no_window"])) == [0.0, 0.25, 0.5, 0.75]
    free = (data["ready"][:, 1:] == 0) & (data["due"][:, 1:] == data["horizon"][:, None])
    for level in (0.0, 0.25, 0.5, 0.75):                      # share of customers without a window
        assert abs(free[data["no_window"] == level].mean() - level) < 0.03
    for i in range(0, 720, 3):
        inst = get_instance(data, i)
        assert validate_solution(inst, data["ref_routes"][i])["feasible"]
        assert validate_solution(inst, nearest_neighbour(inst))["feasible"]


@pytest.mark.parametrize("make", [generate_dataset, generate_dataset_fast])
def test_solomon3_profile(make):
    from vrptw.generator import TIME_REGIMES
    cfg = GenConfig(n_customers=40, capacity=50.0, profile="solomon3")
    assert len(cfg.combos()) == 192
    data = make(768, split_seed("train", 9, 1), cfg, keep_routes=True)
    names = [TIME_REGIMES[r] for r in np.unique(data["regime"])]
    assert names == ["R", "C", "R2", "C2"]                    # type 1 and type 2
    for name, scale in (("R", 1.0), ("C", 1.0), ("R2", 5.0), ("C2", 3.5)):
        assert (data["capacity"][data["regime"] == TIME_REGIMES.index(name)] == 50.0 * scale).all()
    random = data["window_mode"] == 1
    assert abs(random.mean() - 0.25) < 0.01                   # 48 of the 192 combinations
    assert set(np.unique(data["regime"][random])) == {TIME_REGIMES.index("R"),
                                                      TIME_REGIMES.index("R2")}
    assert 1 not in data["pattern"][random]                   # never on clustered instances
    for i in range(0, 768, 2):
        inst = get_instance(data, i)
        check = validate_solution(inst, data["ref_routes"][i])
        assert check["feasible"]
        assert abs(check["distance"] - data["ref_distance"][i]) < 1e-9
        assert check["n_vehicles"] == data["ref_vehicles"][i]
        assert validate_solution(inst, nearest_neighbour(inst))["feasible"]
    # every customer of a random-window instance can be served by its own vehicle
    d0 = np.linalg.norm(data["coords"][:, 1:] - data["coords"][:, :1], axis=-1)
    begin = np.maximum(d0, data["ready"][:, 1:])
    ok = (begin <= data["due"][:, 1:] + 1e-12) & (
        begin + data["service"][:, 1:] + d0 <= data["horizon"][:, None] + 1e-12)
    assert ok[random].all()


def test_random_windows_do_not_follow_position():
    """With reference windows a customer's nearest neighbour in space is somewhat
    closer in time than an arbitrary customer; with random windows it is not."""
    cfg = GenConfig(n_customers=50, capacity=50.0, profile="solomon3", regimes=("R",))
    data = generate_dataset(960, split_seed("val", 4), cfg)
    assert set(np.unique(data["regime"])) == {1}
    ratio = {0: [], 1: []}
    for i in np.flatnonzero((data["pattern"] == 0) & (data["no_window"] == 0.0)):
        xy = data["coords"][i, 1:]
        mid = (data["ready"][i, 1:] + data["due"][i, 1:]) / 2
        d = np.linalg.norm(xy[:, None] - xy[None], axis=-1) + np.eye(50) * 9
        gaps = np.abs(mid[:, None] - mid[None])
        ratio[int(data["window_mode"][i])].append(
            np.abs(mid - mid[d.argmin(axis=1)]).mean() / (gaps.sum() / (50 * 49)))
    assert np.mean(ratio[0]) < 0.90
    assert np.mean(ratio[1]) > 0.93


def test_regime_subset_and_unknown_regime():
    cfg = GenConfig(n_customers=20, capacity=50.0, profile="solomon3", regimes=("R2", "C2"))
    data = generate_dataset_fast(96, split_seed("train", 2, 1), cfg)
    assert set(np.unique(data["regime"])) == {3, 4}
    with pytest.raises(ValueError):
        GenConfig(profile="solomon2", regimes=("R2",)).combos()


def test_no_data_leakage_between_splits():
    """Train, validation, pool and test never share an instance."""
    cfg = GenConfig(n_customers=20, capacity=50.0, profile="solomon")
    seed, n = 1234, 600
    sets = {"val": generate_dataset(n, split_seed("val", seed), cfg),
            "test": generate_dataset(n, split_seed("test", 0), cfg)}
    for epoch in (1, 2, 3):
        sets[f"train{epoch}"] = generate_dataset(n, split_seed("train", seed, epoch), cfg)
    for rnd in (0, 1):
        sets[f"pool{rnd}"] = generate_dataset(n, split_seed("pool", seed, rnd), cfg)
    names = list(sets)
    for i, a in enumerate(names):
        assert count_overlap(sets[a], sets[a]) == n               # no duplicates inside a set
        for b in names[i + 1:]:
            assert count_overlap(sets[a], sets[b]) == 0, (a, b)
    # same split and seed reproduces the same data (needed for --resume and fair comparison)
    again = generate_dataset(n, split_seed("test", 0), cfg)
    assert count_overlap(sets["test"], again) == n


@pytest.mark.parametrize("vehicle_cost", [0.0, 0.5, 5.0])
def test_local_search_keeps_feasibility_and_never_worsens(vehicle_cost):
    cfg = GenConfig(n_customers=30, capacity=50.0, profile="solomon")
    data = generate_dataset(24, split_seed("val", 3), cfg)
    for i in range(24):
        inst = get_instance(data, i)
        before = validate_solution(inst, nearest_neighbour(inst))
        after = validate_solution(inst, local_search(inst, nearest_neighbour(inst), vehicle_cost))
        assert after["feasible"], after["violations"]
        assert (after["distance"] + vehicle_cost * after["n_vehicles"]
                <= before["distance"] + vehicle_cost * before["n_vehicles"] + 1e-9)


def test_local_search_closes_route_by_splitting_customers():
    inst = dict(coords=[(0, 0), (10, 0), (10, 0), (0, 10), (0, 10), (-10, 0), (-10, 0)],
                demand=[0] + [1] * 6, ready=np.zeros(7), due=np.full(7, 100),
                service=np.zeros(7), capacity=3, horizon=100)
    routes = [[1, 2], [3, 4], [5, 6]]
    # No other route can take both customers from the route that closes.
    improved = local_search(inst, routes, vehicle_cost=50.0)
    checked = validate_solution(inst, improved)
    assert checked["feasible"], checked["violations"]
    assert sorted(map(len, improved)) == [3, 3]
    assert checked["distance"] + 100 < 60 + 150


@pytest.mark.parametrize("profile,capacity", [("pilot", 30.0), ("solomon", 50.0)])
def test_fast_generator_matches_the_sequential_one(profile, capacity):
    cfg = GenConfig(n_customers=30, capacity=capacity, profile=profile)
    fast = generate_dataset_fast(1200, split_seed("train", 5, 1), cfg, keep_routes=True)
    slow = generate_dataset(1200, split_seed("train", 5, 2), cfg)
    for i in range(0, 1200, 4):                      # reference solutions are feasible
        res = validate_solution(get_instance(fast, i), fast["ref_routes"][i])
        assert res["feasible"], res["violations"]
        assert abs(res["distance"] - fast["ref_distance"][i]) < 1e-9
        assert res["n_vehicles"] == fast["ref_vehicles"][i]
    assert (np.bincount(fast["regime"]) == np.bincount(slow["regime"])).all()
    for key in ("ref_vehicles", "ref_distance"):     # same distribution (5 standard errors)
        a, b = fast[key].astype(float), slow[key].astype(float)
        assert abs(a.mean() - b.mean()) < 5 * np.sqrt(a.var() / len(a) + b.var() / len(b))
    val = generate_dataset(300, split_seed("val", 5), cfg)
    assert count_overlap(fast, val) == 0 and count_overlap(fast, fast) == 1200
