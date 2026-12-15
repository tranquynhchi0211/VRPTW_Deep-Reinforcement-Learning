"""Self-checks. Run from the project root:  python -m pytest -q tests

Torch tests cover the
environment mask, the model rollouts and one REINFORCE update; every decoded
solution is re-checked by the independent double-precision validator.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vrptw.generator import GenConfig, generate_dataset, get_instance  # noqa: E402



torch = pytest.importorskip("torch")
from vrptw.env import VRPTWEnv, build_features, to_batch  # noqa: E402
from vrptw.model import AttentionModel  # noqa: E402
from vrptw.rollout import (augmented_greedy_rollout, greedy_rollout, sampling_rollout,  # noqa: E402
                           symmetric_batch, validate_actions)


def test_feature_shape_and_normalisation():
    data = generate_dataset(12, seed=5)
    f = build_features(to_batch(data))
    assert tuple(f.shape) == (12, 21, 7) and f.dtype == torch.float32
    f = f.numpy()
    assert np.allclose(f[:, 0, :3], 0) and np.allclose(f[:, 0, 4], 1)      # depot row
    assert np.allclose(np.sqrt(f[..., 0] ** 2 + f[..., 1] ** 2).max(1), 1, atol=1e-6)


@pytest.mark.parametrize("n_customers,profile", [(10, "pilot"), (20, "pilot"), (50, "pilot"),
                                                 (20, "solomon"), (50, "solomon")])
def test_random_masked_policy_always_feasible(n_customers, profile):
    """Uniform-random choice among masked actions: the mask alone must
    guarantee complete feasible solutions (objective O1)."""
    cfg = GenConfig(n_customers=n_customers, profile=profile,
                    capacity=50.0 if profile == "solomon" else 30.0)
    data = generate_dataset(120, seed=100 + n_customers, cfg=cfg)
    env = VRPTWEnv(to_batch(data))
    actions = []
    for _ in range(2 * n_customers + 1):
        if env.all_done():
            break
        mask = env.feasible_mask()
        a = torch.multinomial(mask.float(), 1).squeeze(1)
        env.step(a)
        actions.append(a)
    assert env.all_done()
    actions = torch.stack(actions, dim=1).numpy()
    feas, dist, veh = validate_actions(data, actions, env.cost.numpy())
    assert feas == 1.0
    assert (veh == env.vehicles.numpy()).all()


VARIANTS = [("standard", False), ("standard", True), ("tw", False), ("tw", True)]


@pytest.mark.parametrize("decoder,glimpse", VARIANTS)
def test_model_rollouts_are_feasible(decoder, glimpse):
    torch.manual_seed(0)
    data = generate_dataset(60, seed=21)
    model = AttentionModel(decoder=decoder, glimpse=glimpse)
    cost, veh, actions = greedy_rollout(model, data, batch_size=32, return_actions=True)
    assert validate_actions(data, actions, cost)[0] == 1.0
    cost_s, veh_s, actions_s = sampling_rollout(model, data, n_samples=8, batch_size=16)
    assert validate_actions(data, actions_s, cost_s)[0] == 1.0
    cost2, _ = greedy_rollout(model, data, batch_size=60)
    assert np.allclose(cost, cost2, atol=1e-4)                # batching does not change results


def test_parameter_counts():
    from vrptw.model import count_parameters
    base = count_parameters(AttentionModel())
    assert base == 447_744
    assert count_parameters(AttentionModel(decoder="tw")) - base == 8_704        # MLP 5-64-128
    assert count_parameters(AttentionModel(glimpse=True)) - base == 3 * 128 * 128
    assert count_parameters(AttentionModel(decoder="tw", glimpse=True)) == 505_600


def test_sampling_with_vehicle_cost_never_uses_more_vehicles_on_average():
    torch.manual_seed(0)
    data = generate_dataset(40, seed=77)
    model = AttentionModel(glimpse=True)
    torch.manual_seed(1)
    c0, v0, a0 = sampling_rollout(model, data, n_samples=16, batch_size=8, vehicle_cost=0.0)
    torch.manual_seed(1)
    c1, v1, a1 = sampling_rollout(model, data, n_samples=16, batch_size=8, vehicle_cost=100.0)
    assert validate_actions(data, a1, c1)[0] == 1.0
    assert (v1 <= v0).all() and (c1 >= c0 - 1e-9).all()      # same samples, different selection


def test_augmented_greedy_is_feasible_and_not_worse_than_greedy():
    torch.manual_seed(0)
    data = generate_dataset(30, seed=88)
    model = AttentionModel(decoder="tw", glimpse=True)
    cost, _ = greedy_rollout(model, data)
    cost8, veh8, actions8 = augmented_greedy_rollout(model, data)
    assert validate_actions(data, actions8, cost8)[0] == 1.0      # valid on the ORIGINAL instance
    assert (cost8 <= cost + 1e-6).all()


def proposed_model():
    return AttentionModel(ff_dim=512, decoder="tw", glimpse=True, context="extended")


def test_proposed_model_parameters_and_rollouts():
    from vrptw.model import count_parameters
    torch.manual_seed(0)
    model = proposed_model()
    assert count_parameters(model) == 703_616
    assert count_parameters(AttentionModel(context="extended")) - 447_744 == 5 * 128
    cfg = GenConfig(n_customers=30, capacity=50.0, profile="solomon2")
    data = generate_dataset(48, seed=91, cfg=cfg)
    cost, veh, actions = greedy_rollout(model, data, batch_size=16, return_actions=True)
    assert validate_actions(data, actions, cost)[0] == 1.0
    cost_s, _, actions_s = sampling_rollout(model, data, n_samples=4, batch_size=16)
    assert validate_actions(data, actions_s, cost_s)[0] == 1.0
    cost2, _ = greedy_rollout(model, data, batch_size=48)
    assert np.allclose(cost, cost2, atol=1e-4)


def test_rollouts_on_solomon3_instances():
    """Type-2 regimes (per-instance capacity) and random windows stay feasible."""
    torch.manual_seed(0)
    model = proposed_model()
    cfg = GenConfig(n_customers=30, capacity=50.0, profile="solomon3")
    data = generate_dataset(96, seed=95, cfg=cfg)
    assert len(np.unique(data["capacity"])) == 3
    cost, veh, actions = greedy_rollout(model, data, batch_size=32, return_actions=True)
    assert validate_actions(data, actions, cost)[0] == 1.0
    cost_s, _, actions_s = sampling_rollout(model, data, n_samples=2, batch_size=32)
    assert validate_actions(data, actions_s, cost_s)[0] == 1.0


def test_extra_context_values():
    data = generate_dataset(6, seed=92)
    env = VRPTWEnv(to_batch(data))
    c = env.extra_context().numpy()
    assert c.shape == (6, 5) and np.allclose(c, [1, 1, 0, 0, 0])            # nothing served yet
    env.step(torch.as_tensor(np.full(6, 4), dtype=torch.long))
    c = env.extra_context().numpy()
    total = data["demand"].sum(1)
    assert np.allclose(c[:, 0], 19 / 20) and np.allclose(c[:, 1], 1 - data["demand"][:, 4] / total)
    assert np.allclose(c[:, 2], 1 / np.maximum(total / 30.0, 1.0), atol=1e-6)
    dist = np.linalg.norm(data["coords"][:, 4] - data["coords"][:, 0], axis=1)
    scale = np.linalg.norm(data["coords"] - data["coords"][:, :1], axis=2).max(1)
    assert np.allclose(c[:, 4], dist / scale, atol=1e-6)
    env.step(torch.as_tensor(np.zeros(6, dtype=np.int64), dtype=torch.long))   # back to the depot
    assert np.allclose(env.extra_context().numpy()[:, 3:], 0)


def test_symmetric_batch_gives_a_shared_baseline():
    torch.manual_seed(0)
    data = generate_dataset(40, seed=93)
    idx = np.arange(5, 17)
    batch = symmetric_batch(data, idx)
    assert batch["coords"].shape == (96, 21, 2)
    d0 = np.linalg.norm(data["coords"][idx][:, :, None] - data["coords"][idx][:, None], axis=-1)
    for c in range(8):                                        # all copies keep every distance
        part = batch["coords"][c * 12:(c + 1) * 12]
        assert np.allclose(np.linalg.norm(part[:, :, None] - part[:, None], axis=-1), d0)
    assert len({batch["coords"][c * 12].tobytes() for c in range(8)}) == 8   # 8 different inputs
    cost, logp, info = proposed_model()(to_batch(batch), decode="sample")
    obj = cost + 2.0 * info["vehicles"].to(cost.dtype)
    per_copy = obj.reshape(8, -1)
    baseline = per_copy.mean(dim=0, keepdim=True).expand_as(per_copy).reshape(-1)
    adv = (obj - baseline).numpy().reshape(8, 12)
    assert np.allclose(adv.mean(axis=0), 0, atol=1e-9)        # zero mean within each instance
    routes_ok = validate_actions({k: np.concatenate([data[k][idx]] * 8) for k in batch},
                                 info["actions"].numpy(), cost.numpy())[0]
    assert routes_ok == 1.0                                   # every copy solves the original


def test_dynamic_features_match_definition():
    data = generate_dataset(8, seed=55)
    env = VRPTWEnv(to_batch(data))
    for a in (3, 7):                                   # two customers that fit from the depot
        env.step(torch.as_tensor(np.full(8, a), dtype=torch.long))
    g = env.dynamic_features().numpy()
    assert g.shape == (8, 21, 5)
    b, j, H, Q = 2, 12, 3.0, 30.0
    c = data["coords"][b]
    dist = lambda u, v: np.hypot(*(c[u] - c[v]))
    t = max(dist(0, 3), data["ready"][b, 3]) + 0.05
    t = max(t + dist(3, 7), data["ready"][b, 7]) + 0.05
    arrive = t + dist(7, j)
    begin = max(arrive, data["ready"][b, j])
    expect = [dist(7, j) / H, (begin - arrive) / H, (data["due"][b, j] - begin) / H,
              (Q - data["demand"][b, 3] - data["demand"][b, 7] - data["demand"][b, j]) / Q,
              (H - (begin + 0.05 + dist(j, 0))) / H]
    assert np.allclose(g[b, j], expect, atol=1e-5)


def test_permutation_of_customers_keeps_greedy_cost():
    torch.manual_seed(0)
    data = generate_dataset(12, seed=33)
    perm = np.concatenate([[0], 1 + np.random.default_rng(0).permutation(20)])
    permuted = {k: (v[:, perm] if v.ndim > 1 else v) for k, v in data.items()
                if k in ("coords", "demand", "ready", "due", "service", "capacity", "horizon")}
    model = AttentionModel(decoder="tw", glimpse=True)
    c1, _ = greedy_rollout(model, data)
    c2, _ = greedy_rollout(model, permuted)
    assert np.isclose(c1, c2, atol=1e-3).mean() >= 0.9    # allow a rare float32 argmax tie


def test_symmetric_reinforce_update_changes_parameters():
    if not hasattr(torch, "optim"):
        pytest.skip("autograd not available")
    torch.manual_seed(0)
    data = generate_dataset(32, seed=94, cfg=GenConfig(n_customers=20, capacity=50.0,
                                                       profile="solomon2"))
    model = proposed_model()
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    before = [p.detach().clone() for p in model.parameters()]
    cost, logp, info = model(to_batch(symmetric_batch(data, np.arange(8))), decode="sample")
    obj = cost + 2.0 * info["vehicles"].to(cost.dtype)
    per_copy = obj.reshape(8, -1)
    baseline = per_copy.mean(dim=0, keepdim=True).expand_as(per_copy).reshape(-1)
    loss = ((obj - baseline).detach().float() * logp).mean()
    opt.zero_grad()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


@pytest.mark.parametrize("decoder,glimpse", VARIANTS)
def test_one_reinforce_update_changes_parameters(decoder, glimpse):
    if not hasattr(torch, "optim"):
        pytest.skip("autograd not available")
    torch.manual_seed(0)
    data = generate_dataset(64, seed=44)
    model = AttentionModel(decoder=decoder, glimpse=glimpse)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    before = [p.detach().clone() for p in model.parameters()]
    batch = to_batch(data)
    cost, logp, info = model(batch, decode="sample")
    with torch.no_grad():
        bl, _, bl_info = model(batch, decode="greedy")
    assert logp.requires_grad and not cost.requires_grad and (logp <= 0).all()
    obj = cost + 0.5 * info["vehicles"].to(cost.dtype)        # distance + F * vehicles
    bl_obj = bl + 0.5 * bl_info["vehicles"].to(bl.dtype)
    loss = ((obj - bl_obj).detach().float() * logp).mean()
    opt.zero_grad()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    opt.step()
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))
