"""Batched VRPTW environment (report Sections 2.3-2.4) and input features (3.4).

The environment is deterministic and not trainable. All state is kept in
float64 on native instance values so that masks agree with the independent
double-precision validator; only the neural inputs are cast to float32.
"""
from __future__ import annotations

import numpy as np
import torch

from .generator import INSTANCE_KEYS

EPS = 1e-9   # mask tolerance (validator uses the looser 1e-6)


def to_batch(dataset, idx=None, device="cpu"):
    """NumPy dataset (or a slice of it) -> dict of float64 tensors on device."""
    batch = {}
    for k in INSTANCE_KEYS:
        arr = dataset[k] if idx is None else dataset[k][idx]
        batch[k] = torch.as_tensor(np.asarray(arr), dtype=torch.float64, device=device)
    return batch


def repeat_batch(batch, s):
    """Repeat every instance s times (for sampling several solutions)."""
    return {k: torch.repeat_interleave(v, s, dim=0) for k, v in batch.items()}


def build_features(batch, speed=1.0):
    """Static node features f_j, shape [B, n+1, 7], float32 (eq. before (17)).

    [x_hat, y_hat, q/Q, e/H, l/H, s/H, lambda_X]
    Coordinates are centred at the depot and divided by L_X = max distance
    from the depot; lambda_X = L_X / (v H) is broadcast to all nodes.
    """
    coords = batch["coords"]
    Q = batch["capacity"][:, None]
    H = batch["horizon"][:, None]
    rel = coords - coords[:, :1]
    L = torch.sqrt((rel ** 2).sum(-1)).amax(dim=1, keepdim=True).clamp(min=1e-12)   # [B,1]
    lam = (L / (speed * H)).expand(-1, coords.shape[1])
    feats = torch.stack([
        rel[..., 0] / L,
        rel[..., 1] / L,
        batch["demand"] / Q,
        batch["ready"] / H,
        batch["due"] / H,
        batch["service"] / H,
        lam,
    ], dim=-1)
    return feats.float()


class VRPTWEnv:
    """State S_t = (X, i_t, T_t, Q_t, U_t, K_t) for a batch of instances."""

    def __init__(self, batch):
        coords = batch["coords"]
        self.demand, self.ready = batch["demand"], batch["ready"]
        self.due, self.service = batch["due"], batch["service"]
        self.Q, self.H = batch["capacity"], batch["horizon"]
        self.B, self.N = coords.shape[0], coords.shape[1]          # N = n + 1
        self.device = coords.device
        diff = coords[:, :, None, :] - coords[:, None, :, :]
        self.dist = torch.sqrt((diff ** 2).sum(-1))                # [B,N,N]; travel time = distance
        self.to_depot = self.dist[:, :, 0]                         # [B,N]
        self.rows = torch.arange(self.B, device=self.device)

        self.cur = torch.zeros(self.B, dtype=torch.long, device=self.device)      # i_t
        self.time = torch.zeros(self.B, dtype=torch.float64, device=self.device)  # T_t
        self.cap = self.Q.clone()                                                 # Q_t
        self.visited = torch.zeros(self.B, self.N, dtype=torch.bool, device=self.device)
        self.visited[:, 0] = True                                  # depot is never "unserved"
        self.vehicles = torch.zeros(self.B, dtype=torch.long, device=self.device)  # K_t
        self.cost = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        self.done = torch.zeros(self.B, dtype=torch.bool, device=self.device)
        # bookkeeping for the extended decoder context
        self.total_demand = self.demand.sum(-1).clamp(min=1e-12)
        self.remaining = self.demand.sum(-1)
        self.route_count = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        self.route_dist = torch.zeros(self.B, dtype=torch.float64, device=self.device)
        self.scale = self.to_depot.amax(dim=1).clamp(min=1e-12)      # L_X, as in the features

    def all_done(self):
        return bool(self.done.all())

    def _lookahead(self):
        """Eq. (12) for every node j: travel time, A_tj, B_tj, R_tj (each [B, N])."""
        d_cur = self.dist[self.rows, self.cur]
        arrival = self.time[:, None] + d_cur                       # A_tj
        begin = torch.maximum(arrival, self.ready)                 # B_tj
        back = begin + self.service + self.to_depot                # R_tj
        return d_cur, arrival, begin, back

    def dynamic_features(self):
        """Candidate-specific features g_tj of Section 6.1, shape [B, N, 5], float32.

        [travel/H, waiting/H, customer slack/H, residual capacity/Q, depot-return slack/H]
        Recomputed from the current state at every step; no new information.
        The depot column is not used by the decoder.
        """
        d_cur, arrival, begin, back = self._lookahead()
        H = self.H[:, None]
        g = torch.stack([
            d_cur / H,
            (begin - arrival) / H,
            (self.due - begin) / H,
            (self.cap[:, None] - self.demand) / self.Q[:, None],
            (H - back) / H,
        ], dim=-1)
        return g.float()

    def extra_context(self):
        """Plan-level summary for the decoder, shape [B, 5], float32:
        [customers unserved / n,
         demand unserved / total demand,
         vehicles used / (total demand / Q),
         customers on the current route / (n Q / total demand),
         distance of the current route / L_X]
        """
        n = self.N - 1
        lower_bound = (self.total_demand / self.Q).clamp(min=1.0)    # vehicles needed by capacity
        unserved = (~self.visited).sum(dim=1).to(self.Q.dtype) / n
        ctx = torch.stack([
            unserved,
            self.remaining / self.total_demand,
            self.vehicles.to(self.Q.dtype) / lower_bound,
            self.route_count * lower_bound / n,
            self.route_dist / self.scale,
        ], dim=-1)
        return ctx.float()

    def feasible_mask(self):
        """Boolean [B, N]; True = action allowed. Implements eqs. (12)-(13)."""
        _, _, begin, back = self._lookahead()
        mask = (~self.visited
                & (self.demand <= self.cap[:, None] + EPS)
                & (begin <= self.due + EPS)
                & (back <= self.H[:, None] + EPS))
        # depot allowed only when away from it (no depot -> depot moves)
        mask[:, 0] = self.cur != 0
        # finished rows: only a zero-cost dummy depot action (log-prob 0)
        mask[self.done] = False
        mask[self.done, 0] = True
        if not bool(mask.any(dim=1).all()):
            raise RuntimeError("non-terminal state with no feasible action "
                               "(a customer is not serviceable from the depot)")
        return mask

    def step(self, action):
        """Apply actions [B] (0 = depot). Deterministic transition of Section 2.4."""
        d = self.dist[self.rows, self.cur, action]
        is_depot = action == 0
        self.cost = self.cost + d                                  # reward = -d
        self.vehicles = self.vehicles + ((self.cur == 0) & ~is_depot).long()

        begin = torch.maximum(self.time + d, self.ready[self.rows, action])
        leave = begin + self.service[self.rows, action]
        self.time = torch.where(is_depot, torch.zeros_like(leave), leave)
        load = self.cap - self.demand[self.rows, action]
        self.cap = torch.where(is_depot, self.Q, load)
        self.visited[self.rows, action] = True
        self.remaining = self.remaining - self.demand[self.rows, action]
        zero = torch.zeros_like(d)
        self.route_count = torch.where(is_depot, zero, self.route_count + 1.0)
        self.route_dist = torch.where(is_depot, zero, self.route_dist + d)
        self.cur = action
        self.done = self.visited.all(dim=1) & (self.cur == 0)
