"""Policy network: Transformer encoder + pointer decoder.

decoder="standard": control model of report Sections 4.1-4.3.
decoder="tw":       time-window-aware dynamic decoder of Section 6 (eqs. 29-31).
glimpse=True:       adds a multi-head attention glimpse before the pointer.
context="extended": the decoder context also gets 5 plan-level scalars
                    (VRPTWEnv.extra_context).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import VRPTWEnv, build_features

NODE_DIM = 7


class MultiHeadAttention(nn.Module):
    """Self-attention, eq. (19): m heads of size d_h = d / m."""

    def __init__(self, d, n_heads):
        super().__init__()
        assert d % n_heads == 0
        self.m, self.dh = n_heads, d // n_heads
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)
        self.w_v = nn.Linear(d, d, bias=False)
        self.w_o = nn.Linear(d, d)

    def forward(self, x):
        B, N, d = x.shape
        q = self.w_q(x).reshape(B, N, self.m, self.dh).transpose(1, 2)    # [B,m,N,dh]
        k = self.w_k(x).reshape(B, N, self.m, self.dh).transpose(1, 2)
        v = self.w_v(x).reshape(B, N, self.m, self.dh).transpose(1, 2)
        att = torch.softmax(torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.dh), dim=-1)
        out = torch.matmul(att, v).transpose(1, 2).reshape(B, N, d)      # concat heads
        return self.w_o(out)


class EncoderLayer(nn.Module):
    """Post-norm block, eq. (18)."""

    def __init__(self, d, n_heads, ff_dim):
        super().__init__()
        self.mha = MultiHeadAttention(d, n_heads)
        self.ln1 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff_dim)
        self.ff2 = nn.Linear(ff_dim, d)
        self.ln2 = nn.LayerNorm(d)

    def forward(self, h):
        z = self.ln1(h + self.mha(h))
        return self.ln2(z + self.ff2(F.relu(self.ff1(z))))


class Encoder(nn.Module):
    """Eq. (17): separate input projections for depot and customers, no
    positional encoding (permutation-equivariant over customers)."""

    def __init__(self, d=128, n_heads=8, n_layers=3, ff_dim=256):
        super().__init__()
        self.depot_proj = nn.Linear(NODE_DIM, d)
        self.customer_proj = nn.Linear(NODE_DIM, d)
        self.layers = nn.ModuleList([EncoderLayer(d, n_heads, ff_dim) for _ in range(n_layers)])

    def forward(self, feats):                       # [B, n+1, 7]
        h = torch.cat([self.depot_proj(feats[:, :1]),
                       self.customer_proj(feats[:, 1:])], dim=1)
        for layer in self.layers:
            h = layer(h)
        return h                                    # [B, n+1, d]


class PointerDecoder(nn.Module):
    """Pointer decoder, eqs. (20)-(21), with two independent options.

    dynamic=True  (Section 6): every customer embedding used by the decoder is
                  h_j + MLP(g_tj), eqs. (29)-(31); the depot stays static.
    glimpse=True  : before the pointer, the query attends over the feasible
                  nodes with multi-head attention (as in Kool et al.) and the
                  attended vector replaces the query.
    All candidate-side projections are linear without bias, so
    W(h + h_dyn) = W h (computed once) + W h_dyn (computed every step).
    """

    DYN_DIM = 5
    EXTRA_DIM = 5

    def __init__(self, d=128, clip=10.0, dynamic=False, glimpse=False, n_heads=8, dyn_hidden=64,
                 extended=False):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.clip, self.dynamic, self.glimpse = d, clip, dynamic, glimpse
        self.extended = extended
        self.m, self.dh = n_heads, d // n_heads
        # context [h_bar; h_cur; Q_t/Q; T_t/H] (+ 5 plan-level scalars when extended)
        self.w_q = nn.Linear(2 * d + 2 + (self.EXTRA_DIM if extended else 0), d, bias=False)
        self.w_k = nn.Linear(d, d, bias=False)           # pointer key
        # Optional modules are created after the shared ones, so shared layers
        # get the same initial weights for a given seed in every variant.
        if glimpse:
            self.w_gk = nn.Linear(d, d, bias=False)      # glimpse key
            self.w_gv = nn.Linear(d, d, bias=False)      # glimpse value
            self.w_go = nn.Linear(d, d, bias=False)      # glimpse output
        if dynamic:
            self.dyn1 = nn.Linear(self.DYN_DIM, dyn_hidden)
            self.dyn2 = nn.Linear(dyn_hidden, d)

    def precompute(self, h):
        """Static projections of the node embeddings, once per instance."""
        out = {"keys": self.w_k(h)}
        if self.glimpse:
            out["gk"], out["gv"] = self.w_gk(h), self.w_gv(h)
        return out

    def _heads(self, x):                                  # [B,N,d] -> [B,m,N,dh]
        B, N, _ = x.shape
        return x.reshape(B, N, self.m, self.dh).transpose(1, 2)

    def forward(self, h, graph, static, cur, cap_frac, time_frac, mask, dyn_feats=None,
                extra=None):
        idx = cur[:, None, None].expand(-1, 1, self.d)
        h_cur = torch.gather(h, 1, idx).squeeze(1)                            # [B,d]
        parts = [graph, h_cur, cap_frac[:, None], time_frac[:, None]]
        if self.extended:
            parts.append(extra)
        ctx = torch.cat(parts, dim=-1)
        q = self.w_q(ctx)                                                     # [B,d]
        keys = static["keys"]

        h_dyn = None
        if self.dynamic:
            h_dyn = self.dyn2(F.relu(self.dyn1(dyn_feats)))                   # eq. (29), [B,N,d]
            h_dyn = torch.cat([torch.zeros_like(h_dyn[:, :1]), h_dyn[:, 1:]], dim=1)   # depot: none
            keys = keys + self.w_k(h_dyn)                                     # eqs. (30)-(31)

        if self.glimpse:
            gk, gv = static["gk"], static["gv"]
            if h_dyn is not None:
                gk, gv = gk + self.w_gk(h_dyn), gv + self.w_gv(h_dyn)
            B = q.shape[0]
            qh = q.reshape(B, self.m, 1, self.dh)                             # [B,m,1,dh]
            compat = torch.matmul(qh, self._heads(gk).transpose(2, 3)) / math.sqrt(self.dh)
            compat = compat.masked_fill(~mask[:, None, None, :], float("-inf"))   # feasible nodes only
            att = torch.softmax(compat, dim=-1)                               # [B,m,1,N]
            g = torch.matmul(att, self._heads(gv))                            # [B,m,1,dh]
            q = self.w_go(g.transpose(1, 2).reshape(B, self.d))               # concat heads

        score = torch.matmul(keys, q[:, :, None]).squeeze(-1) / math.sqrt(self.d)
        return self.clip * torch.tanh(score)                                  # [B, n+1]


class AttentionModel(nn.Module):
    def __init__(self, d=128, n_heads=8, n_layers=3, ff_dim=256, clip=10.0,
                 decoder="standard", glimpse=False, context="basic"):
        super().__init__()
        assert decoder in ("standard", "tw") and context in ("basic", "extended")
        self.encoder = Encoder(d, n_heads, n_layers, ff_dim)
        self.decoder = PointerDecoder(d, clip, dynamic=(decoder == "tw"), glimpse=glimpse,
                                      n_heads=n_heads, extended=(context == "extended"))

    def forward(self, batch, decode="sample"):
        """Construct complete solutions for a batch.

        decode: "sample" (training / sampling inference) or "greedy".
        Returns (cost [B] float64 = total DISTANCE, log_prob [B] float32, info)
        where info has "actions" [B, L] and "vehicles" [B]. A vehicle cost, if
        any, is added by the caller: objective = cost + F * vehicles.
        """
        env = VRPTWEnv(batch)
        h = self.encoder(build_features(batch))           # encoder runs once
        graph = h.mean(dim=1)                             # h_bar
        static = self.decoder.precompute(h)
        logp_sum = torch.zeros(env.B, dtype=h.dtype, device=h.device)
        actions = []
        max_steps = 2 * (env.N - 1) + 1                   # L <= 2n

        for _ in range(max_steps):
            if env.all_done():
                break
            mask = env.feasible_mask()
            dyn = env.dynamic_features() if self.decoder.dynamic else None
            extra = env.extra_context() if self.decoder.extended else None
            u = self.decoder(h, graph, static, env.cur, (env.cap / env.Q).float(),
                             (env.time / env.H).float(), mask, dyn, extra)
            u = u.masked_fill(~mask, float("-inf"))       # mask after clipping, eq. (22)
            logp = torch.log_softmax(u, dim=-1)
            if decode == "greedy":
                a = logp.argmax(dim=-1)
            else:
                a = torch.multinomial(logp.exp(), 1).squeeze(1)
            active = ~env.done                            # terminal rows contribute nothing
            lp = torch.gather(logp, 1, a[:, None]).squeeze(1)
            logp_sum = logp_sum + torch.where(active, lp, torch.zeros_like(lp))
            env.step(a)
            actions.append(a)
        if not env.all_done():
            raise RuntimeError("episode did not terminate within 2n+1 steps")
        info = {"actions": torch.stack(actions, dim=1), "vehicles": env.vehicles}
        return env.cost, logp_sum, info


def build_model(a):
    """Model from a dict of training arguments (older checkpoints lack some keys)."""
    return AttentionModel(a["embed_dim"], a["n_heads"], a["n_layers"], a["ff_dim"], a["clip"],
                          a.get("decoder", "standard"), a.get("glimpse", False),
                          a.get("context", "basic"))


def load_checkpoint(path, device="cpu"):
    """Returns (model in eval mode, training args dict, raw checkpoint)."""
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["args"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["args"], ckpt


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())
