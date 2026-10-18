"""P4B. Causal sliding-window attention (SWA) with a ring-buffer step mode (PLAN P4B, CONTEXT 5.3).

Layer = pre-norm residual:  y = x + out_proj( attention( norm(x) ) ).
Attention at step t looks at the W newest keys and values: steps t-W+1 ... t (the step itself is included).
Nothing before t-W+1 is seen. There is no global attention (CONTEXT 12). No position code is added. The order inside the
window is not used, and the Mamba blocks before the layer already carry the order. This is what lets the ring buffer
hold the keys in any slot order.

Parallel mode   `forward(x)`. x: (B, T, d). It works in blocks of W steps. Each block of queries sees its own block
                and the block before it (2W keys), with a band mask. Memory is O(T * 2W), not O(T * T).
Step mode       `step(x_t, state)`. The state is a ring buffer:
                    k, v  (B, W, d)   the W newest keys and values, in ring-slot order
                    ptr   (B,) long   the slot the next step writes to
                    n     (B,) long   the number of filled slots, at most W
                A new state is zero (PLAN D1). Its size is 2 * W * d floats, independent of the flight length.
`forward_dense` is a plain T x T implementation with a band mask. Tests and checks use it as a reference.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from models.vanilla import RMSNorm


class SlidingWindowAttention(nn.Module):
    def __init__(self, d_model, n_heads=4, window=128):
        super().__init__()
        if d_model % n_heads:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        if window < 1:
            raise ValueError("window must be at least 1")
        self.d_model, self.n_heads, self.window = int(d_model), int(n_heads), int(window)
        self.head_dim = self.d_model // self.n_heads
        self.norm = RMSNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)

    # ------------------------------------------------------------------------------------------ helpers
    def _split(self, x):  # (B, T, d) -> (B, H, T, dh)
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def _project(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        return q, k, v

    # ------------------------------------------------------------------------------------------ parallel mode
    def forward(self, x):
        b, t, d = x.shape
        w = self.window
        q, k, v = (self._split(a) for a in self._project(x))
        pad = (-t) % w
        if pad:
            q, k, v = (F.pad(a, (0, 0, 0, pad)) for a in (q, k, v))
        n = (t + pad) // w
        h, dh = self.n_heads, self.head_dim
        qb = q.reshape(b, h, n, w, dh)
        kb = k.reshape(b, h, n, w, dh)
        vb = v.reshape(b, h, n, w, dh)
        zero = torch.zeros_like(kb[:, :, :1])
        kk = torch.cat([torch.cat([zero, kb[:, :, :-1]], dim=2), kb], dim=3)  # (B, H, N, 2W, dh)
        vv = torch.cat([torch.cat([zero, vb[:, :, :-1]], dim=2), vb], dim=3)
        scores = torch.einsum("bhnid,bhnjd->bhnij", qb, kk) / math.sqrt(dh)  # (B, H, N, W, 2W)
        i = torch.arange(w, device=x.device).view(w, 1)
        j = torch.arange(2 * w, device=x.device).view(1, 2 * w)
        band = (j > i) & (j <= i + w)  # key position n*W - W + j; query position n*W + i
        first = band & (j >= w)  # in block 0 the keys before step 0 do not exist
        allowed = band.unsqueeze(0).expand(n, w, 2 * w).clone()
        allowed[0] = first
        scores = scores.float().masked_fill(~allowed.view(1, 1, n, w, 2 * w), float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(vv.dtype)
        o = torch.einsum("bhnij,bhnjd->bhnid", attn, vv).reshape(b, h, n * w, dh)[:, :, :t]
        o = o.transpose(1, 2).reshape(b, t, d)
        return x + self.out_proj(o)

    def forward_dense(self, x):
        """Reference. The same function with a T x T band mask."""
        b, t, d = x.shape
        q, k, v = (self._split(a) for a in self._project(x))
        scores = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.head_dim)
        i = torch.arange(t, device=x.device).view(t, 1)
        j = torch.arange(t, device=x.device).view(1, t)
        allowed = (j <= i) & (j > i - self.window)
        scores = scores.float().masked_fill(~allowed, float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(v.dtype)
        o = torch.einsum("bhij,bhjd->bhid", attn, v).transpose(1, 2).reshape(b, t, d)
        return x + self.out_proj(o)

    # ------------------------------------------------------------------------------------------ step mode
    def init_state(self, batch, device=None, dtype=torch.float32):
        device = device or self.qkv.weight.device
        return {
            "k": torch.zeros(batch, self.window, self.d_model, device=device, dtype=dtype),
            "v": torch.zeros(batch, self.window, self.d_model, device=device, dtype=dtype),
            "ptr": torch.zeros(batch, device=device, dtype=torch.long),
            "n": torch.zeros(batch, device=device, dtype=torch.long),
        }

    def step(self, x_t, state):
        """x_t: (B, d). Returns (y_t (B, d), new state). The input state is not changed."""
        b, d = x_t.shape
        w = self.window
        q, k, v = self._project(x_t)
        idx = torch.arange(b, device=x_t.device)
        kbuf = state["k"].clone()
        vbuf = state["v"].clone()
        kbuf[idx, state["ptr"]] = k.to(kbuf.dtype)
        vbuf[idx, state["ptr"]] = v.to(vbuf.dtype)
        n_new = (state["n"] + 1).clamp(max=w)
        ptr_new = (state["ptr"] + 1) % w
        h, dh = self.n_heads, self.head_dim
        qh = q.view(b, h, dh)
        kh = kbuf.to(q.dtype).view(b, w, h, dh)
        vh = vbuf.to(q.dtype).view(b, w, h, dh)
        scores = torch.einsum("bhd,bwhd->bhw", qh, kh) / math.sqrt(dh)
        filled = torch.arange(w, device=x_t.device).view(1, w) < n_new.view(b, 1)  # slots 0 .. n-1 are filled
        scores = scores.float().masked_fill(~filled.view(b, 1, w), float("-inf"))
        attn = torch.softmax(scores, dim=-1).to(vh.dtype)
        o = torch.einsum("bhw,bwhd->bhd", attn, vh).reshape(b, d)
        return x_t + self.out_proj(o), {"k": kbuf, "v": vbuf, "ptr": ptr_new, "n": n_new}

    def state_floats(self):
        """Floats in the ring buffer (keys and values): 2 * W * d."""
        return 2 * self.window * self.d_model
