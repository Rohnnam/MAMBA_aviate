"""P4B. Causal sliding-window attention (SWA) with a ring-buffer step mode (PLAN P4B, CONTEXT 5.3).

Layer = pre-norm residual:  y = x + out_proj( attention( norm(x) ) ).
Attention at step t looks at the W newest keys and values: steps t-W+1 ... t (the step itself is included).
Nothing before t-W+1 is seen. There is no global attention (CONTEXT 12). No position code is added. The order inside the
window is not used, and the Mamba blocks before the layer already carry the order. This is what lets the ring buffer
hold the keys in any slot order.

Parallel mode   `forward(x)`. x: (B, T, d). It works in blocks of W steps. Each block of queries sees its own block
                and the block before it (2W keys), with a band mask. Memory is O(T * 2W), not O(T * T).
                The blocks are processed CHUNK_BLOCKS at a time. In training each chunk is recomputed in the backward pass
                (activation checkpointing), and so is the whole layer, so the score tables of the whole flight are never kept. The result is the same
                numbers as without chunks and without checkpointing (tests/test_p4b_swa.py).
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
from torch.utils.checkpoint import checkpoint

from models.vanilla import RMSNorm


CHUNK_BLOCKS = 4  # blocks of W steps per chunk. Only the memory use depends on it, not the result.


class SlidingWindowAttention(nn.Module):
    chunk_blocks = CHUNK_BLOCKS
    checkpointing = True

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
        """In training the whole layer is recomputed in the backward pass, so only its input is kept between forward and backward."""
        if self.checkpointing and self.training and torch.is_grad_enabled() and (x.requires_grad or any(p.requires_grad for p in self.parameters())):
            return checkpoint(self._forward, x, use_reentrant=False)
        return self._forward(x)

    def _forward(self, x):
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
        i = torch.arange(w, device=x.device).view(w, 1)
        j = torch.arange(2 * w, device=x.device).view(1, 2 * w)
        band = (j > i) & (j <= i + w)  # key position n*W - W + j; query position n*W + i
        allowed = band.unsqueeze(0).expand(n, w, 2 * w).clone()
        allowed[0] = band & (j >= w)  # in block 0 the keys before step 0 do not exist
        recompute = self.checkpointing and self.training and torch.is_grad_enabled() and (qb.requires_grad or kk.requires_grad)  # chunks inside the layer
        outs = []
        for s in range(0, n, self.chunk_blocks):
            e = min(s + self.chunk_blocks, n)
            args = (qb[:, :, s:e], kk[:, :, s:e], vv[:, :, s:e], allowed[s:e])
            outs.append(checkpoint(self._attend, *args, use_reentrant=False) if recompute else self._attend(*args))
        o = torch.cat(outs, dim=2).reshape(b, h, n * w, dh)[:, :, :t]
        o = o.transpose(1, 2).reshape(b, t, d)
        return x + self.out_proj(o)

    def _attend(self, qb, kk, vv, allowed):
        """qb (B, H, n, W, dh), kk and vv (B, H, n, 2W, dh), allowed (n, W, 2W) bool. Returns (B, H, n, W, dh)."""
        scores = torch.einsum("bhnid,bhnjd->bhnij", qb, kk) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = torch.softmax(scores, dim=-1, dtype=torch.float32).to(vv.dtype)  # softmax in float32, as before
        return torch.einsum("bhnij,bhnjd->bhnid", attn, vv)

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
