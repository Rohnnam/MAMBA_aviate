"""P3.9. InceptionTime baseline (tsai), binary head only.

The network is tsai.models.InceptionTime.InceptionTime(c_in, 1) with its default values (nf 32, depth 6, kernel sizes 39, 19, 9,
residual blocks). Nothing is tuned. Input: the values and the missing-value masks of all channels (the same input as A0), c_in = 2 * C.
Output: the same dict as A0, but with no `issue_logits` (the baseline is binary only; train/losses.py then has an issue term of 0).

Variable lengths. The batches are padded on the right (P2.11). tsai InceptionTime pools over the whole padded length and
batch-normalizes over all steps, so padding would change the result. This wrapper keeps the tsai layers and their weights and changes only
how the padding is treated, in three places:
  1. After every inception module and every residual add, the padded steps are set to 0.
  2. Every BatchNorm1d of the network is replaced by MaskedBatchNorm1d (same weights, same state_dict keys). In training it takes the mean
     and variance over the valid steps only. In eval it uses the running values, as BatchNorm1d does.
  3. The global average pool is a mean over the valid steps (the same R as A0).
What remains: the max-pool of an inception module reads the padded zeros of the last valid step (its neighbor), where a flight alone would read
nothing. This touches one step per module at the end of a flight. The network is not causal (the convolutions look ahead), so it is
a baseline for the whole flight, not a streaming model.
"""
from __future__ import annotations

import torch
from torch import nn

from models.vanilla import GROUP_ORDER


class MaskedBatchNorm1d(nn.BatchNorm1d):
    """BatchNorm1d whose training statistics use only the steps where `mask` is True. Set `mask` ((B, 1, T) float) before the call."""

    mask = None

    def forward(self, x):
        m = self.mask
        if not self.training or m is None:
            return super().forward(x)
        xf = x.float()
        mf = m.to(xf.dtype)
        count = mf.sum() * 1.0  # valid steps over the whole batch, the same for every channel
        mean = (xf * mf).sum(dim=(0, 2)) / count
        d = (xf - mean[None, :, None]) * mf
        var = (d * d).sum(dim=(0, 2)) / count
        if self.track_running_stats:
            with torch.no_grad():
                self.num_batches_tracked += 1
                mom = 1.0 / float(self.num_batches_tracked) if self.momentum is None else self.momentum
                unbiased = var * (count / (count - 1.0).clamp(min=1.0))
                self.running_mean.mul_(1 - mom).add_(mom * mean.detach())
                self.running_var.mul_(1 - mom).add_(mom * unbiased.detach())
        y = (xf - mean[None, :, None]) * torch.rsqrt(var + self.eps)[None, :, None]
        if self.affine:
            y = y * self.weight.float()[None, :, None] + self.bias.float()[None, :, None]
        return y.to(x.dtype)


def swap_batchnorm(module):
    """Replace every nn.BatchNorm1d below `module` by a MaskedBatchNorm1d with the same weights. Returns the list of new layers."""
    new = []
    for name, child in list(module.named_children()):
        if type(child) is nn.BatchNorm1d:
            rep = MaskedBatchNorm1d(child.num_features, eps=child.eps, momentum=child.momentum, affine=child.affine,
                                    track_running_stats=child.track_running_stats)
            rep.load_state_dict(child.state_dict())
            rep.train(child.training)
            setattr(module, name, rep)
            new.append(rep)
        else:
            new += swap_batchnorm(child)
    return new


class InceptionTimeBaseline(nn.Module):
    def __init__(self, group_sizes, n_out=1):
        super().__init__()
        from tsai.models.InceptionTime import InceptionTime  # tsai 0.2.17

        missing = [g for g in GROUP_ORDER if g not in group_sizes]
        if missing:
            raise KeyError(f"group_sizes lacks the groups {missing}")
        self.group_sizes = {g: int(group_sizes[g]) for g in GROUP_ORDER}
        self.c_in = 2 * sum(self.group_sizes.values())
        self.net = InceptionTime(self.c_in, n_out)  # tsai defaults
        self._bns = swap_batchnorm(self.net)
        self.config = {"model": "InceptionTime", "group_sizes": dict(self.group_sizes), "c_in": self.c_in, "n_out": n_out, "tsai": "0.2.17, defaults"}

    def build_input(self, inputs):
        xs = [inputs[f"x_{g}"] for g in GROUP_ORDER]
        ms = [inputs[f"m_{g}"] for g in GROUP_ORDER]
        x = torch.cat(xs, dim=-1)
        return torch.cat([x, torch.cat(ms, dim=-1).to(x.dtype)], dim=-1)

    def forward(self, inputs):
        x = self.build_input(inputs).transpose(1, 2).contiguous()  # (B, 2C, T)
        mask = inputs["length_mask"].unsqueeze(1).to(x.dtype)  # (B, 1, T)
        for bn in self._bns:
            bn.mask = mask
        blk = self.net.inceptionblock
        x = x * mask
        res = x
        for d in range(blk.depth):
            x = blk.inception[d](x) * mask
            if blk.residual and d % 3 == 2:
                res = x = blk.act(blk.add(x, blk.shortcut[d // 3](res))) * mask
        for bn in self._bns:
            bn.mask = None
        m = inputs["length_mask"].to(torch.float32).unsqueeze(1)
        r = (x.float() * m).sum(2) / m.sum(2).clamp(min=1.0)  # (B, 4 * nf)
        logit = self.net.fc(r.to(self.net.fc.weight.dtype))
        return {"binary_logit": logit.squeeze(-1), "R": r}

    @property
    def n_params(self):
        return sum(p.numel() for p in self.parameters())
