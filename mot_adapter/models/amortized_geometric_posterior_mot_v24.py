"""Amortized geometric posterior transport for single-recording adaptation.

The module keeps the pose-producing operation geometric.  MoT predicts a
candidate posterior, uncertainty and a bounded Lie residual; a differentiable
motion transport layer replaces an external HMM at inference time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _skew(v: torch.Tensor) -> torch.Tensor:
    x, y, z = v.unbind(-1)
    z0 = torch.zeros_like(x)
    return torch.stack((z0, -z, y, z, z0, -x, -y, x, z0), dim=-1).reshape(*v.shape[:-1], 3, 3)


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    theta2 = v.square().sum(-1, keepdim=True)
    theta = (theta2 + 1e-12).sqrt()
    safe_theta = theta.clamp_min(1e-6)
    safe_theta2 = theta2.clamp_min(1e-12)
    a_regular = theta.sin() / safe_theta
    b_regular = (1.0 - theta.cos()) / safe_theta2
    a = torch.where(theta > 1e-4, a_regular, 1.0 - theta2 / 6.0)
    b = torch.where(theta > 1e-4, b_regular, 0.5 - theta2 / 24.0)
    k = _skew(v)
    eye = torch.eye(3, device=v.device, dtype=v.dtype).expand(*v.shape[:-1], 3, 3)
    return eye + a[..., None] * k + b[..., None] * (k @ k)


def _fourier(x: torch.Tensor, bands: int = 4) -> torch.Tensor:
    freq = (2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)) * math.pi
    phase = x[..., None] * freq
    return torch.cat((x, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)


def pose_chart(pose: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
    block = pose[..., :3, :3]
    scale = torch.det(block).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    rot = block / scale[..., None, None]
    rot6 = rot[..., :, :2].transpose(-1, -2).reshape(*rot.shape[:-2], 6)
    trans = pose[..., :3, 3] / diameter[..., None].clamp_min(1e-6)
    return torch.cat((rot6, trans, scale.log()[..., None]), dim=-1)


def apply_lie_delta(pose: torch.Tensor, delta: torch.Tensor, max_rot_deg: float, max_trans: float) -> torch.Tensor:
    rot_delta = delta[..., :3]
    norm = (rot_delta.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    rot_delta = rot_delta * torch.clamp(math.radians(max_rot_deg) / norm, max=1.0)
    trans_delta = delta[..., 3:6]
    trans_norm = (trans_delta.square().sum(-1, keepdim=True) + 1e-12).sqrt()
    trans_delta = trans_delta * torch.clamp(float(max_trans) / trans_norm, max=1.0)
    block = pose[..., :3, :3]
    scale = torch.det(block).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    rotation = block / scale[..., None, None]
    out = pose.clone()
    out[..., :3, :3] = so3_exp(rot_delta) @ rotation * scale[..., None, None]
    out[..., :3, 3] = pose[..., :3, 3] + trans_delta
    return out


def transition_cost(prev: torch.Tensor, cur: torch.Tensor, obs_R: torch.Tensor, obs_t: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
    rp, tp = prev[..., :3, :3], prev[..., :3, 3]
    rc, tc = cur[..., :3, :3], cur[..., :3, 3]
    sp = torch.det(rp).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    sc = torch.det(rc).abs().clamp_min(1e-10).pow(1.0 / 3.0)
    rp, rc = rp / sp[..., None, None], rc / sc[..., None, None]
    rel = rc[:, None] @ rp[None].transpose(-1, -2)
    pred_t = tc[:, None] - torch.einsum("abij,bj->abi", rel, tp)
    delta_r = rel @ obs_R.transpose(-1, -2)
    trace = delta_r.diagonal(dim1=-2, dim2=-1).sum(-1)
    angle = torch.acos(((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    trans = (pred_t - obs_t).norm(dim=-1) / diameter.clamp_min(1e-6)
    return angle.square() + 0.02 * trans.square().clamp_max(9.0)


@dataclass
class AmortizedPosteriorOutput:
    log_posterior: torch.Tensor
    emission: torch.Tensor
    pose_delta: torch.Tensor
    pose: torch.Tensor
    observability: torch.Tensor
    temperature: torch.Tensor
    transition_rot_noise: torch.Tensor
    transition_trans_noise: torch.Tensor


class AmortizedGeometricPosteriorMoTv24(nn.Module):
    """Sequence-aware MoT posterior with a geometric transport decoder."""

    def __init__(self, feature_dim: int, d_model: int = 128, heads: int = 4, layers: int = 3, dropout: float = 0.05):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.input = nn.Sequential(nn.LayerNorm(feature_dim + 10), nn.Linear(feature_dim + 10, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        block = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, "gelu", batch_first=True, norm_first=True)
        self.hypothesis_encoder = nn.TransformerEncoder(block, layers)
        temporal_block = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, "gelu", batch_first=True, norm_first=True)
        self.temporal_encoder = nn.TransformerEncoder(temporal_block, layers)
        self.time_projection = nn.Linear(9, d_model)
        self.frame_pool = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.emission = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))
        self.delta = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 6))
        self.reliability = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 3))
        nn.init.zeros_(self.emission[-1].weight); nn.init.zeros_(self.emission[-1].bias)
        nn.init.zeros_(self.delta[-1].weight); nn.init.zeros_(self.delta[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        poses: torch.Tensor,
        base_score: torch.Tensor,
        valid: torch.Tensor,
        diameter: torch.Tensor,
        motion_R: torch.Tensor,
        motion_t: torch.Tensor,
        motion_valid: torch.Tensor,
        transport_gain: float = 1.0,
        max_rot_deg: float = 8.0,
        max_trans: float = 0.015,
    ) -> AmortizedPosteriorOutput:
        frames, hypotheses = features.shape[:2]
        chart = pose_chart(poses, diameter)
        z = self.input(torch.cat((features, chart), dim=-1))
        z = self.hypothesis_encoder(z.reshape(frames, hypotheses, -1), src_key_padding_mask=~valid)
        pool_weight = torch.softmax(self.frame_pool(z).squeeze(-1).masked_fill(~valid, -1e4), dim=-1)
        frame = (z * pool_weight[..., None]).sum(1)
        frame = frame + self.time_projection(_fourier(torch.linspace(0.0, 1.0, frames, device=z.device, dtype=z.dtype)[:, None], 4))
        frame = self.temporal_encoder(frame[None])[0]
        z = z + frame[:, None]
        logits = base_score + self.emission(z).squeeze(-1)
        logits = logits.masked_fill(~valid, -1e4)
        raw_delta = self.delta(z)
        pose_delta = raw_delta
        pose_out = apply_lie_delta(poses, pose_delta, max_rot_deg, max_trans)
        reliability = self.reliability(frame)
        observability = torch.sigmoid(reliability[:, 0])
        temperature = F.softplus(reliability[:, 1]) + 0.05
        rot_noise = F.softplus(reliability[:, 2]) + 0.03
        trans_noise = 0.01 + 0.02 * observability
        posterior: list[torch.Tensor] = [F.log_softmax(logits[0] / temperature[0], dim=-1)]
        for t in range(1, frames):
            cost = transition_cost(poses[t - 1], poses[t], motion_R[t - 1], motion_t[t - 1], diameter)
            cost = cost.masked_fill(~valid[t - 1][None], 1e4).masked_fill(~valid[t][:, None], 1e4)
            cost = cost / rot_noise[t].square().clamp_min(1e-4)
            transported = torch.logsumexp(posterior[-1][None] - cost, dim=-1)
            gate = observability[t] * motion_valid[t - 1].to(z.dtype) * float(transport_gain)
            posterior.append(F.log_softmax(logits[t] / temperature[t] + gate * transported, dim=-1))
        return AmortizedPosteriorOutput(torch.stack(posterior), logits, pose_delta, pose_out, observability, temperature, rot_noise, trans_noise)
