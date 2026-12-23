"""Persistent correspondence and pose-belief transport for video tracking.

The module keeps the learnable part upstream of pose estimation: it predicts
object-to-scene correspondence probabilities, match uncertainty, frame
observability, and transition noise. Pose is recovered by a differentiable
weighted SE(3)/Sim(3) solver instead of a direct regression head.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _fourier_encode(x: torch.Tensor, bands: int) -> torch.Tensor:
    if bands <= 0:
        return x
    freq = (2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)) * math.pi
    phase = x[..., None] * freq
    return torch.cat([x, phase.sin().flatten(-2), phase.cos().flatten(-2)], dim=-1)


def _safe_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1.0e-6) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def _rotation_geodesic_matrix(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    rel = a @ b.transpose(-1, -2)
    cos = ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
    return torch.acos(cos)


class TokenEncoder(nn.Module):
    def __init__(self, in_dim: int, xyz_dim: int, d_model: int, layers: int, heads: int, dropout: float):
        super().__init__()
        self.xyz_bands = 6
        xyz_encoded = xyz_dim * (1 + 2 * self.xyz_bands)
        self.input = nn.Sequential(
            nn.LayerNorm(in_dim + xyz_encoded),
            nn.Linear(in_dim + xyz_encoded, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(block, num_layers=layers)

    def forward(
        self, feat: torch.Tensor, xyz: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = torch.cat([feat, _fourier_encode(xyz, self.xyz_bands)], dim=-1)
        return self.blocks(self.input(x), src_key_padding_mask=padding_mask)


class GeometryBiasedCorrespondence(nn.Module):
    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.heads = heads
        self.head_dim = d_model // heads
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.v = nn.Linear(d_model, d_model, bias=False)
        self.memory_q = nn.Linear(d_model, d_model, bias=False)
        self.logit_refine = nn.Sequential(
            nn.Linear(4, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )
        self.matchability = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.log_variance = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 3))

    def forward(
        self,
        object_tokens: torch.Tensor,
        scene_tokens: torch.Tensor,
        memory_tokens: torch.Tensor,
        reprojection_residual: torch.Tensor | None,
        depth_residual: torch.Tensor | None,
        pair_valid: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, no, _ = object_tokens.shape
        ns = scene_tokens.shape[1]
        q = self.q(object_tokens).view(b, no, self.heads, self.head_dim)
        q = q + self.memory_q(memory_tokens).view(b, no, self.heads, self.head_dim)
        k = self.k(scene_tokens).view(b, ns, self.heads, self.head_dim)
        logits_h = torch.einsum("bihd,bjhd->bhij", _safe_normalize(q), _safe_normalize(k))
        logits = logits_h.mean(1) * math.sqrt(float(self.head_dim))

        if reprojection_residual is None:
            reprojection_residual = logits.new_zeros(logits.shape)
        if depth_residual is None:
            depth_residual = logits.new_zeros(logits.shape)
        geom = torch.stack(
            [
                reprojection_residual,
                depth_residual,
                reprojection_residual.square(),
                depth_residual.abs(),
            ],
            dim=-1,
        )
        logits = logits + self.logit_refine(geom).squeeze(-1)
        if pair_valid is not None:
            logits = logits.masked_fill(~pair_valid, -1.0e4)

        # Dual softmax gives a soft one-to-one assignment without a CPU
        # matching stage. Matchability acts as a learned dustbin probability.
        dual = torch.softmax(logits, dim=-1) * torch.softmax(logits, dim=-2)
        if pair_valid is not None:
            dual = dual * pair_valid.to(dtype=dual.dtype)
        matchability = torch.sigmoid(self.matchability(object_tokens)).squeeze(-1)
        correspondence = dual * matchability[..., None]

        value = self.v(scene_tokens)
        mass = correspondence.sum(-1, keepdim=True)
        normalized = correspondence / mass.clamp_min(1.0e-8)
        observed = torch.einsum("bij,bjd->bid", normalized, value)
        log_var = self.log_variance(observed).clamp(-7.0, 5.0)
        return correspondence, log_var, observed, logits


@dataclass
class SimilaritySolveResult:
    rotation: torch.Tensor
    translation: torch.Tensor
    scale: torch.Tensor
    covariance: torch.Tensor
    residual: torch.Tensor
    valid: torch.Tensor


def weighted_similarity_solve(
    object_xyz: torch.Tensor,
    scene_xyz: torch.Tensor,
    correspondence: torch.Tensor,
    log_variance: torch.Tensor,
    solve_scale: bool,
    scale_min: float,
    scale_max: float,
) -> SimilaritySolveResult:
    mass = correspondence.sum(-1)
    normalized = correspondence / mass[..., None].clamp_min(1.0e-8)
    matched_scene = torch.einsum("bij,bjk->bik", normalized, scene_xyz)
    precision = torch.exp(-log_variance).mean(-1)
    weight = mass * precision
    weight = weight / weight.sum(-1, keepdim=True).clamp_min(1.0e-8)

    mx = torch.einsum("bi,bij->bj", weight, object_xyz)
    my = torch.einsum("bi,bij->bj", weight, matched_scene)
    x = object_xyz - mx[:, None]
    y = matched_scene - my[:, None]
    cov = torch.einsum("bi,bij,bik->bjk", weight, y, x)
    u, singular, vh = torch.linalg.svd(cov, full_matrices=False)
    det = torch.det(u @ vh)
    fix = torch.ones_like(singular)
    fix[:, -1] = torch.where(det < 0, -1.0, 1.0)
    rotation = u @ torch.diag_embed(fix) @ vh

    if solve_scale:
        numerator = (singular * fix).sum(-1)
        denominator = torch.einsum("bi,bij,bij->b", weight, x, x).clamp_min(1.0e-8)
        scale = (numerator / denominator).clamp(float(scale_min), float(scale_max))
    else:
        scale = torch.ones(object_xyz.shape[0], device=object_xyz.device, dtype=object_xyz.dtype)
    translation = my - scale[:, None] * torch.einsum("bij,bj->bi", rotation, mx)
    prediction = scale[:, None, None] * torch.einsum("bij,bnj->bni", rotation, object_xyz) + translation[:, None]
    residual_vec = matched_scene - prediction
    residual = torch.sqrt((weight[..., None] * residual_vec.square()).sum((1, 2)).clamp_min(1.0e-10))
    covariance = torch.einsum("bi,bij,bik->bjk", weight, residual_vec, residual_vec)
    valid = (
        torch.isfinite(rotation).all((1, 2)) & torch.isfinite(translation).all(1) & (mass > 1.0e-4).sum(1).ge(6)
    )
    return SimilaritySolveResult(rotation, translation, scale, covariance, residual, valid)


class PoseBeliefTransport(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.frame_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 4),
        )

    def frame_parameters(
        self, pooled: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.frame_head(pooled)
        observability = torch.sigmoid(raw[:, 0])
        temperature = F.softplus(raw[:, 1]) + 0.05
        rot_noise = F.softplus(raw[:, 2]) + 0.01
        trans_noise = F.softplus(raw[:, 3]) + 1.0e-3
        return observability, temperature, rot_noise, trans_noise

    def forward(
        self,
        current_pose: torch.Tensor,
        current_emission: torch.Tensor,
        previous_pose: torch.Tensor | None,
        previous_log_weight: torch.Tensor | None,
        observability: torch.Tensor,
        temperature: torch.Tensor,
        rot_noise: torch.Tensor,
        trans_noise: torch.Tensor,
    ) -> torch.Tensor:
        emission = observability[:, None] * current_emission / temperature[:, None]
        if previous_pose is None or previous_log_weight is None:
            return torch.log_softmax(emission, dim=-1)
        rc = current_pose[:, :, :3, :3]
        rp = previous_pose[:, :, :3, :3]
        tc = current_pose[:, :, :3, 3]
        tp = previous_pose[:, :, :3, 3]
        rot = _rotation_geodesic_matrix(rc[:, :, None], rp[:, None])
        trans = (tc[:, :, None] - tp[:, None]).norm(dim=-1)
        transition = -0.5 * (rot / rot_noise[:, None, None]).square()
        transition = transition - 0.5 * (trans / trans_noise[:, None, None]).square()
        transported = torch.logsumexp(previous_log_weight[:, None] + transition, dim=-1)
        return torch.log_softmax(emission + transported, dim=-1)


@dataclass
class PersistentCorrespondenceBeliefOutput:
    rotation: torch.Tensor
    translation: torch.Tensor
    scale: torch.Tensor
    covariance: torch.Tensor
    residual: torch.Tensor
    correspondence: torch.Tensor
    correspondence_logits: torch.Tensor
    log_variance: torch.Tensor
    memory: torch.Tensor
    observability: torch.Tensor
    temperature: torch.Tensor
    transition_rot_noise: torch.Tensor
    transition_trans_noise: torch.Tensor
    valid: torch.Tensor


class PersistentCorrespondenceBeliefMoT(nn.Module):
    """Object-scene MoT with object-indexed persistent memory and pose solver."""

    def __init__(
        self,
        object_dim: int,
        scene_dim: int,
        d_model: int = 256,
        heads: int = 8,
        object_layers: int = 3,
        scene_layers: int = 3,
        dropout: float = 0.05,
        solve_scale: bool = True,
        scale_min: float = 0.25,
        scale_max: float = 4.0,
        memory_momentum: float = 0.92,
    ):
        super().__init__()
        self.solve_scale = solve_scale
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.memory_momentum = memory_momentum
        self.object_encoder = TokenEncoder(object_dim, 3, d_model, object_layers, heads, dropout)
        self.scene_encoder = TokenEncoder(scene_dim, 3, d_model, scene_layers, heads, dropout)
        self.correspondence = GeometryBiasedCorrespondence(d_model, heads, dropout)
        self.memory_gate = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.belief = PoseBeliefTransport(d_model)

    def initial_memory(self, object_feat: torch.Tensor, object_xyz: torch.Tensor) -> torch.Tensor:
        return self.object_encoder(object_feat, object_xyz)

    def forward(
        self,
        object_feat: torch.Tensor,
        object_xyz: torch.Tensor,
        scene_feat: torch.Tensor,
        scene_xyz: torch.Tensor,
        memory: torch.Tensor | None = None,
        reprojection_residual: torch.Tensor | None = None,
        depth_residual: torch.Tensor | None = None,
        pair_valid: torch.Tensor | None = None,
    ) -> PersistentCorrespondenceBeliefOutput:
        obj = self.object_encoder(object_feat, object_xyz)
        scene = self.scene_encoder(scene_feat, scene_xyz)
        if memory is None:
            memory = obj
        corr, log_var, observed, logits = self.correspondence(
            obj,
            scene,
            memory,
            reprojection_residual,
            depth_residual,
            pair_valid,
        )
        solve = weighted_similarity_solve(
            object_xyz,
            scene_xyz,
            corr,
            log_var,
            self.solve_scale,
            self.scale_min,
            self.scale_max,
        )
        memory_weight = torch.sigmoid(self.memory_gate(torch.cat([memory, observed], dim=-1)))
        update = memory_weight * observed + (1.0 - memory_weight) * memory
        new_memory = self.memory_momentum * memory + (1.0 - self.memory_momentum) * update
        pooled = (observed * corr.sum(-1, keepdim=True)).mean(1)
        obs, temp, rot_noise, trans_noise = self.belief.frame_parameters(pooled)
        return PersistentCorrespondenceBeliefOutput(
            rotation=solve.rotation,
            translation=solve.translation,
            scale=solve.scale,
            covariance=solve.covariance,
            residual=solve.residual,
            correspondence=corr,
            correspondence_logits=logits,
            log_variance=log_var,
            memory=new_memory,
            observability=obs,
            temperature=temp,
            transition_rot_noise=rot_noise,
            transition_trans_noise=trans_noise,
            valid=solve.valid,
        )


class CorrespondenceSetMoT(nn.Module):
    """Sparse match-set encoder used by the online correspondence solver.

    Each item is one object-to-scene match. The network predicts match
    reliability and a candidate-level observability score. It intentionally
    does not regress a pose; the weighted geometric solver remains the only
    pose-producing head.
    """

    def __init__(
        self,
        in_dim: int,
        d_model: int = 128,
        heads: int = 4,
        layers: int = 4,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.input = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(block, num_layers=layers)
        self.reliability = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.log_variance = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.quality = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self, feature: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encoder(self.input(feature), src_key_padding_mask=~valid)
        reliability = self.reliability(z).squeeze(-1)
        log_variance = self.log_variance(z).squeeze(-1).clamp(-7.0, 5.0)
        masked = z.masked_fill(~valid[..., None], 0.0)
        mean = masked.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        max_value = z.masked_fill(~valid[..., None], -1.0e4).max(1).values
        quality = self.quality(torch.cat([mean, max_value], dim=-1)).squeeze(-1)
        return reliability, log_variance, quality


@dataclass
class SequenceCorrespondenceBeliefOutput:
    match_logits: torch.Tensor
    match_log_variance: torch.Tensor
    candidate_emission: torch.Tensor
    posterior_log_weight: torch.Tensor
    rotation: torch.Tensor
    translation: torch.Tensor
    scale: torch.Tensor
    residual: torch.Tensor
    observability: torch.Tensor
    reset_probability: torch.Tensor
    memory_write: torch.Tensor
    keyframe_similarity: torch.Tensor
    anchor_transition_similarity: torch.Tensor
    memory: torch.Tensor
    valid: torch.Tensor


def weighted_match_similarity_solve(
    object_xyz: torch.Tensor,
    scene_xyz: torch.Tensor,
    weight: torch.Tensor,
    valid: torch.Tensor,
    solve_scale: bool,
    scale_min: float,
    scale_max: float,
) -> SimilaritySolveResult:
    """Solve one similarity transform for each direct match set.

    Shapes are ``[B, N, 3]`` for coordinates and ``[B, N]`` for weights.
    Invalid/padded matches have exactly zero mass.
    """

    # Transformer features may run under AMP, but the complete geometric solve
    # stays in FP32. CUDA batched SVD/determinant are unavailable for FP16 and
    # mixed precision here also destabilizes nearly symmetric match sets.
    with torch.autocast(device_type=object_xyz.device.type, enabled=False):
        weight = weight.float() * valid.to(dtype=torch.float32)
        object_xyz = object_xyz.float()
        scene_xyz = scene_xyz.float()
        mass = weight.sum(-1, keepdim=True)
        normalized = weight / mass.clamp_min(1.0e-8)
        mx = torch.einsum("bn,bnd->bd", normalized, object_xyz)
        my = torch.einsum("bn,bnd->bd", normalized, scene_xyz)
        x = object_xyz - mx[:, None]
        y = scene_xyz - my[:, None]
        covariance_xy = torch.einsum("bn,bni,bnj->bij", normalized, y, x)
        u, singular, vh = torch.linalg.svd(covariance_xy, full_matrices=False)
        sign = torch.ones_like(singular)
        sign[:, -1] = torch.where(torch.det(u @ vh) < 0.0, -1.0, 1.0)
        rotation = u @ torch.diag_embed(sign) @ vh
        if solve_scale:
            denominator = torch.einsum("bn,bni,bni->b", normalized, x, x).clamp_min(1.0e-8)
            scale = ((singular * sign).sum(-1) / denominator).clamp(float(scale_min), float(scale_max))
        else:
            scale = torch.ones(object_xyz.shape[0], device=object_xyz.device, dtype=torch.float32)
        translation = my - scale[:, None] * torch.einsum("bij,bj->bi", rotation, mx)
        prediction = (
            scale[:, None, None] * torch.einsum("bij,bnj->bni", rotation, object_xyz) + translation[:, None]
        )
        residual_vec = scene_xyz - prediction
        residual = torch.sqrt((normalized[..., None] * residual_vec.square()).sum((1, 2)).clamp_min(1.0e-10))
        covariance = torch.einsum("bn,bni,bnj->bij", normalized, residual_vec, residual_vec)
        solve_valid = valid.sum(-1).ge(6) & mass.squeeze(-1).gt(1.0e-5)
        solve_valid = solve_valid & torch.isfinite(rotation).all((1, 2)) & torch.isfinite(translation).all(1)
    return SimilaritySolveResult(rotation, translation, scale, covariance, residual, solve_valid)


def _skew(vector: torch.Tensor) -> torch.Tensor:
    x, y, z = vector.unbind(-1)
    zero = torch.zeros_like(x)
    return torch.stack(
        [zero, -z, y, z, zero, -x, -y, x, zero],
        dim=-1,
    ).reshape(*vector.shape[:-1], 3, 3)


def _so3_exp_vector(vector: torch.Tensor) -> torch.Tensor:
    theta2 = vector.square().sum(-1, keepdim=True)
    theta = theta2.sqrt()
    a = torch.where(theta > 1.0e-4, torch.sin(theta) / theta, 1.0 - theta2 / 6.0 + theta2.square() / 120.0)
    b = torch.where(
        theta > 1.0e-4, (1.0 - torch.cos(theta)) / theta2, 0.5 - theta2 / 24.0 + theta2.square() / 720.0
    )
    K = _skew(vector)
    identity = torch.eye(3, device=vector.device, dtype=vector.dtype).expand(*vector.shape[:-1], 3, 3)
    return identity + a[..., None] * K + b[..., None] * (K @ K)


def weighted_match_gauss_newton_solve(
    object_xyz: torch.Tensor,
    scene_xyz: torch.Tensor,
    weight: torch.Tensor,
    valid: torch.Tensor,
    initial_pose: torch.Tensor,
    solve_scale: bool,
    scale_min: float,
    scale_max: float,
    iterations: int = 3,
    damping: float = 1.0e-4,
    max_rotation_step_deg: float = 10.0,
    max_translation_step_m: float = 0.03,
    max_log_scale_step: float = 0.08,
    robust_scale: torch.Tensor | None = None,
) -> SimilaritySolveResult:
    """Differentiable damped Lie Gauss-Newton match solver.

    The candidate pose supplies the local basin. Unlike closed-form Kabsch, the
    backward pass does not differentiate singular vectors and remains stable
    for nearly symmetric or rank-deficient visible surfaces.
    """

    with torch.autocast(device_type=object_xyz.device.type, enabled=False):
        x = object_xyz.float()
        y = scene_xyz.float()
        weight = weight.float() * valid.to(dtype=torch.float32)
        pose = initial_pose.float()
        base_block = pose[:, :3, :3]
        scale = torch.det(base_block).abs().clamp_min(1.0e-12).pow(1.0 / 3.0)
        rotation = base_block / scale[:, None, None]
        translation = pose[:, :3, 3]
        dof = 7 if solve_scale else 6
        identity_dof = torch.eye(dof, device=x.device, dtype=torch.float32)[None]
        max_rotation = math.radians(float(max_rotation_step_deg))

        robust_scale_fp32 = None
        if robust_scale is not None:
            robust_scale_fp32 = robust_scale.float().reshape(-1, 1).clamp_min(1.0e-6)
        effective_weight = weight
        for _ in range(int(iterations)):
            rotated = scale[:, None, None] * torch.einsum("bij,bnj->bni", rotation, x)
            prediction = rotated + translation[:, None]
            residual_vec = prediction - y
            effective_weight = weight
            if robust_scale_fp32 is not None:
                residual_norm = torch.linalg.norm(residual_vec, dim=-1)
                ratio2 = (residual_norm / robust_scale_fp32).square()
                effective_weight = effective_weight / (1.0 + ratio2)
            jacobian_rotation = -_skew(rotated)
            jacobian_translation = torch.eye(3, device=x.device, dtype=torch.float32).reshape(1, 1, 3, 3)
            jacobian_translation = jacobian_translation.expand(x.shape[0], x.shape[1], 3, 3)
            pieces = [jacobian_rotation, jacobian_translation]
            if solve_scale:
                pieces.append(rotated[..., None])
            jacobian = torch.cat(pieces, dim=-1)
            normal = torch.einsum("bn,bnri,bnrj->bij", effective_weight, jacobian, jacobian)
            rhs = torch.einsum("bn,bnri,bnr->bi", effective_weight, jacobian, residual_vec)
            mass = effective_weight.sum(-1).clamp_min(1.0e-6)
            normal = normal / mass[:, None, None] + float(damping) * identity_dof
            rhs = rhs / mass[:, None]
            delta = -torch.linalg.solve(normal, rhs[..., None]).squeeze(-1)
            rotation_step = delta[:, :3]
            rotation_norm = rotation_step.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
            rotation_step = rotation_step * torch.clamp(max_rotation / rotation_norm, max=1.0)
            translation_step = delta[:, 3:6]
            translation_norm = translation_step.norm(dim=-1, keepdim=True).clamp_min(1.0e-8)
            translation_step = translation_step * torch.clamp(
                float(max_translation_step_m) / translation_norm, max=1.0
            )
            rotation = _so3_exp_vector(rotation_step) @ rotation
            translation = translation + translation_step
            if solve_scale:
                log_step = delta[:, 6].clamp(-float(max_log_scale_step), float(max_log_scale_step))
                scale = (scale * torch.exp(log_step)).clamp(float(scale_min), float(scale_max))

        prediction = scale[:, None, None] * torch.einsum("bij,bnj->bni", rotation, x) + translation[:, None]
        residual_vec = y - prediction
        effective_weight = weight
        if robust_scale_fp32 is not None:
            residual_norm = torch.linalg.norm(residual_vec, dim=-1)
            ratio2 = (residual_norm / robust_scale_fp32).square()
            effective_weight = effective_weight / (1.0 + ratio2)
        normalized = effective_weight / effective_weight.sum(-1, keepdim=True).clamp_min(1.0e-8)
        residual = torch.sqrt((normalized[..., None] * residual_vec.square()).sum((1, 2)).clamp_min(1.0e-10))
        covariance = torch.einsum("bn,bni,bnj->bij", normalized, residual_vec, residual_vec)
        effective_support = (effective_weight > 1.0e-6).sum(-1)
        solve_valid = valid.sum(-1).ge(6) & effective_support.ge(6) & effective_weight.sum(-1).gt(1.0e-5)
        solve_valid = solve_valid & torch.isfinite(rotation).all((1, 2)) & torch.isfinite(translation).all(1)
    return SimilaritySolveResult(rotation, translation, scale, covariance, residual, solve_valid)


class SequenceCorrespondenceBeliefMoT(nn.Module):
    """Recurrent match-field solver with object-indexed canonical memory.

    The module consumes contiguous frame windows. Candidate correspondences are
    encoded jointly, solved geometrically on GPU, transported as a normalized
    pose posterior, and used to update a guarded object-anchor memory. It never
    directly regresses a pose matrix.
    """

    def __init__(
        self,
        match_dim: int,
        d_model: int = 128,
        heads: int = 4,
        layers: int = 3,
        dropout: float = 0.05,
        solve_scale: bool = False,
        scale_min: float = 0.75,
        scale_max: float = 1.25,
        memory_momentum: float = 0.95,
        keyframe_slots: int = 4,
        use_keyframe_memory: bool = False,
        hypothesis_conditioned_memory: bool = False,
        min_rot_noise_deg: float = 2.0,
        min_trans_noise_m: float = 0.002,
        use_canonical_memory: bool = True,
        use_posterior_weighted_memory: bool = True,
        use_memory_write_gate: bool = True,
        use_temporal_transport: bool = True,
        use_reset: bool = True,
        use_observability_temperature: bool = True,
        use_anchor_transition: bool = True,
        use_learned_transition_noise: bool = True,
        detach_solver_grad: bool = False,
    ):
        super().__init__()
        self.solve_scale = solve_scale
        self.scale_min = scale_min
        self.scale_max = scale_max
        self.memory_momentum = memory_momentum
        self.keyframe_slots = keyframe_slots
        self.use_keyframe_memory = use_keyframe_memory
        self.hypothesis_conditioned_memory = hypothesis_conditioned_memory
        self.min_rot_noise = math.radians(min_rot_noise_deg)
        self.min_trans_noise = min_trans_noise_m
        self.use_canonical_memory = bool(use_canonical_memory)
        self.use_posterior_weighted_memory = bool(use_posterior_weighted_memory)
        self.use_memory_write_gate = bool(use_memory_write_gate)
        self.use_temporal_transport = bool(use_temporal_transport)
        self.use_reset = bool(use_reset)
        self.use_observability_temperature = bool(use_observability_temperature)
        self.use_anchor_transition = bool(use_anchor_transition)
        self.use_learned_transition_noise = bool(use_learned_transition_noise)
        self.detach_solver_grad = bool(detach_solver_grad)
        self.input = nn.Sequential(
            nn.LayerNorm(match_dim),
            nn.Linear(match_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.memory_projection = nn.Linear(d_model, d_model, bias=False)
        block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.match_encoder = nn.TransformerEncoder(block, num_layers=layers)
        self.reliability = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.log_variance = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.candidate_head = nn.Sequential(
            nn.LayerNorm(2 * d_model + 3),
            nn.Linear(2 * d_model + 3, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.frame_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 5),
        )
        self.write_gate = nn.Sequential(
            nn.LayerNorm(2 * d_model),
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.keyframe_strength = nn.Parameter(torch.tensor(-0.4))
        self.anchor_transition_strength = nn.Parameter(torch.tensor(-1.0))

    @staticmethod
    def _gather_memory(memory: torch.Tensor, anchor_index: torch.Tensor) -> torch.Tensor:
        batch, hypotheses, matches = anchor_index.shape
        d_model = memory.shape[-1]
        if memory.ndim == 4:
            return torch.gather(
                memory,
                2,
                anchor_index[..., None].expand(batch, hypotheses, matches, d_model),
            )
        expanded = memory[:, None].expand(batch, hypotheses, memory.shape[1], d_model)
        return torch.gather(expanded, 2, anchor_index[..., None].expand(batch, hypotheses, matches, d_model))

    @staticmethod
    def _transition_logits(
        previous_rotation: torch.Tensor,
        previous_translation: torch.Tensor,
        current_rotation: torch.Tensor,
        current_translation: torch.Tensor,
        rot_noise: torch.Tensor,
        trans_noise: torch.Tensor,
    ) -> torch.Tensor:
        relative = current_rotation[:, :, None] @ previous_rotation[:, None].transpose(-1, -2)
        cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(-1.0, 1.0)
        vee = torch.stack(
            [
                relative[..., 2, 1] - relative[..., 1, 2],
                relative[..., 0, 2] - relative[..., 2, 0],
                relative[..., 1, 0] - relative[..., 0, 1],
            ],
            dim=-1,
        )
        sine = 0.5 * torch.sqrt(vee.square().sum(-1) + 1.0e-12)
        rotation_distance = torch.atan2(sine, cosine)
        translation_distance = (current_translation[:, :, None] - previous_translation[:, None]).norm(dim=-1)
        transition = -0.5 * (rotation_distance / rot_noise[:, None, None]).square()
        transition = transition - 0.5 * (translation_distance / trans_noise[:, None, None]).square()
        return transition

    @staticmethod
    def _pose_transport(
        previous_rotation: torch.Tensor,
        previous_translation: torch.Tensor,
        current_rotation: torch.Tensor,
        current_translation: torch.Tensor,
        previous_log_weight: torch.Tensor,
        rot_noise: torch.Tensor,
        trans_noise: torch.Tensor,
    ) -> torch.Tensor:
        transition = SequenceCorrespondenceBeliefMoT._transition_logits(
            previous_rotation,
            previous_translation,
            current_rotation,
            current_translation,
            rot_noise,
            trans_noise,
        )
        return torch.logsumexp(previous_log_weight[:, None] + transition, dim=-1)

    def forward(
        self,
        feature: torch.Tensor,
        object_xyz: torch.Tensor,
        scene_xyz: torch.Tensor,
        valid: torch.Tensor,
        anchor_index: torch.Tensor,
        candidate_pose: torch.Tensor,
        initial_memory: torch.Tensor | None = None,
    ) -> SequenceCorrespondenceBeliefOutput:
        """Run a contiguous sequence.

        Inputs use ``[B, T, H, N, ...]`` and anchor indices use
        ``[B, T, H, N]``. ``initial_memory`` is ``[B, A, D]``.
        """

        batch, frames, hypotheses, matches, _ = feature.shape
        anchor_count = int(anchor_index.max().detach().item()) + 1 if anchor_index.numel() else 1
        if initial_memory is None:
            if self.hypothesis_conditioned_memory:
                memory = feature.new_zeros(batch, hypotheses, anchor_count, self.memory_projection.in_features)
            else:
                memory = feature.new_zeros(batch, anchor_count, self.memory_projection.in_features)
        else:
            memory = initial_memory

        logits_seq = []
        logvar_seq = []
        emission_seq = []
        posterior_seq = []
        rotation_seq = []
        translation_seq = []
        scale_seq = []
        residual_seq = []
        observability_seq = []
        reset_seq = []
        write_seq = []
        keyframe_similarity_seq = []
        anchor_transition_seq = []
        valid_seq = []
        previous_rotation = previous_translation = previous_log_weight = None
        previous_rot_noise = previous_trans_noise = None
        previous_anchor_embedding = previous_anchor_valid = None
        keyframe_memory = feature.new_zeros(batch, self.keyframe_slots, self.memory_projection.in_features)
        keyframe_valid = torch.zeros(batch, self.keyframe_slots, device=feature.device, dtype=torch.bool)

        for frame_index in range(frames):
            feat_t = feature[:, frame_index]
            valid_t = valid[:, frame_index]
            anchors_t = anchor_index[:, frame_index].clamp(0, memory.shape[-2] - 1)
            memory_t = memory
            if (
                self.use_canonical_memory
                and self.hypothesis_conditioned_memory
                and previous_log_weight is not None
                and self.use_temporal_transport
            ):
                base_rotation = candidate_pose[:, frame_index, :, :3, :3]
                base_scale = torch.det(base_rotation).abs().clamp_min(1.0e-8).pow(1.0 / 3.0)
                base_rotation = base_rotation / base_scale[..., None, None]
                base_translation = candidate_pose[:, frame_index, :, :3, 3]
                memory_transition = self._transition_logits(
                    previous_rotation,
                    previous_translation,
                    base_rotation,
                    base_translation,
                    previous_rot_noise,
                    previous_trans_noise,
                )
                if self.use_posterior_weighted_memory:
                    ancestor_weight = torch.softmax(previous_log_weight[:, None] + memory_transition, dim=-1)
                else:
                    ancestor_weight = torch.softmax(memory_transition, dim=-1)
                memory_t = torch.einsum("bhk,bkad->bhad", ancestor_weight, memory)
            encoded = self.input(feat_t)
            if self.use_canonical_memory:
                encoded = encoded + self.memory_projection(self._gather_memory(memory_t, anchors_t))
            flat = encoded.reshape(batch * hypotheses, matches, -1)
            flat_valid = valid_t.reshape(batch * hypotheses, matches)
            safe_valid = flat_valid.clone()
            empty_rows = ~safe_valid.any(-1)
            if empty_rows.any():
                safe_valid[empty_rows, 0] = True
            encoded = self.match_encoder(flat, src_key_padding_mask=~safe_valid)
            encoded = encoded.masked_fill(~flat_valid[..., None], 0.0)
            encoded = encoded.reshape(batch, hypotheses, matches, -1)
            match_logits = self.reliability(encoded).squeeze(-1)
            match_logvar = self.log_variance(encoded).squeeze(-1).clamp(-7.0, 5.0)
            weight = torch.sigmoid(match_logits - match_logvar) * valid_t.to(dtype=encoded.dtype)
            solve = weighted_match_gauss_newton_solve(
                object_xyz[:, frame_index].reshape(batch * hypotheses, matches, 3),
                scene_xyz[:, frame_index].reshape(batch * hypotheses, matches, 3),
                weight.reshape(batch * hypotheses, matches),
                flat_valid,
                candidate_pose[:, frame_index].reshape(batch * hypotheses, 4, 4),
                self.solve_scale,
                self.scale_min,
                self.scale_max,
            )
            rotation = solve.rotation.reshape(batch, hypotheses, 3, 3)
            translation = solve.translation.reshape(batch, hypotheses, 3)
            scale = solve.scale.reshape(batch, hypotheses)
            residual = solve.residual.reshape(batch, hypotheses)
            if self.detach_solver_grad:
                rotation = rotation.detach()
                translation = translation.detach()
                scale = scale.detach()
                residual = residual.detach()
            solve_valid = solve.valid.reshape(batch, hypotheses)

            masked = encoded.masked_fill(~valid_t[..., None], 0.0)
            mean = masked.sum(2) / valid_t.sum(2, keepdim=True).clamp_min(1)
            maximum = encoded.masked_fill(~valid_t[..., None], -1.0e4).max(2).values
            match_mass = weight.sum(-1) / valid_t.sum(-1).clamp_min(1)
            residual_feature = residual.detach().clamp_max(1.0)
            valid_feature = solve_valid.to(dtype=encoded.dtype)
            emission = self.candidate_head(
                torch.cat(
                    [mean, maximum, match_mass[..., None], residual_feature[..., None], valid_feature[..., None]],
                    dim=-1,
                )
            ).squeeze(-1)
            if self.use_keyframe_memory:
                candidate_unit = _safe_normalize(mean.float())
                keyframe_unit = _safe_normalize(keyframe_memory.float())
                keyframe_scores = torch.einsum("bhd,bkd->bhk", candidate_unit, keyframe_unit)
                keyframe_scores = keyframe_scores.masked_fill(~keyframe_valid[:, None], -1.0e4)
                has_keyframe = keyframe_valid.any(-1)
                keyframe_similarity = keyframe_scores.max(-1).values
                keyframe_similarity = torch.where(
                    has_keyframe[:, None], keyframe_similarity, torch.zeros_like(keyframe_similarity)
                )
                emission = emission + F.softplus(self.keyframe_strength) * keyframe_similarity.to(
                    dtype=emission.dtype
                )
            else:
                keyframe_similarity = emission.new_zeros(batch, hypotheses)
            emission = emission.masked_fill(~solve_valid, -1.0e4)

            anchor_sum = encoded.new_zeros(batch, hypotheses, memory.shape[-2], encoded.shape[-1])
            anchor_mass = encoded.new_zeros(batch, hypotheses, memory.shape[-2])
            anchor_sum.scatter_add_(2, anchors_t[..., None].expand_as(encoded), encoded * weight[..., None])
            anchor_mass.scatter_add_(2, anchors_t, weight)
            anchor_embedding = anchor_sum / anchor_mass[..., None].clamp_min(1.0e-6)
            anchor_embedding = _safe_normalize(anchor_embedding.float()).to(dtype=encoded.dtype)
            anchor_valid_now = anchor_mass.gt(1.0e-5)

            candidate_probability = torch.softmax(emission.detach(), dim=-1)
            pooled = torch.einsum("bh,bhd->bd", candidate_probability, mean)
            frame_raw = self.frame_head(pooled)
            if self.use_observability_temperature:
                observability = torch.sigmoid(frame_raw[:, 0])
                temperature = F.softplus(frame_raw[:, 1]) + 0.05
            else:
                observability = torch.ones_like(frame_raw[:, 0])
                temperature = torch.ones_like(frame_raw[:, 1])
            if self.use_learned_transition_noise:
                rot_noise = F.softplus(frame_raw[:, 2]) + self.min_rot_noise
                trans_noise = F.softplus(frame_raw[:, 3]) + self.min_trans_noise
            else:
                rot_noise = torch.full_like(frame_raw[:, 2], self.min_rot_noise)
                trans_noise = torch.full_like(frame_raw[:, 3], self.min_trans_noise)
            reset_probability = (
                torch.sigmoid(frame_raw[:, 4]) if self.use_reset else torch.zeros_like(frame_raw[:, 4])
            )
            current_emission = observability[:, None] * emission / temperature[:, None]
            if previous_log_weight is None or not self.use_temporal_transport:
                posterior = torch.log_softmax(current_emission, dim=-1)
                anchor_transition_similarity = emission.new_zeros(batch, hypotheses, hypotheses)
            else:
                transition = self._transition_logits(
                    previous_rotation,
                    previous_translation,
                    rotation,
                    translation,
                    rot_noise,
                    trans_noise,
                )
                overlap = anchor_valid_now[:, :, None] & previous_anchor_valid[:, None]
                anchor_similarity = torch.einsum(
                    "bhad,bkad->bhka", anchor_embedding.float(), previous_anchor_embedding.float()
                )
                anchor_transition_similarity = (anchor_similarity * overlap.to(dtype=anchor_similarity.dtype)).sum(
                    -1
                ) / overlap.sum(-1).clamp_min(1)
                if self.use_anchor_transition:
                    transition = (
                        transition + F.softplus(self.anchor_transition_strength) * anchor_transition_similarity
                    )
                transported = torch.logsumexp(previous_log_weight[:, None] + transition, dim=-1)
                local = transported + current_emission + torch.log1p(-reset_probability).unsqueeze(-1)
                global_reset = torch.log_softmax(current_emission, dim=-1) + torch.log(
                    reset_probability.clamp_min(1.0e-6)
                ).unsqueeze(-1)
                posterior = torch.log_softmax(torch.logaddexp(local, global_reset), dim=-1)

            posterior_probability = posterior.exp()
            if self.use_posterior_weighted_memory:
                memory_hypothesis_probability = posterior_probability
            else:
                memory_hypothesis_probability = solve_valid.to(dtype=posterior_probability.dtype)
                memory_hypothesis_probability = memory_hypothesis_probability / memory_hypothesis_probability.sum(
                    -1, keepdim=True
                ).clamp_min(1.0)
            token_probability = memory_hypothesis_probability[:, :, None] * weight
            token_probability = token_probability * valid_t.to(dtype=token_probability.dtype)
            frame_observed = torch.einsum("bhn,bhnd->bd", token_probability, encoded)
            frame_observed = (
                frame_observed / token_probability.sum((1, 2), keepdim=False).clamp_min(1.0e-6)[:, None]
            )
            posterior_entropy = -(posterior_probability * posterior).sum(-1)
            posterior_confidence = 1.0 - posterior_entropy / math.log(max(hypotheses, 2))
            if not self.use_canonical_memory:
                write_probability = observability.new_zeros(batch)
                candidate_write = observability.new_zeros(batch, hypotheses)
            elif self.hypothesis_conditioned_memory:
                candidate_mass = weight.sum(-1).clamp_min(1.0e-6)
                candidate_observed = torch.einsum("bhn,bhnd->bhd", weight, encoded) / candidate_mass[..., None]
                candidate_memory_summary = memory_t.mean(2)
                if self.use_memory_write_gate:
                    candidate_write = observability[:, None] * torch.sigmoid(
                        self.write_gate(torch.cat([candidate_memory_summary, candidate_observed], dim=-1))
                    ).squeeze(-1)
                    candidate_write = candidate_write * (1.0 - reset_probability[:, None])
                else:
                    candidate_write = solve_valid.to(dtype=observability.dtype)
                write_probability = (memory_hypothesis_probability * candidate_write).sum(-1)
            else:
                memory_summary = memory_t.mean(1)
                if self.use_memory_write_gate:
                    write_probability = observability * torch.sigmoid(
                        self.write_gate(torch.cat([memory_summary, frame_observed], dim=-1))
                    ).squeeze(-1)
                    write_probability = write_probability * posterior_confidence.clamp(0.0, 1.0)
                    write_probability = write_probability * (1.0 - reset_probability)
                else:
                    write_probability = solve_valid.any(-1).to(dtype=observability.dtype)

            if self.use_keyframe_memory:
                selected_embedding = torch.einsum("bh,bhd->bd", posterior_probability, mean)
                slot = frame_index % self.keyframe_slots
                slot_rate = write_probability[:, None]
                slot_mask = F.one_hot(
                    torch.full((batch,), slot, device=feature.device, dtype=torch.long),
                    num_classes=self.keyframe_slots,
                ).to(dtype=keyframe_memory.dtype)
                blended_slot = (1.0 - slot_rate) * keyframe_memory[:, slot] + slot_rate * selected_embedding
                keyframe_memory = (
                    keyframe_memory * (1.0 - slot_mask[..., None]) + blended_slot[:, None] * slot_mask[..., None]
                )
                keyframe_valid = keyframe_valid | (slot_mask.bool() & write_probability.gt(0.15)[:, None])

            if self.use_canonical_memory and self.hypothesis_conditioned_memory:
                memory_sum = torch.zeros_like(memory_t)
                memory_mass = memory_t.new_zeros(batch, hypotheses, memory_t.shape[2])
                memory_source = (encoded * weight[..., None]).to(dtype=memory_sum.dtype)
                memory_sum.scatter_add_(2, anchors_t[..., None].expand_as(encoded), memory_source)
                memory_mass.scatter_add_(2, anchors_t, weight.to(memory_mass.dtype))
                observed_memory = memory_sum / memory_mass[..., None].clamp_min(1.0e-6)
                has_observation = memory_mass.gt(1.0e-6)[..., None]
                update_rate = (1.0 - self.memory_momentum) * candidate_write[:, :, None, None]
                updated = (1.0 - update_rate) * memory_t + update_rate * observed_memory
                memory = torch.where(has_observation, updated, memory_t)
            elif self.use_canonical_memory:
                memory_sum = torch.zeros_like(memory_t)
                memory_mass = memory_t.new_zeros(batch, memory_t.shape[1])
                for hypothesis in range(hypotheses):
                    idx = anchors_t[:, hypothesis]
                    src = (encoded[:, hypothesis] * token_probability[:, hypothesis, :, None]).to(
                        dtype=memory_sum.dtype
                    )
                    memory_sum.scatter_add_(1, idx[..., None].expand_as(src), src)
                    memory_mass.scatter_add_(1, idx, token_probability[:, hypothesis].to(memory_mass.dtype))
                observed_memory = memory_sum / memory_mass[..., None].clamp_min(1.0e-6)
                has_observation = memory_mass.gt(1.0e-6)[..., None]
                update_rate = (1.0 - self.memory_momentum) * write_probability[:, None, None]
                updated = (1.0 - update_rate) * memory_t + update_rate * observed_memory
                memory = torch.where(has_observation, updated, memory_t)

            logits_seq.append(match_logits)
            logvar_seq.append(match_logvar)
            emission_seq.append(emission)
            posterior_seq.append(posterior)
            rotation_seq.append(rotation)
            translation_seq.append(translation)
            scale_seq.append(scale)
            residual_seq.append(residual)
            observability_seq.append(observability)
            reset_seq.append(reset_probability)
            write_seq.append(write_probability)
            keyframe_similarity_seq.append(keyframe_similarity)
            anchor_transition_seq.append(anchor_transition_similarity)
            valid_seq.append(solve_valid)
            previous_rotation = rotation
            previous_translation = translation
            previous_log_weight = posterior
            previous_rot_noise = rot_noise
            previous_trans_noise = trans_noise
            previous_anchor_embedding = anchor_embedding
            previous_anchor_valid = anchor_valid_now

        return SequenceCorrespondenceBeliefOutput(
            match_logits=torch.stack(logits_seq, dim=1),
            match_log_variance=torch.stack(logvar_seq, dim=1),
            candidate_emission=torch.stack(emission_seq, dim=1),
            posterior_log_weight=torch.stack(posterior_seq, dim=1),
            rotation=torch.stack(rotation_seq, dim=1),
            translation=torch.stack(translation_seq, dim=1),
            scale=torch.stack(scale_seq, dim=1),
            residual=torch.stack(residual_seq, dim=1),
            observability=torch.stack(observability_seq, dim=1),
            reset_probability=torch.stack(reset_seq, dim=1),
            memory_write=torch.stack(write_seq, dim=1),
            keyframe_similarity=torch.stack(keyframe_similarity_seq, dim=1),
            anchor_transition_similarity=torch.stack(anchor_transition_seq, dim=1),
            memory=memory,
            valid=torch.stack(valid_seq, dim=1),
        )
