"""Solver-coupled correspondence MoT for recording-local pose belief updates.

The model never regresses an unconstrained pose. It constructs a
pose-conditioned object-to-scene correspondence field, measures each existing
pose hypothesis with a bounded differentiable solver, and predicts only a
small correction to the structured reconstruction score.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn

from mot_adapter.models.persistent_correspondence_belief_mot import (
    SimilaritySolveResult,
    weighted_match_gauss_newton_solve,
)


def _normalize(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1.0e-6)


def _fourier(x: torch.Tensor, bands: int = 4) -> torch.Tensor:
    frequency = (2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)) * math.pi
    phase = x[..., None] * frequency
    return torch.cat((x, phase.sin().flatten(-2), phase.cos().flatten(-2)), dim=-1)


def _pose_chart(pose: torch.Tensor, diameter: torch.Tensor) -> torch.Tensor:
    block = pose[..., :3, :3]
    scale = torch.det(block).abs().clamp_min(1.0e-10).pow(1.0 / 3.0)
    rotation = block / scale[..., None, None]
    rotation_6d = rotation[..., :2].reshape(*rotation.shape[:-2], 6)
    # Translation can be arbitrarily large for failed seed candidates.  A raw
    # metric coordinate gives those failures disproportionate leverage in the
    # learned chart branch.  asinh is dimensionless, odd, and approximately
    # linear near the object while growing only logarithmically for outliers.
    translation = torch.asinh(pose[..., :3, 3] / diameter[..., None].clamp_min(1.0e-6))
    return torch.cat((rotation_6d, translation, scale.log().clamp(-3.0, 3.0)[..., None]), dim=-1)


def _robust_standardize(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    valid = valid & torch.isfinite(x)
    masked = x.masked_fill(~valid, float("nan"))
    median = torch.nanmedian(masked, dim=-1, keepdim=True).values
    median = torch.nan_to_num(median, nan=0.0, posinf=0.0, neginf=0.0)
    absolute = (masked - median).abs()
    mad = torch.nanmedian(absolute, dim=-1, keepdim=True).values
    mad = torch.nan_to_num(mad, nan=1.0, posinf=1.0, neginf=1.0).clamp_min(1.0e-4)
    standardized = (torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0) - median) / (1.4826 * mad)
    return standardized.clamp(-8.0, 8.0).masked_fill(~valid, 0.0)


@dataclass
class SolverCoupledCorrespondenceOutput:
    emission: torch.Tensor
    bounded_delta: torch.Tensor
    solver_energy: torch.Tensor
    solver: SimilaritySolveResult
    match_mass: torch.Tensor
    match_entropy: torch.Tensor
    solver_observability: torch.Tensor
    correspondence: torch.Tensor
    candidate_valid: torch.Tensor
    solver_initial_residual: torch.Tensor
    solver_residual_improvement: torch.Tensor
    solver_heldout_improvement: torch.Tensor
    soft_correspondence_residual: torch.Tensor
    pose_chart: torch.Tensor
    pose_chart_code: torch.Tensor
    candidate_code: torch.Tensor
    pooled_code: torch.Tensor


class SolverCoupledCorrespondenceMoT(nn.Module):
    """Pose-conditioned token exchange followed by a constrained solver.

    Inputs are a frame-local hypothesis set. Each hypothesis chooses a rendered
    object token view, while all hypotheses share the same observed scene
    tokens. Geometry enters attention as a relative 2D/3D bias. A hypothesis
    transformer then compares solver evidence across the pose chart.
    """

    def __init__(
        self,
        descriptor_dim: int,
        candidate_feature_dim: int,
        d_model: int = 128,
        heads: int = 4,
        hypothesis_layers: int = 2,
        dropout: float = 0.05,
        correction_amplitude: float = 0.10,
        solve_scale: bool = False,
        scale_min: float = 0.75,
        scale_max: float = 1.25,
        solver_iterations: int = 4,
        descriptor_logit_scale: float = 1.0,
        correspondence_topk: int = 0,
        solver_match_mode: str = "soft",
        solver_robust_sigma_d: float = 0.0,
        solver_trim_fraction: float = 1.0,
        solver_max_rotation_step_deg: float = 4.0,
        solver_max_translation_step_m: float = 0.01,
        local_scene_topk: int = 0,
        geometry_uv_sigma: float = 0.0,
        geometry_xyz_sigma: float = 0.0,
        solver_observability_threshold: float = 0.0,
        solver_observability_log_scale: float = 0.75,
        solver_strength_floor: float = 0.0,
        use_pose_chart: bool = True,
        use_pose_chart_tokens: bool | None = None,
        use_appearance: bool = True,
        use_geometry: bool = True,
        use_dual_softmax: bool = True,
        use_matchability: bool = True,
        use_assignment_mass: bool = True,
        use_uncertainty_weighting: bool = True,
        use_solver_feedback: bool = True,
        pose_query_max_norm: float = 0.0,
        normalize_descriptor_projection: bool = False,
        position_embedding_max_norm: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % heads:
            raise ValueError("d_model must be divisible by heads")
        self.d_model = int(d_model)
        self.correction_amplitude = float(correction_amplitude)
        self.solve_scale = bool(solve_scale)
        self.scale_min = float(scale_min)
        self.scale_max = float(scale_max)
        self.solver_iterations = int(solver_iterations)
        # The legacy v2 path keeps scale=1 and dense matching.  v2.1 uses a
        # calibrated descriptor temperature and a pose-induced local support;
        # both are part of the measurement model, not post-hoc ranking.
        self.descriptor_logit_scale = float(descriptor_logit_scale)
        self.correspondence_topk = int(correspondence_topk)
        if solver_match_mode not in {"soft", "hard"}:
            raise ValueError(f"unsupported solver_match_mode={solver_match_mode}")
        self.solver_match_mode = str(solver_match_mode)
        self.solver_robust_sigma_d = float(solver_robust_sigma_d)
        self.solver_trim_fraction = float(solver_trim_fraction)
        self.solver_max_rotation_step_deg = float(solver_max_rotation_step_deg)
        self.solver_max_translation_step_m = float(solver_max_translation_step_m)
        self.local_scene_topk = int(local_scene_topk)
        self.geometry_uv_sigma = float(geometry_uv_sigma)
        self.geometry_xyz_sigma = float(geometry_xyz_sigma)
        self.solver_observability_threshold = float(solver_observability_threshold)
        self.solver_observability_log_scale = float(solver_observability_log_scale)
        self.solver_strength_floor = float(solver_strength_floor)
        # Keep pose-induced correspondence geometry separate from the explicit
        # pose-chart token.  This makes the chart ablation remove only its
        # learned token pathway, rather than silently changing the local
        # geometric support used by the solver.
        self.use_pose_chart = bool(use_pose_chart)
        self.use_pose_chart_tokens = (
            bool(use_pose_chart) if use_pose_chart_tokens is None else bool(use_pose_chart_tokens)
        )
        self.use_appearance = bool(use_appearance)
        self.use_geometry = bool(use_geometry)
        self.use_dual_softmax = bool(use_dual_softmax)
        self.use_matchability = bool(use_matchability)
        self.use_assignment_mass = bool(use_assignment_mass)
        self.use_uncertainty_weighting = bool(use_uncertainty_weighting)
        self.use_solver_feedback = bool(use_solver_feedback)
        self.pose_query_max_norm = float(pose_query_max_norm)
        self.normalize_descriptor_projection = bool(normalize_descriptor_projection)
        self.position_embedding_max_norm = float(position_embedding_max_norm)

        self.descriptor_projection = nn.Linear(descriptor_dim, d_model, bias=False)
        nn.init.orthogonal_(self.descriptor_projection.weight)
        self.descriptor_projection.weight.requires_grad_(False)
        self.object_position = nn.Sequential(
            nn.Linear(3 * 9, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.scene_position = nn.Sequential(
            nn.Linear(5 * 9, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.geometry_bias = nn.Sequential(
            nn.Linear(7, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 1)
        )
        nn.init.zeros_(self.geometry_bias[-1].weight)
        nn.init.zeros_(self.geometry_bias[-1].bias)
        self.object_matchability = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.candidate_feature = nn.Sequential(
            nn.LayerNorm(candidate_feature_dim),
            nn.Linear(candidate_feature_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.pose_projection = nn.Sequential(nn.Linear(10, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # Candidate charts must shape correspondence formation, not merely an
        # after-the-fact rank residual.  This projection conditions the object
        # query before it is compared with scene keys.  A small nonzero final
        # layer breaks the matched-versus-permuted-chart symmetry at step zero;
        # exact zero initialization would make the self-supervised assignment
        # loss have identically zero gradient through this branch.
        self.pose_query_projection = nn.Sequential(
            nn.Linear(10, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        nn.init.normal_(self.pose_query_projection[-1].weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.pose_query_projection[-1].bias)
        hypothesis_block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.hypothesis_encoder = nn.TransformerEncoder(hypothesis_block, num_layers=hypothesis_layers)
        self.correction_head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1)
        )
        nn.init.zeros_(self.correction_head[-1].weight)
        nn.init.zeros_(self.correction_head[-1].bias)
        self.solver_strength_raw = nn.Parameter(torch.tensor(-4.0))

    def _pose_query_code(self, pose_chart: torch.Tensor) -> torch.Tensor:
        query = self.pose_query_projection(pose_chart)
        if self.pose_query_max_norm > 0.0:
            # Preserve the unit appearance/geometry query under pose modulation.
            query = query * torch.rsqrt(
                1.0 + query.square().sum(-1, keepdim=True) / self.pose_query_max_norm**2
            )
        return query

    def _position_code(self, code: torch.Tensor) -> torch.Tensor:
        if self.position_embedding_max_norm > 0.0:
            code = code * torch.rsqrt(
                1.0 + code.square().sum(-1, keepdim=True) / self.position_embedding_max_norm**2
            )
        return code

    def forward(
        self,
        *,
        object_descriptor: torch.Tensor,
        object_xyz: torch.Tensor,
        object_valid: torch.Tensor,
        scene_descriptor: torch.Tensor,
        scene_xyz: torch.Tensor,
        scene_uv: torch.Tensor,
        scene_valid: torch.Tensor,
        camera_matrix: torch.Tensor,
        candidate_pose: torch.Tensor,
        candidate_feature: torch.Tensor,
        base_score: torch.Tensor,
        diameter: torch.Tensor,
        candidate_valid: torch.Tensor | None = None,
        pose_chart_override: torch.Tensor | None = None,
    ) -> SolverCoupledCorrespondenceOutput:
        batch, hypotheses, object_tokens = object_xyz.shape[:3]
        scene_tokens = scene_xyz.shape[1]
        if candidate_valid is None:
            candidate_valid = torch.ones(batch, hypotheses, device=object_xyz.device, dtype=torch.bool)

        object_descriptor = torch.nan_to_num(object_descriptor.float())
        object_xyz = torch.where(
            object_valid[..., None],
            torch.nan_to_num(object_xyz.float()),
            torch.zeros_like(object_xyz.float()),
        )
        scene_descriptor = torch.nan_to_num(scene_descriptor.float())
        scene_xyz = torch.where(
            scene_valid[..., None], torch.nan_to_num(scene_xyz.float()), torch.zeros_like(scene_xyz.float())
        )
        scene_uv = torch.where(
            scene_valid[..., None], torch.nan_to_num(scene_uv.float()), torch.zeros_like(scene_uv.float())
        )
        diameter_b = diameter.reshape(batch, 1, 1).clamp_min(1.0e-6)
        object_descriptor_code = self.descriptor_projection(object_descriptor)
        scene_descriptor_code = self.descriptor_projection(scene_descriptor)
        if self.normalize_descriptor_projection:
            # Match descriptor units before adding learned position features.
            object_descriptor_code = _normalize(object_descriptor_code)
            scene_descriptor_code = _normalize(scene_descriptor_code)
        object_code = (
            object_descriptor_code if self.use_appearance else torch.zeros_like(object_descriptor_code)
        )
        scene_code = (
            scene_descriptor_code if self.use_appearance else torch.zeros_like(scene_descriptor_code)
        )
        scene_uv_normalized = scene_uv / scene_uv.new_tensor([640.0, 480.0])
        scene_position = torch.cat(
            (scene_xyz / diameter[:, None, None].clamp_min(1.0e-6), scene_uv_normalized), dim=-1
        )
        if self.use_geometry:
            object_code = object_code + self._position_code(
                self.object_position(_fourier(object_xyz / diameter_b, 4))
            )
            scene_code = scene_code + self._position_code(self.scene_position(_fourier(scene_position, 4)))
        object_code = _normalize(object_code)
        scene_code = _normalize(scene_code)

        block = candidate_pose[..., :3, :3]
        scale = torch.det(block).abs().clamp_min(1.0e-10).pow(1.0 / 3.0)
        rotation = block / scale[..., None, None]
        transformed = scale[..., None, None] * torch.einsum("bkij,bknj->bkni", rotation, object_xyz)
        transformed = transformed + candidate_pose[..., :3, 3][..., None, :]
        projected_h = torch.einsum("bij,bknj->bkni", camera_matrix, transformed)
        projected_uv = projected_h[..., :2] / projected_h[..., 2:].clamp_min(1.0e-5)

        pose_chart = _pose_chart(candidate_pose, diameter[:, None])
        if pose_chart_override is not None:
            pose_chart = pose_chart_override.to(device=candidate_pose.device, dtype=candidate_pose.dtype)
        if self.use_pose_chart_tokens:
            # This is the learned, chart-conditioned query.  The separate
            # projection-derived geometric support below remains a common
            # measurement constraint in both branches of the clean ablation.
            object_query = _normalize(object_code + self._pose_query_code(pose_chart)[:, :, None, :])
        else:
            object_query = object_code
        descriptor_logits = torch.einsum("bknd,bmd->bknm", object_query, scene_code)
        uv_delta = (scene_uv[:, None, None] - projected_uv[..., None, :]) / scene_uv.new_tensor(
            [64.0, 64.0]
        )
        xyz_delta = (scene_xyz[:, None, None] - transformed[..., None, :]) / diameter[
            :, None, None, None, None
        ].clamp_min(1.0e-6)
        geometry = torch.cat(
            (
                uv_delta,
                xyz_delta,
                uv_delta.square().sum(-1, keepdim=True),
                xyz_delta.square().sum(-1, keepdim=True),
            ),
            dim=-1,
        )
        logits = (
            float(self.descriptor_logit_scale) * descriptor_logits
            if self.use_appearance
            else torch.zeros_like(descriptor_logits)
        )
        geometry_enabled = self.use_geometry
        if geometry_enabled and self.geometry_uv_sigma > 0.0:
            logits = logits - 0.5 * uv_delta.square().sum(-1) / (self.geometry_uv_sigma**2)
        if geometry_enabled and self.geometry_xyz_sigma > 0.0:
            logits = logits - 0.5 * xyz_delta.square().sum(-1) / (self.geometry_xyz_sigma**2)
        if geometry_enabled:
            logits = logits + self.geometry_bias(geometry).squeeze(-1)
        pair_valid = object_valid[..., None] & scene_valid[:, None, None]
        pair_valid = pair_valid & candidate_valid[:, :, None, None]
        pair_valid = pair_valid & transformed[..., 2, None].gt(1.0e-5)

        # Keep only scene points in the candidate's projected image support.
        # This is the geometric analogue of a local correspondence window: a
        # generic descriptor must agree with the pose-induced neighborhood
        # before it can influence the 3D solver.
        if geometry_enabled and 0 < self.local_scene_topk < scene_tokens:
            local_k = int(self.local_scene_topk)
            uv_distance = uv_delta.square().sum(-1)
            uv_distance = uv_distance.masked_fill(~scene_valid[:, None, None], float("inf"))
            local_index = torch.topk(uv_distance, k=local_k, dim=-1, largest=False).indices
            local_mask = torch.zeros_like(uv_distance, dtype=torch.bool)
            local_mask.scatter_(-1, local_index, True)
            pair_valid = pair_valid & local_mask
        logits = logits.masked_fill(~pair_valid, -1.0e4)

        forward_probability = torch.softmax(logits, dim=-1)
        if self.use_dual_softmax:
            backward_probability = torch.softmax(logits, dim=-2)
            correspondence = forward_probability * backward_probability
        else:
            correspondence = forward_probability
        if 0 < self.correspondence_topk < scene_tokens:
            sparse_index = torch.topk(
                correspondence, k=int(self.correspondence_topk), dim=-1, largest=True
            ).indices
            sparse_mask = torch.zeros_like(correspondence, dtype=torch.bool)
            sparse_mask.scatter_(-1, sparse_index, True)
            correspondence = correspondence * sparse_mask.to(correspondence.dtype)
        assignment_mass = correspondence.sum(-1)
        if self.use_matchability:
            matchability = torch.sigmoid(self.object_matchability(object_code)).squeeze(-1)
        else:
            matchability = torch.ones_like(object_valid, dtype=object_code.dtype)
        correspondence = correspondence * matchability[..., None] * pair_valid.to(correspondence.dtype)
        mass = correspondence.sum(-1)
        normalized = correspondence / mass[..., None].clamp_min(1.0e-8)
        matched_scene_soft = torch.einsum("bknm,bmd->bknd", normalized, scene_xyz)
        if self.solver_match_mode == "hard":
            hard_index = correspondence.argmax(-1)
            matched_scene = torch.gather(
                scene_xyz[:, None].expand(-1, hypotheses, -1, -1),
                2,
                hard_index[..., None].expand(-1, -1, -1, 3),
            )
        else:
            matched_scene = matched_scene_soft
        entropy = -(normalized.clamp_min(1.0e-8) * normalized.clamp_min(1.0e-8).log()).sum(-1)
        entropy = entropy / math.log(max(scene_tokens, 2))
        precision = object_valid.to(mass.dtype) * candidate_valid[..., None].to(mass.dtype)
        if self.use_matchability:
            precision = precision * matchability
        if self.use_assignment_mass:
            precision = precision * assignment_mass
        if self.use_uncertainty_weighting:
            precision = precision * (1.0 - entropy).clamp_min(0.0)

        initial_error = torch.linalg.norm(matched_scene - transformed, dim=-1)
        soft_error = torch.linalg.norm(matched_scene_soft - transformed, dim=-1)
        if self.solver_robust_sigma_d > 0.0:
            robust_scale = diameter[:, None, None] * float(self.solver_robust_sigma_d)
            precision = precision / (1.0 + (initial_error / robust_scale.clamp_min(1.0e-6)).square())
        else:
            robust_scale = None
        if 0.0 < self.solver_trim_fraction < 1.0:
            trim_count = max(6, int(math.ceil(object_tokens * self.solver_trim_fraction)))
            trim_count = min(trim_count, object_tokens)
            trim_score = initial_error.masked_fill(~object_valid, float("inf"))
            trim_index = torch.topk(trim_score, k=trim_count, dim=-1, largest=False).indices
            trim_mask = torch.zeros_like(object_valid)
            trim_mask.scatter_(-1, trim_index, True)
            precision = precision * trim_mask.to(precision.dtype)

        initial_weight = precision / precision.sum(-1, keepdim=True).clamp_min(1.0e-8)
        initial_residual = torch.sqrt((initial_weight * initial_error.square()).sum(-1).clamp_min(1.0e-10))
        # Unlike the robust hard solver, this residual remains differentiable
        # through the soft dual-normalized correspondence field.
        soft_correspondence_residual = torch.sqrt(
            (initial_weight * soft_error.square()).sum(-1).clamp_min(1.0e-10)
        ) / diameter[:, None].clamp_min(1.0e-6)

        # At export, fit on even anchors and evaluate the update on odd ones.
        # This measurement never replaces the all-anchor solve below.
        heldout_improvement = torch.zeros_like(initial_residual)
        if not self.training and not torch.is_grad_enabled():
            x = object_xyz.flatten(0, 1)
            y = matched_scene.flatten(0, 1)
            valid = object_valid.flatten(0, 1)
            weight = precision.flatten(0, 1)
            split = torch.arange(object_tokens, device=x.device) % 2 == 0
            proposal = weighted_match_gauss_newton_solve(
                x,
                y,
                weight,
                valid & split,
                candidate_pose.flatten(0, 1),
                self.solve_scale,
                self.scale_min,
                self.scale_max,
                iterations=self.solver_iterations,
                damping=3.0e-4,
                max_rotation_step_deg=self.solver_max_rotation_step_deg,
                max_translation_step_m=self.solver_max_translation_step_m,
                max_log_scale_step=0.03,
            )
            test_weight = weight * (valid & ~split)
            test_weight = test_weight / test_weight.sum(-1, keepdim=True).clamp_min(1e-8)
            before = (test_weight * initial_error.flatten(0, 1).square()).sum(-1).sqrt()
            predicted = proposal.scale[:, None, None] * (x @ proposal.rotation.transpose(-1, -2))
            error = predicted + proposal.translation[:, None] - y
            after = (test_weight * error.square().sum(-1)).sum(-1).sqrt()
            improvement = torch.where(proposal.valid, before - after, 0.0)
            heldout_improvement = improvement.reshape(batch, hypotheses) / diameter[:, None].clamp_min(1e-6)

        solve = weighted_match_gauss_newton_solve(
            object_xyz.reshape(batch * hypotheses, object_tokens, 3),
            matched_scene.reshape(batch * hypotheses, object_tokens, 3),
            precision.reshape(batch * hypotheses, object_tokens),
            object_valid.reshape(batch * hypotheses, object_tokens),
            candidate_pose.reshape(batch * hypotheses, 4, 4),
            self.solve_scale,
            self.scale_min,
            self.scale_max,
            iterations=self.solver_iterations,
            damping=3.0e-4,
            max_rotation_step_deg=self.solver_max_rotation_step_deg,
            max_translation_step_m=self.solver_max_translation_step_m,
            max_log_scale_step=0.03,
            robust_scale=(
                None
                if robust_scale is None
                else robust_scale.expand(-1, hypotheses, -1).reshape(batch * hypotheses)
            ),
        )
        residual = solve.residual.reshape(batch, hypotheses) / diameter[:, None].clamp_min(1.0e-6)
        initial_residual = initial_residual / diameter[:, None].clamp_min(1.0e-6)
        residual_improvement = initial_residual - residual
        residual = torch.nan_to_num(residual, nan=4.0, posinf=4.0, neginf=4.0).clamp(0.0, 4.0)
        match_mass = precision.sum(-1) / object_valid.sum(-1).clamp_min(1)
        match_mass = torch.nan_to_num(match_mass, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
        match_entropy = (entropy * object_valid.to(entropy.dtype)).sum(-1) / object_valid.sum(-1).clamp_min(
            1
        )
        match_entropy = torch.nan_to_num(match_entropy, nan=1.0, posinf=1.0, neginf=1.0).clamp(0.0, 1.0)
        solver_energy = residual + 0.20 * (1.0 - match_mass).clamp_min(0.0) + 0.10 * match_entropy
        solver_valid = solve.valid.reshape(batch, hypotheses) & candidate_valid
        # The iterative GN solve may contain singular SVD/linear-system paths
        # for hypotheses that are later marked invalid. Those branches are
        # finite in forward after sanitization but can still emit NaN gradients.
        # V2 therefore treats the solver as a stop-gradient measurement and
        # learns correspondence/posterior parameters against that measurement.
        solver_energy_z = _robust_standardize(solver_energy.detach(), solver_valid)

        correspondence_information = match_mass * (1.0 - match_entropy).clamp_min(0.0)
        if self.solver_observability_threshold > 0.0:
            log_information = correspondence_information.clamp_min(1.0e-12).log()
            log_threshold = math.log(self.solver_observability_threshold)
            solver_observability = torch.sigmoid(
                (log_information - log_threshold) / max(self.solver_observability_log_scale, 1.0e-4)
            )
        else:
            solver_observability = torch.ones_like(correspondence_information)
        solver_observability = solver_observability * solver_valid.to(solver_observability.dtype)

        observed = torch.einsum("bknm,bmd->bknd", normalized, scene_code)
        token_weight = precision / precision.sum(-1, keepdim=True).clamp_min(1.0e-6)
        pooled = torch.einsum("bkn,bknd->bkd", token_weight, object_code + observed)
        candidate_code = self.candidate_feature(candidate_feature)
        pose_chart_code = self.pose_projection(pose_chart)
        hypothesis = pooled + candidate_code
        if self.use_pose_chart_tokens:
            hypothesis = hypothesis + pose_chart_code
        hypothesis = self.hypothesis_encoder(hypothesis, src_key_padding_mask=~candidate_valid)
        bounded_delta = self.correction_amplitude * torch.tanh(self.correction_head(hypothesis).squeeze(-1))
        solver_strength = self.solver_strength_floor + (0.05 - self.solver_strength_floor) * torch.sigmoid(
            self.solver_strength_raw
        )
        emission = base_score + solver_observability * bounded_delta
        if self.use_solver_feedback:
            emission = emission - solver_strength * solver_observability * solver_energy_z
        emission = emission.masked_fill(~candidate_valid, -1.0e4)
        return SolverCoupledCorrespondenceOutput(
            emission=emission,
            bounded_delta=bounded_delta,
            solver_energy=solver_energy,
            solver=solve,
            match_mass=match_mass,
            match_entropy=match_entropy,
            solver_observability=solver_observability,
            correspondence=correspondence,
            candidate_valid=solver_valid,
            solver_initial_residual=initial_residual,
            solver_residual_improvement=residual_improvement,
            solver_heldout_improvement=heldout_improvement,
            soft_correspondence_residual=soft_correspondence_residual,
            pose_chart=pose_chart,
            pose_chart_code=pose_chart_code,
            candidate_code=candidate_code,
            pooled_code=pooled,
        )
