"""Tests for cost-guided diffusion steering.

Covers the sampler-agnostic pieces: the particle resampler and its diagnostics
(``steering.py``), the torch mirror of the hidden-bound math that produces the
steering cost (``mdm/torch_features.py``), the YAML plumbing that turns a
``feedback.uq.steering`` block into a :class:`SteeringConfig`, and the
forwarding of a :class:`SteeringSpec` through the planner's UQ query path.
"""

# pylint: disable=missing-function-docstring

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from uncertain_feedback.motion_generators.steering import (
    SteeringConfig,
    SteeringEvent,
    SteeringSpec,
    build_steering_spec,
    conflict_warning,
    prune_violating,
    resample_indices,
    sample_peaks,
)
from uncertain_feedback.planners.mpc import ArmMPC, FeedbackConfig
from uncertain_feedback.planners.mpc.config import load_mpc_config
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.planners.mpc.kinematics import LEFT_ARM_CHAIN_INDICES
from uncertain_feedback.simulated_users.base import (
    CoupledBound,
    FeatureCondition,
    HiddenBound,
    JointBoxLimit,
    SimulatedUser,
    feature_series,
)
from uncertain_feedback.simulated_users.personas import get_persona
from uncertain_feedback.uncertainty import UqConfig
from uncertain_feedback.uncertainty.clustering.base import TrajectoryClusterer


def _features(seed: int = 0, n: int = 4, t: int = 7) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "elbow_flexion": rng.uniform(0.0, 2.8, size=(n, t)),
        "shoulder_elevation": rng.uniform(0.0, 3.0, size=(n, t)),
        "shoulder_abduction_adduction": rng.uniform(-1.2, 1.2, size=(n, t)),
    }


def _write_uq_config(tmp_path, steering_block: str):
    path = tmp_path / "mpc.yaml"
    path.write_text(
        f"""
steps: 2
horizon: 3
n_mpc_samples: 4
max_angle_delta: 0.0025
feedback:
  uq:
    diffusion_samples: 8
{steering_block}
""",
        encoding="utf-8",
    )
    return path


# --- resampler --------------------------------------------------------------


def test_resample_indices_is_deterministic_for_a_fixed_rng() -> None:
    costs = np.linspace(0.0, 1.0, 32)

    first, first_ess = resample_indices(costs, 0.5, np.random.default_rng(3))
    second, second_ess = resample_indices(costs, 0.5, np.random.default_rng(3))

    np.testing.assert_array_equal(first, second)
    assert first_ess == second_ess


def test_resample_indices_is_the_identity_for_a_degenerate_population() -> None:
    costs = np.full(16, 0.25)

    indices, ess = resample_indices(costs, 0.5, np.random.default_rng(0))

    np.testing.assert_array_equal(indices, np.arange(16))
    assert ess == 16.0


def test_resample_indices_over_represents_low_cost_chains() -> None:
    costs = np.concatenate([np.zeros(50), np.ones(50)])

    indices, ess = resample_indices(costs, 0.5, np.random.default_rng(1))

    assert indices.shape == (100,)
    assert (indices < 50).mean() > 0.9
    assert ess < 100.0


def test_resample_indices_ess_matches_the_softmax_weights() -> None:
    costs = np.random.default_rng(4).normal(size=64)
    temperature = 0.7

    _, ess = resample_indices(costs, temperature, np.random.default_rng(0))

    logits = -(costs - costs.mean()) / (costs.std() * temperature)
    weights = np.exp(logits - logits.max())
    weights /= weights.sum()
    assert ess == pytest.approx(1.0 / (weights**2).sum())


# --- bound math parity ------------------------------------------------------


@pytest.mark.parametrize(
    "bound",
    [
        HiddenBound(feature="elbow_flexion", bound_type="upper_bound", high=1.4),
        HiddenBound(feature="elbow_flexion", bound_type="lower_bound", low=0.9),
        HiddenBound(
            feature="shoulder_elevation",
            bound_type="avoid_band",
            low=0.8,
            high=1.9,
        ),
        HiddenBound(
            feature="elbow_flexion",
            bound_type="upper_bound",
            high=1.2,
            condition=FeatureCondition(feature="shoulder_elevation", low=1.0, high=2.2),
        ),
        CoupledBound(
            feature="elbow_flexion",
            bound_type="upper_bound",
            cond_feature="shoulder_elevation",
            intercept=2.6,
            slope=-0.65,
        ),
        CoupledBound(
            feature="elbow_flexion",
            bound_type="lower_bound",
            cond_feature="shoulder_elevation",
            intercept=0.4,
            slope=0.3,
        ),
        CoupledBound(
            feature="shoulder_elevation",
            bound_type="upper_bound",
            cond_feature="shoulder_abduction_adduction",
            intercept=2.2,
            slope=-4.4,
        ),
    ],
)
def test_torch_bound_violation_matches_numpy(bound) -> None:
    import torch

    from uncertain_feedback.motion_generators.mdm.torch_features import (
        bound_violation,
    )

    features = _features(seed=11)
    torch_features = {
        name: torch.tensor(value, dtype=torch.float64)
        for name, value in features.items()
    }

    violation = bound_violation(bound, torch_features).numpy()

    np.testing.assert_allclose(violation, bound.violation(features), atol=1e-12)


# --- cost construction ------------------------------------------------------


def test_rotation_bounds_are_inactive_while_the_elbow_is_straight() -> None:
    import torch

    from uncertain_feedback.motion_generators.mdm.torch_features import (
        ROTATION_DEAD_ZONE,
        bound_violation,
    )

    features = _features(seed=5)
    features["shoulder_internal_external_rotation"] = np.random.default_rng(6).uniform(
        -1.5, 1.5, size=features["elbow_flexion"].shape
    )
    torch_features = {
        name: torch.tensor(value, dtype=torch.float64)
        for name, value in features.items()
    }
    bounds = (
        HiddenBound(
            feature="shoulder_internal_external_rotation",
            bound_type="upper_bound",
            high=0.4,
        ),
        HiddenBound(
            feature="elbow_flexion",
            bound_type="upper_bound",
            high=1.0,
            condition=FeatureCondition(
                feature="shoulder_internal_external_rotation", low=-0.5, high=0.5
            ),
        ),
        CoupledBound(
            feature="shoulder_elevation",
            bound_type="upper_bound",
            cond_feature="shoulder_internal_external_rotation",
            intercept=1.5,
            slope=0.5,
        ),
    )
    bent = features["elbow_flexion"] >= ROTATION_DEAD_ZONE
    assert bent.any() and not bent.all()
    for bound in bounds:
        violation = bound_violation(bound, torch_features).numpy()
        np.testing.assert_allclose(
            violation, np.where(bent, bound.violation(features), 0.0), atol=1e-12
        )
        assert violation.any()


def test_build_user_bound_cost_returns_none_with_only_joint_boxes() -> None:
    import torch

    from uncertain_feedback.motion_generators.mdm.torch_features import (
        build_user_bound_cost,
    )

    user = SimulatedUser(
        name="joint_box_only",
        description="",
        feedback_text="",
        bounds=(),
        joint_limits=(
            JointBoxLimit(
                joint="left_elbow", low=(-1.0, -1.0, -1.0), high=(1.0, 1.0, 1.0)
            ),
        ),
    )
    zeros = torch.zeros(263, dtype=torch.float32)

    assert build_user_bound_cost(user, zeros, torch.ones_like(zeros)) is None


def test_build_user_bound_cost_scores_the_persona_bound_over_x0() -> None:
    import torch

    from uncertain_feedback.motion_generators.mdm.torch_features import (
        bound_violation,
        build_user_bound_cost,
        features_from_hml,
    )

    user = get_persona("triceps_long_head_contracture")
    mean = torch.zeros(263, dtype=torch.float32)
    std = torch.ones(263, dtype=torch.float32)
    x0 = torch.tensor(
        np.random.default_rng(7).normal(size=(5, 263, 1, 12)), dtype=torch.float32
    )

    cost = build_user_bound_cost(user, mean, std)
    assert cost is not None
    values = cost(x0)

    expected = (
        bound_violation(user.bounds[0], features_from_hml(x0, mean, std)) ** 2
    ).mean(dim=1)
    assert values.shape == (5,)
    assert (values >= 0.0).all()
    torch.testing.assert_close(values, expected)


def test_build_user_bound_cost_is_differentiable_wrt_x0() -> None:
    import torch

    from uncertain_feedback.motion_generators.mdm.torch_features import (
        build_user_bound_cost,
    )

    user = get_persona("triceps_long_head_contracture")
    mean = torch.zeros(263, dtype=torch.float32)
    std = torch.ones(263, dtype=torch.float32)
    x0 = torch.tensor(
        np.random.default_rng(8).normal(size=(3, 263, 1, 12)), dtype=torch.float32
    ).requires_grad_()

    cost = build_user_bound_cost(user, mean, std)
    assert cost is not None
    (grad,) = torch.autograd.grad(cost(x0).sum(), x0)

    assert torch.isfinite(grad).all()
    assert grad.abs().sum() > 0.0


# --- diagnostics and config -------------------------------------------------


def test_conflict_warning_fires_when_every_sample_violates_and_ess_collapses() -> None:
    event = SteeringEvent(
        step=15, cost_mean=0.4, frac_violating=1.0, ess=2.0, unique_ancestors=7
    )

    message = conflict_warning(event, 500)

    assert message is not None
    assert "cg" in message


def test_conflict_warning_is_silent_for_a_healthy_event() -> None:
    event = SteeringEvent(
        step=15, cost_mean=0.02, frac_violating=0.2, ess=310.0, unique_ancestors=180
    )

    assert conflict_warning(event, 500) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "guided"},
        {"temperature": 0.0},
        {"temperature": -0.5},
        {"resample_steps": (25, 15)},
        {"resample_steps": (15, 15)},
        {"resample_steps": (-1, 15)},
    ],
)
def test_steering_config_rejects_invalid_settings(kwargs) -> None:
    with pytest.raises(ValueError):
        SteeringConfig(**kwargs)


def test_uq_config_steering_defaults_to_cg(tmp_path) -> None:
    cfg = load_mpc_config(_write_uq_config(tmp_path, ""))

    assert cfg.feedback is not None and cfg.feedback.uq is not None
    assert cfg.feedback.uq.steering == SteeringConfig()
    assert cfg.feedback.uq.steering.mode == "cg"


def test_uq_config_parses_an_explicit_steering_block(tmp_path) -> None:
    path = _write_uq_config(
        tmp_path,
        """    steering:
      mode: resample
      resample_steps: [10, 20]
      temperature: 0.25
      guide_from: 5
      guidance_weight: 1.0e4
""",
    )

    cfg = load_mpc_config(path)

    assert cfg.feedback is not None and cfg.feedback.uq is not None
    assert cfg.feedback.uq.steering == SteeringConfig(
        mode="resample",
        resample_steps=(10, 20),
        temperature=0.25,
        guide_from=5,
        guidance_weight=1e4,
    )


class _SteeringCaptureGenerator:
    """Minimal position-path fake that records the ``steering`` kwarg."""

    def __init__(self) -> None:
        self.received_steering: SteeringSpec | None = None

    def generate_positions(
        self,
        text: str,
        human: Human,
        *,
        prefix: bool,
        num_samples: int = 1,
        num_frames: int | None = None,
        frozen_body: bool = False,
        steering: SteeringSpec | None = None,
    ) -> np.ndarray:
        _ = text, prefix, num_frames, frozen_body
        self.received_steering = steering
        return np.broadcast_to(human.posture, (num_samples, 3, 22, 3)).copy()


class _OneClusterer(TrajectoryClusterer):
    def _to_features(self, trajectories: np.ndarray) -> np.ndarray:
        raise AssertionError("position path should cluster positions")

    def _positions_to_features(self, positions: np.ndarray) -> np.ndarray:
        return positions.reshape(positions.shape[0], -1)

    def _fit_predict(self, features: np.ndarray) -> np.ndarray:
        return np.zeros(features.shape[0], dtype=np.intp)


def test_prune_violating_keeps_satisfying_samples_or_the_least_violating() -> None:
    samples = np.arange(5)
    peaks = np.array([0.3, 0.0, 0.1, 0.0, 0.2])
    np.testing.assert_array_equal(prune_violating(samples, peaks, n_min=2), [1, 3])
    # Too few satisfy: top up with the least violating, in sample order.
    np.testing.assert_array_equal(prune_violating(samples, peaks, n_min=3), [1, 2, 3])
    np.testing.assert_array_equal(
        prune_violating(samples, peaks + 1.0, n_min=2), [1, 3]
    )


def test_sample_peaks_judges_config_bounds_on_exact_features() -> None:
    human = Human()
    q_trajs = np.repeat(human.q[None, None], 4, axis=1).repeat(2, axis=0)
    q_trajs[0, :, 6] = np.linspace(0.0, 1.5, 4)  # bends past the cap
    q_trajs[1, :, 6] = 0.5  # holds inside it
    positions = np.zeros((*q_trajs.shape[:2], 22, 3))
    positions[:, :, LEFT_ARM_CHAIN_INDICES] = human.fk_positions_from_q(q_trajs)
    cap = HiddenBound("elbow_flexion", "upper_bound", high=1.0)
    spec = SteeringSpec(cost=lambda x0: x0, config=SteeringConfig(bounds=(cap,)))

    peaks = sample_peaks(human, positions, spec, anchor=False)
    flexion = feature_series(human, q_trajs[:, 1:])["elbow_flexion"]
    np.testing.assert_allclose(peaks, [flexion[0].max() - 1.0, 0.0], atol=1e-9)


def test_build_steering_spec_without_bounds_samples_unsteered() -> None:
    # No persona argument and no hidden-bound fallback: nothing to compile.
    assert build_steering_spec(cast(Any, object()), SteeringConfig(), seed=0) is None


def test_query_mdm_with_uncertainty_forwards_the_steering_spec() -> None:
    gen = _SteeringCaptureGenerator()
    mpc = ArmMPC(
        Human(),
        feedback=FeedbackConfig(uq=UqConfig(diffusion_samples=2)),
        clusterer=_OneClusterer(n_clusters=1),
    )
    spec = SteeringSpec(
        cost=lambda x0: x0,
        config=SteeringConfig(
            mode="resample",
            bounds=(HiddenBound("elbow_flexion", "upper_bound", high=3.0),),
        ),
    )

    mpc.query_mdm_with_uncertainty(
        cast(Any, gen), "raise my left arm", prefix=False, auto_cluster=0
    )
    assert gen.received_steering is None

    mpc.query_mdm_with_uncertainty(
        cast(Any, gen),
        "raise my left arm",
        prefix=False,
        auto_cluster=0,
        steering=spec,
    )
    assert gen.received_steering is spec


class _NonFiniteSampleGenerator(_SteeringCaptureGenerator):
    """Returns its first sample non-finite, as a diffusion draw rarely does."""

    def generate_positions(self, *args: Any, **kwargs: Any) -> np.ndarray:
        positions = super().generate_positions(*args, **kwargs)
        positions[0] = np.nan
        return positions


def test_a_non_finite_sample_is_dropped_before_the_steering_prune() -> None:
    """The prune solves every sample's arm by IK, which a non-finite one crashes."""
    mpc = ArmMPC(
        Human(),
        feedback=FeedbackConfig(uq=UqConfig(diffusion_samples=3)),
        clusterer=_OneClusterer(n_clusters=1),
    )
    spec = SteeringSpec(
        cost=lambda x0: x0,
        config=SteeringConfig(
            bounds=(HiddenBound("elbow_flexion", "upper_bound", high=3.0),),
        ),
    )

    mpc.query_mdm_with_uncertainty(
        cast(Any, _NonFiniteSampleGenerator()),
        "raise my left arm",
        prefix=False,
        auto_cluster=0,
        steering=spec,
    )

    result = mpc.last_uq_result
    assert result is not None and len(result.labels) == 2
