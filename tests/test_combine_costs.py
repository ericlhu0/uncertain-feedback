"""Tests for folding per-round generated costs into one unified cost."""

# pylint: disable=missing-function-docstring

from __future__ import annotations

import json
import pickle
import shlex
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from uncertain_feedback.cost_generation import (
    CombineCostGenerator,
    CostRound,
    stall_retired_note,
)
from uncertain_feedback.cost_generation.agent_costs import (
    _bwrap_usable,
    _return_claude_login,
)
from uncertain_feedback.cost_generation.landlock import abi_version
from uncertain_feedback.cost_generation.prompts import build_combine_task_body
from uncertain_feedback.evaluation_mechanism import EvalState
from uncertain_feedback.planners.mpc import ArmMPC
from uncertain_feedback.planners.mpc.costs import (
    CompositeTrajectoryCost,
    GeneratedCostContext,
    GeneratedPythonCost,
    JointLimitCost,
    build_generated_cost_context,
    replace_generated_costs,
)
from uncertain_feedback.planners.mpc.human import Human

_CODE = (
    "def path_margins(features, params):\n"
    "    return {'bend': features['elbow_flexion'] - params['max']}\n"
)


def _context() -> GeneratedCostContext:
    return build_generated_cost_context(
        Human(),
        mdm_traj=np.zeros((3, 3, 3)),
        window=3,
    )


def _round(tmp_path: Path, index: int) -> CostRound:
    round_dir = tmp_path / f"round_{index:02d}"
    round_dir.mkdir()
    full_cfg = SimpleNamespace(
        steps=3,
        horizon=2,
        n_mpc_samples=4,
        max_angle_delta=0.01,
        seed=0,
        cartesian=SimpleNamespace(goals=[[0.1, 0.2, 0.3]], threshold=0.05),
        constraints={},
        mppi_temperature=None,
        llm_cost=SimpleNamespace(
            limit_weight=1000.0, pullback_weight=10.0, enforcement="hard"
        ),
        user=f"secret_persona_{index}",
        persona_goals={f"secret_persona_{index}": [[9.0, 9.0, 9.0]]},
    )
    state = EvalState(
        cfg=full_cfg,  # type: ignore[arg-type]
        human=Human(),
        correction_traj=np.zeros((2, 3, 3)),
        window=2,
        base_extra_costs=CompositeTrajectoryCost(),
    )
    state.cfg = full_cfg  # type: ignore[assignment]
    with open(round_dir / "state.pkl", "wb") as file:
        pickle.dump(state, file)
    (round_dir / "image.png").write_bytes(b"image")
    return CostRound(
        index=index,
        goal=(0.1 + index, 0.2, 0.3),
        feedback_text=f"feedback {index}",
        trigger_step=4 + index,
        round_dir=round_dir,
        state_path=round_dir / "state.pkl",
        cost_code=_CODE,
        params={"max": float(index + 1)},
        summaries={"round": index},
        image_paths=(round_dir / "image.png",),
        trajectory_index=2,
        trigger_reason="text_time" if index == 0 else "discomfort",
        trigger_violation=None if index == 0 else 0.03,
    )


def test_combine_prompt_marks_rounds_deleted_during_the_run(tmp_path: Path) -> None:
    kept = _round(tmp_path, 0)
    retired = replace(
        _round(tmp_path, 1), retired=stall_retired_note("keep my elbow lower")
    )
    assert CostRound.from_json(retired.to_json()).retired == retired.retired

    prompt, _ = build_combine_task_body([kept.to_json(), retired.to_json()])
    assert prompt.count("Deleted during the run:") == 1
    assert "keep my elbow lower" in prompt
    plain, _ = build_combine_task_body([kept.to_json()])
    assert "Deleted during the run" not in plain


def test_replace_generated_costs_drops_all_generated_terms() -> None:
    context = _context()
    base = JointLimitCost(
        slots=(0,), low=np.full((1, 3), -1.0), high=np.full((1, 3), 1.0)
    )
    old_a = GeneratedPythonCost(_CODE, {"max": 1.0}, context)
    old_b = GeneratedPythonCost(_CODE, {"max": 2.0}, context)
    new = GeneratedPythonCost(_CODE, {"max": 3.0}, context)
    composite = CompositeTrajectoryCost([base, old_a, old_b])

    assert replace_generated_costs(composite, new).terms() == (base, new)
    assert replace_generated_costs(composite, None).terms() == (base,)


def test_cost_round_json_round_trip_uses_absolute_paths(tmp_path) -> None:
    round_ = _round(tmp_path, 1)

    restored = CostRound.from_json(round_.to_json())

    assert restored == CostRound(
        **{
            **round_.__dict__,
            "round_dir": round_.round_dir.resolve(),
            "state_path": round_.state_path.resolve(),
            "image_paths": tuple(path.resolve() for path in round_.image_paths),
        }
    )


def test_cost_round_loads_legacy_history_without_new_trigger_fields(tmp_path) -> None:
    data = _round(tmp_path, 0).to_json()
    data.pop("trajectory_index")
    data.pop("trigger_reason")
    data.pop("trigger_violation")

    restored = CostRound.from_json(data)

    assert restored.trajectory_index == 0
    assert restored.trigger_reason == "discomfort"
    assert restored.trigger_violation is None


def test_combine_generator_writes_per_round_scores_and_replaces(
    tmp_path, monkeypatch
) -> None:
    context = _context()
    rounds = [_round(tmp_path, 0), _round(tmp_path, 1)]
    run_dir = tmp_path / "combine"
    base = JointLimitCost(
        slots=(0,), low=np.full((1, 3), -1.0), high=np.full((1, 3), 1.0)
    )
    old = GeneratedPythonCost(_CODE, {"max": 9.0}, context)
    mpc = ArmMPC(Human(), extra_costs=CompositeTrajectoryCost([base, old]))
    generator = CombineCostGenerator(
        context=context,
        instruction="feedback",
        summaries={},
        run_dir=run_dir,
        use_images=True,
        mpc=mpc,
        rounds=rounds,
    )

    def fake_codex() -> None:
        response = {
            "description": "combined",
            "code": _CODE,
            "params": {"max": 4.0},
            "explanation": "",
            "recipient_explanation": "",
        }
        (run_dir / "response.json").write_text(json.dumps(response), encoding="utf-8")
        (run_dir / "stage_log.md").write_text(
            "## Evidence synthesis\n", encoding="utf-8"
        )
        (run_dir / "ITERATION_LOG.md").write_text(
            "all rounds checked\n", encoding="utf-8"
        )
        (run_dir / "codex.log").write_text("fake codex\n", encoding="utf-8")

    monkeypatch.setattr(generator, "_save_reference_video", lambda: None)
    monkeypatch.setattr(generator, "_run_codex", fake_codex)
    monkeypatch.setattr(
        generator,
        "_score_rounds",
        lambda *_args: {"per_round": {"0": 1.0, "1": 2.0}, "mean": 1.5},
    )

    combined = generator.generate(install=True)

    assert combined is not None
    assert json.loads((run_dir / "scores.json").read_text(encoding="utf-8"))[
        "per_round"
    ] == {"0": 1.0, "1": 2.0}
    assert mpc._extra_costs.terms() == (base, combined)
    task = (run_dir / "TASK.md").read_text(encoding="utf-8")
    assert str(tmp_path) not in task
    assert "/tmp/workspace/inputs/round_00/state.pkl" in task
    staged_state_path = run_dir / "inputs" / "round_00" / "state.pkl"
    staged_payload = staged_state_path.read_bytes()
    assert b"secret_persona_0" not in staged_payload
    assert b"persona_goals" not in staged_payload
    assert not hasattr(EvalState.load(staged_state_path).cfg, "user")


def test_combine_verification_keeps_accepted_motion_and_each_rounds_ordering(
    tmp_path,
) -> None:
    human = Human()
    rest = float(_context().elbow_flexion_angles(human.q[None])[0])

    def bent(start: float, end: float, n: int) -> np.ndarray:
        q = np.tile(human.q, (n, 1))
        q[:, 6] += np.linspace(start, end, n)
        return q

    # Accepted without complaint up to 0.2 past rest; then the person chose a
    # correction ending at 0.4 over a plan that went on to 0.8.
    state = EvalState(
        cfg=SimpleNamespace(  # type: ignore[arg-type]
            steps=3,
            horizon=2,
            n_mpc_samples=4,
            max_angle_delta=0.01,
            seed=0,
            cartesian=None,
            constraints={},
            mppi_temperature=None,
            llm_cost=SimpleNamespace(
                limit_weight=1000.0, pullback_weight=10.0, enforcement="hard"
            ),
        ),
        human=human.reset_human_with_q(bent(0.0, 0.2, 5)[0]).step(
            bent(0.0, 0.2, 5)[1:]
        ),
        correction_traj=bent(0.2, 0.4, 5),
        window=3,
        base_extra_costs=CompositeTrajectoryCost(),
        reference_traj=bent(0.2, 0.8, 5),
    )
    state.save(tmp_path / "state.pkl")
    round_ = replace(_round(tmp_path, 0), state_path=tmp_path / "state.pkl")
    generator = CombineCostGenerator(
        context=_context(),
        instruction="feedback",
        summaries={},
        run_dir=tmp_path / "combine",
        rounds=[round_],
    )

    def failures(limit: float) -> list[str]:
        checks = generator._verify_rounds(_CODE, {"max": rest + limit}, "")
        return checks["0"]["failures"]

    # Stricter than the chosen correction itself, which was only preferred to
    # the plan: fine, as long as it still goes past the limit by less.
    assert not failures(0.3)
    # Accepted motion must stay inside.
    assert "executed history exceeds" in failures(0.1)[0]
    # A limit neither motion reaches no longer says why one was chosen.
    assert "no longer beats what it replaced" in failures(1.0)[0]


_requires_sandbox = pytest.mark.skipif(
    not _bwrap_usable() and abi_version() < 1,
    reason="neither bwrap nor Landlock can confine the agent on this host",
)


@_requires_sandbox
def test_combine_codex_streams_output_to_console_and_log(tmp_path, capsys) -> None:
    run_dir = tmp_path / "combine"
    run_dir.mkdir()
    message = "combiner reasoning summary"
    command = (
        f"{shlex.quote(sys.executable)} -c "
        f"{shlex.quote(f'print({message!r}, flush=True)')}"
    )
    generator = CombineCostGenerator(
        context=_context(),
        instruction="feedback",
        summaries={},
        run_dir=run_dir,
        agent_cmd=command,
        rounds=[],
    )

    generator._run_codex()

    assert f"[cost-gen][combine] codex output:\n{message}" in capsys.readouterr().out
    assert message in (run_dir / "codex.log").read_text(encoding="utf-8")


@_requires_sandbox
def test_agent_sandbox_hides_oracle_and_prior_runs(tmp_path) -> None:
    """Under bwrap the hidden files are not mounted; under Landlock they exist
    but cannot be opened, and ``/proc`` (other processes, mounts) is closed."""
    secret_session_name = "hidden_persona_session"
    run_dir = tmp_path / secret_session_name / "combine"
    run_dir.mkdir(parents=True)
    marker = run_dir / "visible.txt"
    marker.write_text("visible", encoding="utf-8")
    repo = Path(__file__).resolve().parents[1]
    oracle = repo / "src" / "uncertain_feedback" / "simulated_users" / "personas.py"
    outputs = repo / "outputs"
    script = (
        "from pathlib import Path\n"
        "assert Path('visible.txt').read_text() == 'visible'\n"
        "Path('written.txt').write_text('ok')\n"
        "def closed(read):\n"
        "    try:\n"
        "        read()\n"
        "    except (FileNotFoundError, NotADirectoryError, PermissionError):\n"
        "        return True\n"
        "    return False\n"
        f"assert closed(lambda: Path({str(oracle)!r}).read_text())\n"
        f"assert closed(lambda: list(Path({str(outputs)!r}).iterdir()))\n"
        "assert closed(lambda: Path('/proc/1/cmdline').read_bytes()) or "
        f"{secret_session_name!r} not in Path('/proc/self/mountinfo').read_text()\n"
        "print('isolated', flush=True)\n"
    )
    command = f"{shlex.quote(sys.executable)} -c " f"{shlex.quote(script)}"
    generator = CombineCostGenerator(
        context=_context(),
        instruction="feedback",
        summaries={},
        run_dir=run_dir,
        agent_cmd=command,
        rounds=[],
    )

    generator._run_codex()

    assert "isolated" in (run_dir / "codex.log").read_text(encoding="utf-8")


@_requires_sandbox
def test_claude_agent_gets_only_the_login_and_returns_a_refresh(
    tmp_path, monkeypatch
) -> None:
    host_config = tmp_path / "host_claude"
    host_config.mkdir()
    login = {"accessToken": "a", "refreshToken": "r", "expiresAt": 1}
    (host_config / ".credentials.json").write_text(
        json.dumps({"claudeAiOauth": login, "mcpOAuth": {"server": "secret"}})
    )
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(host_config))
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "claude").write_text("#!/bin/sh\n")
    (bin_dir / "claude").chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{Path(sys.executable).parent}")
    run_dir = tmp_path / "combine"
    run_dir.mkdir()
    generator = CombineCostGenerator(
        context=_context(),
        instruction="feedback",
        summaries={},
        run_dir=run_dir,
        agent_cmd="claude -p",
        rounds=[],
    )
    (tmp_path / "runtime_parent").mkdir()

    command = generator._isolated_command(
        ["claude", "-p", "task"], tmp_path / "runtime_parent", run_dir
    )

    agent_home = tmp_path / "runtime_parent" / "codex-home"
    staged = json.loads((agent_home / ".credentials.json").read_text())
    assert staged == {"claudeAiOauth": login}
    assert any("CLAUDE_CONFIG_DIR" in arg for arg in command)
    # The combiner searches the literature, so its web tools stay on.
    assert "--disallowedTools" not in command

    refreshed = {**login, "accessToken": "b", "expiresAt": 2}
    (agent_home / ".credentials.json").write_text(
        json.dumps({"claudeAiOauth": refreshed})
    )
    _return_claude_login(agent_home)

    host = json.loads((host_config / ".credentials.json").read_text())
    assert host == {"claudeAiOauth": refreshed, "mcpOAuth": {"server": "secret"}}
