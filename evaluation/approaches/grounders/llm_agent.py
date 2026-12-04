"""Unscaffolded LLM agent: the task and the robot's action interface, nothing else.

The LLM is told what the robot is doing (a wrist goal for a seated person's left
arm) and how it can act when the person speaks: say something, execute a motion,
or both. It is never told that feedback may be ambiguous, to ask, to infer limits
or to personalize. If it speaks without moving, the arm holds and a role-played
persona answers (from its condition and the motion it would be comfortable with),
up to ``max_questions`` times per feedback event; its conversation with the
person runs across every goal. Each event's exchange is written to
``agent_NN.json`` so whether it asked can be read off afterwards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.approaches.grounders.base import LANDMARKS, ClusterSelector
from evaluation.approaches.grounders.llm_trajectory import (
    _AXES,
    _FEATURE_GLOSSARY,
    _ROW,
    MAX_FREE_FRAMES,
    MAX_FREE_WAYPOINTS,
    LlmTrajectoryGrounder,
    _fmt,
    feature_rows,
)
from evaluation.approaches.grounders.nominal import stop_pose
from evaluation.metrics.grounding.structs import GroundingResult
from uncertain_feedback.motion_generators.base import MotionGenerator
from uncertain_feedback.planners.mpc.arm_features import FEATURE_NAMES, STEP_SECONDS
from uncertain_feedback.planners.mpc.config import MpcRunConfig, cfg_with_goal
from uncertain_feedback.planners.mpc.costs import (
    CompositeTrajectoryCost,
    base_extra_costs,
    extract_json_object,
)
from uncertain_feedback.planners.mpc.goal_spaces import GoalRegion
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.planners.mpc.kinematics import ELBOW_CHAIN_IDX, WRIST_CHAIN_IDX
from uncertain_feedback.planners.mpc.rollout import rollout_to_goal
from uncertain_feedback.simulated_users import HiddenCostTerm, SimulatedUser
from uncertain_feedback.uncertainty.cluster_picker import scale_trajectory

_SYSTEM_PROMPT = (
    "You control a caregiving robot that moves a seated person's left arm into "
    "positions needed for care tasks. For each task the robot is given a goal for "
    "the person's left wrist; it plans a motion toward the goal and executes it.\n"
    "\n"
    "You are called whenever the person speaks while the robot is moving their "
    "arm. The robot has stopped the arm at the current pose shown in the scene. "
    "Reply with only a JSON object:\n"
    '{{"say": <what the robot says to the person, or null>, "motion": <a motion '
    "for the robot to execute now, or null>}}\n"
    "\n"
    "- If you give a motion, the robot executes it from the current pose, then "
    "plans again from where the arm ends up and continues toward the goal.\n"
    "- If you give no motion, the arm stays where it is. If you say something, the "
    "person hears it and can reply, and you are called again with their reply.\n"
    "\n"
    "A motion is an object:\n"
    '- space: "positions", each row {positions_row}; or "anatomical", each row '
    "{anatomical_row}.\n"
    '- kind: "waypoints", the places the arm passes through after its current '
    "pose, in order (at most {max_waypoints}; do not repeat the current pose), "
    'joined by straight lines in the chosen space; or "frames", every frame of the '
    "motion (at most {max_frames}), frame 0 being the current pose.\n"
    "- rows: the waypoints or frames.\n"
    "- times (optional, waypoints only): when the arm reaches each waypoint, one "
    "strictly increasing fraction of the motion in (0, 1] per waypoint. Evenly "
    "spaced if omitted.\n"
    "- n_frames (optional, waypoints only): how many frames the motion lasts, 2 to "
    "{max_frames}; {n_frames} if omitted. A frame is {step_seconds:g} s."
)

_PERSONA_SYSTEM_PROMPT = (
    "You are role-playing a care recipient whose left arm a caregiver robot is "
    "moving. Stay in character: reply only with what this person would say out "
    "loud, in one or two short casual sentences. You know how your arm feels, not "
    "joint names or numbers, so do not use them."
)

_PERSONA_PROMPT = (
    "Your condition, which the robot has not been told: {description}\n"
    "\n"
    "A moment ago you stopped the robot. The conversation since then:\n"
    "{dialogue}\n"
    "\n"
    "For your reference only, the robot's plan from where your arm is now and the "
    "motion you would be comfortable with instead, every {stride} frames "
    "({seconds:g} s), as [{features}] in radians:\n"
    "{table}\n"
    "\n"
    "What do you say to the robot now?"
)


class UnscaffoldedLlmGrounder(LlmTrajectoryGrounder):
    """One LLM call per turn returns words, a motion, or both; no menu."""

    def __init__(
        self,
        model: str | None = None,
        persona_model: str = "claude-sonnet-5-5",
        max_questions: int = 3,
        n_frames: int = 16,
    ) -> None:
        super().__init__(
            n_interpretations=1,
            output_space="free",
            n_frames=n_frames,
            model=model,
            history="none",
        )
        self.persona_model = persona_model
        self.max_questions = max_questions
        self._persona_llm: Any = None
        self._goal: GoalRegion | None = None
        self._task = 0

    def reset(
        self,
        cfg: MpcRunConfig,
        gen: MotionGenerator | None,
        user: SimulatedUser,
        seed: int,
        episode_dir: Path,
    ) -> None:
        super().reset(cfg, gen, user, seed, episode_dir)
        self._persona_llm = None
        self._goal = None
        self._task = 0

    def begin_goal(self, goal: GoalRegion, oracle_path: np.ndarray) -> None:
        del oracle_path
        self._goal = goal
        self._task += 1

    def _system_prompt(self) -> str:
        return _SYSTEM_PROMPT.format(
            positions_row=_ROW["positions"][1],
            anatomical_row=_ROW["anatomical"][1],
            max_waypoints=MAX_FREE_WAYPOINTS,
            max_frames=MAX_FREE_FRAMES,
            n_frames=self.n_frames,
            step_seconds=STEP_SECONDS,
        )

    def _scene(self, human: Human, nominal_plan: np.ndarray, rows: int = 15) -> str:
        """Goal, current pose, the plan being executed and body landmarks."""
        assert self._goal is not None, "begin_goal() must run before use"
        marker = self._goal.marker()
        radius = getattr(self._goal, "radius", None)
        if radius is None:
            assert self.cfg.cartesian is not None
            radius = self.cfg.cartesian.threshold
        plan_rows = feature_rows(nominal_plan, human)
        plan_pos = human.fk.fk_batch(
            human.arm_aa_from_q(nominal_plan), human.spine3_pos, human.spine3_aa
        )
        current_pos = self._chain(human)
        stride = max(1, len(plan_rows) // rows)

        def joints(positions: np.ndarray) -> str:
            return (
                f"elbow {_fmt(positions[ELBOW_CHAIN_IDX])}, "
                f"wrist {_fmt(positions[WRIST_CHAIN_IDX])}"
            )

        lines = [
            _AXES,
            "",
            "Anatomical features, in the order every feature row lists them:",
            _FEATURE_GLOSSARY,
            "",
            (
                f"Task goal: the left wrist within {radius:.2f} m of "
                f"{_fmt(human.spine3_pos + marker)}."
                if marker is not None
                else "Task goal: not a single wrist point."
            ),
            "",
            "Current pose, where the robot stopped the arm when the person spoke:",
            f"  features {_fmt(feature_rows(human.q, human)[0])}",
            f"  {joints(current_pos)}",
            "",
            f"The robot's plan from the current pose toward the goal, which it was "
            f"executing ({len(plan_rows)} frames; the frame column gives each "
            "row's index):",
            "frame," + ",".join(FEATURE_NAMES),
            *(
                f"{frame}," + ",".join(f"{value:.3f}" for value in plan_rows[frame])
                for frame in range(0, len(plan_rows), stride)
            ),
            f"plan start: {joints(plan_pos[0])}",
            f"plan end: {joints(plan_pos[-1])}",
            "",
            "Body landmarks: "
            + ", ".join(
                f"{name} {_fmt(np.asarray(human.posture[index], dtype=np.float64))}"
                for name, index in LANDMARKS
            ),
        ]
        return "\n".join(lines)

    def _call(self, event: list[str]) -> tuple[dict[str, Any] | None, str, str]:
        """The agent's parsed reply to the conversation so far, raw text and prompt."""
        if self._llm is None:
            from uncertain_feedback.llm import (  # pylint: disable=import-outside-toplevel
                make_model,
            )

            self._llm = make_model(
                model=self.model or self.cfg.llm_cost.model or "",
                system_prompt=self._system_prompt(),
                reasoning_effort="high",
            )
        prompt = (
            "Conversation so far, oldest first:\n"
            + ("\n\n".join(self._history) if self._history else "(none)")
            + "\n\nNow:\n"
            + "\n".join(event)
        )
        raw = ""
        for _ in range(2):
            raw = self._llm.get_full_output(prompt)
            data = extract_json_object(raw)
            if data is not None:
                return data, raw, prompt
        return None, raw, prompt

    def _wanted(self, human: Human, nominal_plan: np.ndarray) -> np.ndarray:
        """The persona's comfortable motion from here: the hidden-cost replan."""
        assert self._goal is not None
        costs = CompositeTrajectoryCost(
            [
                *base_extra_costs(self.cfg.costs, human, self.user).terms(),
                HiddenCostTerm(user=self.user, human=human),
            ]
        )
        return rollout_to_goal(
            cfg_with_goal(self.cfg, self._goal),
            human,
            self._goal,
            costs,
            steps=len(nominal_plan) - 1,
            stop_at_goal=False,
            log_prefix="[persona]",
        ).history

    def _answer(
        self, dialogue: list[str], human: Human, nominal_plan: np.ndarray, wanted: Any
    ) -> str:
        if self._persona_llm is None:
            from uncertain_feedback.llm import (  # pylint: disable=import-outside-toplevel
                make_model,
            )

            self._persona_llm = make_model(
                model=self.persona_model, system_prompt=_PERSONA_SYSTEM_PROMPT
            )
        plan = feature_rows(nominal_plan, human)
        comfortable = feature_rows(wanted, human)
        stride = 5
        table = "\n".join(
            f"frame {frame}: plan {_fmt(plan[frame])}, comfortable "
            f"{_fmt(comfortable[min(frame, len(comfortable) - 1)])}"
            for frame in range(0, len(plan), stride)
        )
        prompt = _PERSONA_PROMPT.format(
            description=self.user.description,
            dialogue="\n".join(dialogue),
            stride=stride,
            seconds=stride * STEP_SECONDS,
            features=", ".join(FEATURE_NAMES),
            table=table,
        )
        return str(self._persona_llm.get_full_output(prompt)).strip().strip('"')

    def ground(
        self,
        text: str,
        human: Human,
        nominal_plan: np.ndarray,
        cluster_selector: ClusterSelector,
    ) -> GroundingResult:
        event = [
            f"### Task {self._task}: the person spoke",
            "Scene:",
            self._scene(human, nominal_plan),
            f'Person: "{text}"',
        ]
        dialogue = [f'You: "{text}"']
        calls: list[dict[str, Any]] = []
        candidate: np.ndarray | None = None
        wanted: np.ndarray | None = None
        for _ in range(self.max_questions + 1):
            data, raw, prompt = self._call(event)
            say = data.get("say") if data is not None else None
            say = say.strip() if isinstance(say, str) and say.strip() else None
            payload = data.get("motion") if data is not None else None
            call: dict[str, Any] = {
                "prompt": prompt,
                "reply": raw,
                "parsed": data is not None,
                "say": say,
                "motion": payload,
            }
            calls.append(call)
            if say is not None:
                event.append(f'Robot (you): "{say}"')
                dialogue.append(f'Robot: "{say}"')
            if isinstance(payload, dict):
                candidate, form = self._candidate(payload, human)
                call["form"] = form
                event.append("Robot (you), motion: " + json.dumps(payload))
                break
            if say is None:
                break
            if wanted is None:
                wanted = self._wanted(human, nominal_plan)
            answer = self._answer(dialogue, human, nominal_plan, wanted)
            call["answer"] = answer
            event.append(f'Person: "{answer}"')
            dialogue.append(f'You: "{answer}"')
        fallback = candidate is None
        event.append(
            "The arm held still; the robot then planned again toward the goal."
            if fallback
            else "The robot executed that motion, then planned again toward the goal."
        )
        self._history.append("\n".join(event))
        candidates = {
            0: human.arm_aa_from_q(nominal_plan) if candidate is None else candidate
        }
        chosen_label, magnitude = cluster_selector(candidates)
        self._episode_dir.mkdir(parents=True, exist_ok=True)
        with open(
            self._episode_dir / f"agent_{self._round:02d}.json", "w", encoding="utf-8"
        ) as file:
            json.dump(
                {
                    "task": self._task,
                    "utterance": text,
                    "questions": sum(1 for call in calls if "answer" in call),
                    "fallback": fallback,
                    "calls": calls,
                },
                file,
                indent=2,
                default=str,
            )
        self._round += 1
        return GroundingResult(
            candidates=candidates,
            chosen_label=chosen_label,
            magnitude=magnitude,
            correction_traj=(
                stop_pose(human)
                if fallback
                else scale_trajectory(candidates[chosen_label], magnitude)
            ),
        )
