"""Run the bound-transfer evaluation for one (approach, benchmark, seed) with hydra.

    uv run python evaluation/run_bound_transfer.py -m seed=0 \\
        approach=mdm_language,full \\
        benchmark=bound_transfer \\
        mpc_config=src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml \\
        hydra.sweep.dir=outputs/bound_transfer/seed0

Per task the approach learns on the first goal (a full episode under
``task_NN_.../learn``), then every later goal is probed: the unlearned plan
provokes feedback, the approach proposes a menu, and each candidate is scored
by its hidden-bound violation. ``menu.csv`` at the run root has one row per
candidate and ``probes.csv`` one per probe, the persona's verdict on the
correction that would run; pool runs with ``analyze_results.py``. With
``later_goals=episodes`` every goal is played end to end instead and
``menu.csv`` has one row per candidate of every feedback round, judged as
proposed (:func:`round_menu_rows`).

With ``resume_from=<an earlier run dir>`` each task skips learning and probes
with what its namesake there learned, so arms that differ only in steering
(e.g. ``approach=full approach/steering=none``) probe the same learned state.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import hydra
import pandas as pd
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig

from evaluation.approaches.base import Approach
from evaluation.benchmarks.base import Benchmark
from evaluation.benchmarks.episode import with_goal_stall
from evaluation.benchmarks.structs import MenuProbe
from evaluation.benchmarks.transfer import run_transfer, run_transfer_episodes
from evaluation.metrics.cost_learning.menu import (
    menu_rows,
    probe_row,
    round_menu_rows,
)
from uncertain_feedback.motion_generators import make_motion_generator
from uncertain_feedback.planners.mpc.config import load_mpc_config
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.simulated_users import get_persona

_REPO_ROOT = Path(__file__).resolve().parents[1]


@hydra.main(version_base=None, config_name="config", config_path="conf")
def _main(cfg: DictConfig) -> None:
    os.chdir(_REPO_ROOT)
    try:
        _run(cfg)
    finally:
        os.chdir(_REPO_ROOT)


def _run(cfg: DictConfig) -> None:
    out_dir = Path(HydraConfig.get().runtime.output_dir).resolve()
    approach = hydra.utils.instantiate(cfg.approach)
    assert isinstance(approach, Approach)
    benchmark = hydra.utils.instantiate(cfg.benchmark)
    assert isinstance(benchmark, Benchmark)
    mpc_config = Path(cfg.mpc_config)
    if not mpc_config.is_absolute():
        mpc_config = _REPO_ROOT / mpc_config
    seed = int(cfg.seed)
    run_cfg = with_goal_stall(
        replace(load_mpc_config(mpc_config), seed=seed), cfg.goal_stall
    )
    if cfg.sim_chooser is not None:
        run_cfg = replace(
            run_cfg,
            simulated_user=replace(
                run_cfg.simulated_user, chooser=str(cfg.sim_chooser)
            ),
        )
    human = Human(pose=run_cfg.pose, arm=run_cfg.arm)
    gen = (
        make_motion_generator(run_cfg.motion_generator, None, seed=seed)
        if approach.requires_generator
        else None
    )
    tasks = benchmark.generate_tasks(seed, run_cfg)
    if cfg.max_tasks is not None:
        tasks = tasks[: int(cfg.max_tasks)]

    # Repo-root relative like mpc_config: the generator's loader moved the cwd.
    resume_from = None if cfg.resume_from is None else _REPO_ROOT / cfg.resume_from
    probes: list[MenuProbe] = []
    round_rows: list[dict[str, Any]] = []
    for task_id, task in enumerate(tasks):
        user = task.user if task.user is not None else get_persona(task.persona)
        episode_dir = out_dir / f"task_{task_id:02d}_{task.persona}_{task.verbalizer}"
        approach.reset(run_cfg, human, gen, user, task.seed, episode_dir)
        resume_dir = None if resume_from is None else resume_from / episode_dir.name
        if cfg.later_goals == "episodes":
            goals = run_transfer_episodes(
                run_cfg, human, user, task, approach, episode_dir, resume_dir
            )
            round_rows.extend(
                {**row, "goal_index": goal_index}
                for goal_index, interactions in enumerate(goals)
                for item in interactions
                for row in round_menu_rows(item)
            )
            pd.DataFrame(round_rows).to_csv(out_dir / "menu.csv", index=False)
            continue
        probes.extend(
            run_transfer(run_cfg, human, user, task, approach, episode_dir, resume_dir)
        )
        menu = pd.DataFrame([row for probe in probes for row in menu_rows(probe)])
        menu.to_csv(out_dir / "menu.csv", index=False)
        pd.DataFrame([probe_row(probe) for probe in probes]).to_csv(
            out_dir / "probes.csv", index=False
        )
    if probes:
        print(
            menu.groupby("goal_index")["violation"].agg(["mean", "count"]).to_string()
        )
    print(f"[transfer] wrote {out_dir}")


if __name__ == "__main__":
    _main()  # pylint: disable=no-value-for-parameter
