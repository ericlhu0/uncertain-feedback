# uncertain-feedback Codebase Map

**Last updated:** 2026-12-04
**Branch:** human-class

> **Maintenance rule:** Update this file whenever a new module, planner, cost term, or major data-pipeline step is added.

---

## 1. Top-Level Purpose

Confidence-aware language-grounded arm motion planning.

The system takes a **natural-language prompt** (e.g. "raise my left arm") and produces a **physically-tracked arm trajectory** on a simulated SMPL humanoid, using:

1. **MDM** (Motion Diffusion Model) — generates candidate arm trajectories from text
2. **UQ / clustering** — draws multiple diffusion samples, clusters them, lets the user (or auto-selector) pick a behaviorally-distinct cluster
3. **Sampling-based MPC** — tracks the selected trajectory, respecting configurable kinematic cost terms
4. **LLM-generated costs** — optionally asks an LLM (OpenAI) to write Python cost functions that are compiled and injected at runtime

---

## 2. Repository Layout

`evaluation/generate_scenarios.py` is the thin CLI for
`evaluation/benchmarks/informative_scenarios.py`: fixed-persona rejection sampling
by comfortable endpoints, a violating nominal path, a feasible oracle replan from
the last comfortable frame, and sustained positional/anatomical contrast. Saves
a selection audit and replayable NPZ cases; renders SMPL front/side comparison
videos using `utils/mesh_video.py`. The person is `--mpc-config`'s `Human` (pose file
+ `arm:`; sampled starts keep its clavicle) — there is no geometry directory. CLI and
thresholds are documented in README under "Generate informative correction scenarios".
No new YAML keys.
`evaluation/benchmarks/sampled_bounds.py` samples constant or linear coupled
synthetic preferences by separating a nominal excursion from comfortable history
and a goal witness. `generate_scenarios.py --sampled-bounds N` selects this source
and applies the same counterfactual correction criteria (random point goals); `generate_task_starts.py --sampled-bounds N` fits it against a
care-task config's goal region instead (`goal_pose=None` drops the goal witness, `clip_window` admits short rollouts;
both default off, which leaves the point-goal sampling unchanged); full bound parameters
are serialized in the selection audit.
`evaluation/benchmarks/scenarios.py` (`ScenarioBenchmark`, `benchmark/procedural.yaml`)
turns such a scenario directory into interaction tasks: one per accepted case, carrying
the case's start pose and goal and, for sampled-bound sets, its synthetic user
(`user_from_dict` rebuilds `SimulatedUser` from the audit row) via the
`InteractionTask.user` / `start_q` overrides `run_experiment.py` and `run_episode`
honour. `conf/mpc_procedural.yaml` is the matching planner config (sampler pacing,
40-step nominal window). YAML keys: `scenario_dir`, `recommended_only`.

```
uncertain-feedback/
├── evaluation/                       # Method-level evaluation harness (benchmarks x approaches x metrics, hydra). ARCHIVED DESCRIPTION: /share/bhattacharjee/eric_data/repo_doc_archive/extracted_sections/codebase_map_evaluation_tree.md — re-document from the code when the eval rebuild starts.
│   ├── run_bound_transfer.py         # Entry point (same hydra config): learn on each task's first goal via `run_episode`, then `run_transfer` probes every later goal's proposed menu against the hidden bound; `menu.csv` (one row per candidate, `menu_rows`) and `probes.csv` (one row per probe, `probe_row`: the persona's verdict on the correction that would run) at the run root. `later_goals` (`conf/config.yaml`, default `probe`; `episodes` plays every goal end to end via `transfer.run_transfer_episodes`, `menu.csv` then one row per candidate of every round, `round_menu_rows`). Honors `goal_stall` (shared `episode.with_goal_stall`) and `resume_from` (a previous bound-transfer run dir: each task skips learning, `approach.load`s its namesake's `learn/learned_state.json` and probes from the end of the goal-0 oracle path in that run's `learn/interactions.pkl`, so steering arms swapped in with `approach/steering=…` probe one frozen learned state)
│   ├── generate_goal_sequences.py    # Thin CLI over `benchmarks/goal_sequences.py`: `--mpc-config` (default `mdm_llm_transfer.yaml`), `--personas` (default every persona with path or speed limits), `--seeds`, `--seed`, `--later-goals`, `--max-candidates`, `--n-clusters`, `--workers`, `--judge-workers` (candidates of one persona judged at once in a process pool; same result as 1); writes `--config-out` (the base config copied with generated `persona_goals` + `feedback.uq.n_clusters`) and `--manifest-out` (JSON audit: candidates tried, rejection counts, per accepted goal and seed the trigger step, complaint kind, utterance)
│   ├── benchmarks/goal_sequences.py  # `generate_goal_sequences` / `goal_sequence`: per persona, candidate goals = wrists of `sample_arm_q` poses (rng keyed by seed + persona name, mm-rounded), kept when for every seed `transfer.feedback_situation` gives a probe and the persona's oracle reaches the goal without a complaint, and it is ≥ 2×`cartesian.threshold` from the persona's other goals, and for a combined persona each condition alone complains about the unlearned plan (`_admit_every_condition`, passed to `feedback_situation` as `admit`: whole rollout on goal 0, `feedback.frames` steps after the feedback pose later; rejection `not_every_restriction`); each seed chains from the config start pose, then from the previous oracle end (as `run_transfer`); `write_persona_config` writes an empty entry for a persona with no goal so the benchmark fails loudly
│   ├── generate_ambiguous_pairs.py   # Thin CLI over `benchmarks/ambiguous_pairs.py` (Experiment 1 construction, no LLM calls): `--out`, `--quota` (kept pairs per type), `--max-attempts` (per type), `--pair-types` (pose+pose, speed+pose, speed+speed), `--tasks` (default the five care tasks), `--workers`, `--correction-seeds`, `--heldout-per-task`, `--min-gap`, `--speed-notice` (`mean` | `every_step` [default]), `--speed-floor-scale` (multiplies `SPEED_FLOORS`), `--oracle-speed-window` (steps a speed oracle averages its cap over; default 5, 1 = every step), `--min-speed-gap` (0.4: a pair with a speed persona may pass on speed instead of the end-pose gap), `--config-dir` (default `evaluation/conf/exp1_care_tasks/`, the care tasks under MPPI); writes per kept pair `pair.json` / `trajectories.npz` / `statistics.png` / `motion_a.png` / `motion_b.png` / `corrections.mp4` and `summary.json` (funnel, counts by constraint kind, per pair end-pose gap and held-out tallies)
│   ├── label_ambiguous_pairs.py      # Thin CLI over `benchmarks/pair_labels.py`: `--run` (a `generate_ambiguous_pairs.py` output), `--model` (gpt-6-luna), `--n-labels` (4), `--budget` (dollars, metered in `<run>/api_cost.jsonl`), `--config-dir`; writes `<pair>/labels.json`, `<run>/labels_summary.json`
│   ├── run_pair_round.py             # Thin CLI over `benchmarks/pair_round.py`: `--run`, `--out`, `--pairs` / `--n-pairs`, `--arms`, `--seeds`, `--rule` / `--threshold`, `--menus` (reuse an earlier run's menus), `--budget` (every OpenAI call metered via `SpendLedger.meter_all`), `--workers`, `--model`, `--config-dir`; writes `<out>/seed<k>/<pair>/<arm>/<side>/{round,heldout}.json` and `<out>/rows.csv`
│   ├── benchmarks/ambiguous_pairs.py # `ConstraintSpec` (pose / coupled / speed statistic, `notice` = the persona's speed notice rule, `oracle_window` = steps the oracle's speed cap averages over, `user`, `limit_code` = the limit as `GeneratedPythonCost` code), `threshold_interval` (thresholds whose first complaint is at t with the pose at t - history_cut inside the limit), `draw_pair`, `Task` (care-task config, start sampler, `limit_cost` (limit code compiled against the task's body), `plan` with limits and learned limit code charged hard, `success` = reached + zero-tolerance acceptable), `construct_pair` (up to 20 starts until the pair type can fire, timing check with the real `first_complaint`, distinguishing corrections from per-seed oracle replans (`correct_pair`, also used to re-correct an existing pair; each replan warm-started by `continuing` = the reference's next `horizon` steps as action deltas, so a correction continues the motion under way instead of starting from rest), representatives = end-pose medoids, `end_gap` ≥ `min_gap`, or for a speed persona `passes_on_speed` = `speed_gap` ≥ `min_speed_gap` with at least half of the corrections facing the cap distinguishing), `heldout_starts` (a pair's comfortable fresh starts, drawn serially so they stay fixed) / `judge_heldout` (one start's four plans and checks: diagnostic / conservative_a/b / trivial, stalled plans stop and fail) / `add_heldout` (writes the judged starts; kept at ≥10 diagnostic and ≥5 conservative per persona), `build_quota` (batched construction until every type has its quota, then every waiting pair's held-out starts judged in parallel across the workers), `Task.start_at` (person and bound goal at a given q), `load_task` (per-process cached `Task.load`), `summarize`, `plot_pair`, `render_motions`, `render_video` (robot's plan with both representatives overlaid, `render_rollout_video` overlays)
│   ├── benchmarks/pair_labels.py     # Experiment 1 step 5 (OpenAI API): `feature_table` (every pose / 5-step-mean speed feature along the robot's plan and a correction, every 0.25 s, and the change, headed by `SIGNS`: higher shoulder rotation = turned inward), `label_image` (`label_<side>.png`: the correction against the plan), `label_pair` (one labeler call per persona decides the correction's one main change from the plan and writes n short motion instructions that each ask for it; the judge lists the A/B line pairs asking for the same change as `matches`; writes `labels.json`); `shared_utterance` (the pair's utterance: earliest judged match, non-pace first), `ask_question` / `answer_question` (the verbal arm)
│   ├── benchmarks/pair_round.py      # Experiment 1 learning round: `ARMS` (none, none_verbal, llm_menu, mdm), `menu` (4 LLM or MDM candidates shared by the pair), `intent_match` (distance) / `intent_direction` (cosine of departures from the plan) / `RULES` / `choose` (accepted candidate scoring highest by the rule, at least its threshold, else none), `learned_features` (features the learned code reads; `identified` column), `learn` (one `ImmediateCostGen` call, language-only without a pick), `score_heldout` (frozen learned limits on diagnostic / conservative held-out tasks), `margin_errors` (FAR/FRR over stored held-out plan frames), `run_pair`
│   ├── conf/benchmark/bound_transfer_combined.yaml  # five combined personas whose goals put both conditions in play (pair with `conf/mpc_transfer_combined.yaml`: each on its first-listed condition's `mpc_transfer_personas.yaml` goals)
│   ├── conf/benchmark/bound_transfer_personas.yaml  # the eleven restricted personas on generated goal sequences (pair with `conf/mpc_transfer_personas.yaml`), max_goals 5, everyday feedback, 5 learning rounds
│   ├── conf/mpc_transfer_personas.yaml  # generated by `generate_goal_sequences.py`: `mdm_llm_transfer.yaml` with `feedback.uq.n_clusters: 4` and the generated `persona_goals`, then `llm_cost.model`/`agent_cmd` set by hand to Claude Opus 5.5; audit in `conf/mpc_transfer_personas_manifest.json`
│   ├── run_speed_eval.py             # Entry point (argparse, no hydra; no LLM, no motion generator): the three-arm hidden-limit evaluation. `--out-dir`, `--personas` (default the two speed personas; any key of `benchmarks/speed.CONSTRAINTS`, which also holds two path personas), `--tasks` (care-task config names, default `elbow_extension bathing transfer`), `--starts` (kept per persona and task), `--seed`, `--max-attempts`, `--correction <npz>` (`correction_q` `(T, 7)`, played back from each start; omit for the reach alone), `--weight` (the `hidden_soft` arm's, default 10), `--limit-weight` (the `constraint` arm's hard penalty, default 1000), `--pullback-weight` (its cost for staying past a path limit, default 10)
│   ├── benchmarks/speed.py           # `run_speed_eval`: per persona, care task and sampled start (`sample_arm_q`; kept when the start is inside the persona's path bounds, the base costs are zero there, the `none` arm reaches the goal and the persona complains about it) the arm follows the correction, then reaches for the task's goal under `ARMS` = `none` / `hidden_soft` (the hidden limit as the old soft cost, weight × squared excess averaged over the horizon: `HiddenSpeedTerm` for a speed persona, `HiddenCostTerm` otherwise) / `constraint` (`CONSTRAINTS[persona]`: the same limit hand-written as `speed_margins` / `path_margins`, installed as a `GeneratedPythonCost` and so charged hard). Playback bypasses every cost, so it is the same motion in all three arms. `run_arm` steps one `ArmMPC` (`push_trajectory` of the re-anchored correction, then `run_planning_loop`) into a `SpeedRun` (`executed`, `playback_steps`, `reached`; `playback` / `reach` = its two stretches); `arm_costs(arm, user, human, base, weight, limit_weight, pullback_weight)`, `complaint` (when and what the persona would say), `speed_row` (violation overall and per stretch as `playback_*` / `reach_*`, `duration_ratio` against the `none` arm), `render_run` (`render_rollout_video`: playback orange, reach blue, steps over the hidden limit red). Writes `speed_eval.csv`, `summary.csv` (`SUMMARY_COLUMNS`), `runs/<persona>_<task>_<start>.npz`, `videos/<persona>_{none,constraint}.mp4`
│   ├── metrics/speed.py              # `step_excess(user, human, segment, dt)` (per step: speed over the cap for a speed persona, else the path-bound violation of the frame the step ends on) and `limit_violation(user, human, segments, dt)`: `over_limit_share` and `peak_excess` (rad, m/s or rad/s), computed within single-clock segments so no step is taken across a seam; NaN when the segments hold no step. `felt_segments(interaction)`: every motion the persona went through on one goal, split at each rewind (the motion before feedback up to its trigger, then per round the feedback pose + correction + continuation up to the next complaint), so the rewound steps the persona felt count and no speed is taken across the instant reset. `learned_limit_row(code, params, user)`: a learned cost against a speed persona's hidden limits — `speed_cap` (states `speed_margins`), `right_feature`, `catches` (a step at 4x a hidden cap, the capped way, from the pose where the cap is tightest, is over its margins), `spares_reverse` (the same step the other way is not; `None` for an unsigned speed). `speed_unit(limit)` (rad/s for a `_rate`, m/s for a speed) and `peak_speed(limit, human, motion, dt)` (the limit's feature at the fastest step, the capped way; `-inf` with no step) serve the bound-transfer probe verdict
│   ├── benchmarks/transfer.py        # `feedback_situation(cfg, human, user, task, goal_index, q_start, goal_dir, admit=None)` → `(oracle_path, FeedbackSituation | None)`: the pre-grounding half of a probe (`admit(start, unlearned, at_feedback, step)` lets a goal search decline before any oracle rollout; the oracle path is then empty) — oracle path under base + `HiddenCostTerm` (+ `HiddenSpeedTerm` for a speed persona), unlearned base-cost rollout, complaint via `first_complaint` (path or noticed speed, as in the episode), rewind `history_cut`, nominal plan, intent from the oracle of the spoken condition alone (`spoken_condition`: for a combined persona the condition the complaint is about), utterance (`verbalize_speed` for a speed complaint); `FeedbackSituation` carries `spoken`, `goal`, `goal_cfg`, `oracle_costs`, `oracle_path`, `complaint`, `at_feedback`, `q_feedback`, `nominal_plan`, `intent`, `utterance`. `probe_menu` = that, then the approach's menu with the persona choosing as in an episode round (`history` = the motion so far) (`probe_NN/menu.npz` incl. `correction_q` and the raw generator draws `samples`/`sample_labels`, `episode.raw_draws`) and `run_transfer` (learn goal 0, or load it with `resume_dir`; probe goals 1..n from the previous oracle end; `probes.pkl`). `structs.MenuProbe` is the record (plus `intent`, `history`, `trigger_speed`, `trigger_threshold`, `choice` at the grounder's magnitude, and `correction_q`: the chosen candidate at that magnitude, or the one-frame stop pose when the grounder moves nothing)
│   ├── metrics/cost_learning/menu.py # `menu_rows(probe)`: per-candidate hidden-bound `correction_violation` of the proposed menu (the bound-transfer metric). `probe_row(probe)`: one record per probe, the persona's verdict on `correction_q` kept in parts — `executed`, `complaint` (`first_complaint` at `trigger_threshold` with the motion so far), `follows_request` / `follows_request_strict` (`judge_request`; a speed complaint: the complained-of feature peaks lower, the capped way, than in the nominal plan), `moved_enough` (named part past the verbalizer dead bands; true for speed), `peak_violation` / `mean_violation` (rad), `speed_excess` + `speed_unit` (NaN without speed limits), `menu_has_acceptable`, and the derived `acceptable` = no complaint and follows and moved enough
│   ├── conf/benchmark/bound_transfer.yaml  # five personas with transfer goals, everyday feedback, 5 learning rounds
│   ├── run_experiment.py             # Entry point (hydra, `conf/config.yaml`: `approach`, `benchmark`, `seed`, `mpc_config`, `max_tasks`, `tasks` = task indices to run (sweep it with `hydra/launcher=joblib` for one process per episode), `sim_chooser`, `resume_from` (a previous run dir: each episode first `approach.load`s its same-named episode's `learned_state.json`, failing if it is missing), `goal_stall` (default true: adds `cartesian.stall` defaults to the mpc_config unless it sets its own, so stalled rollouts get proposals; false = pre-2026-10-06 behavior); MDM is loaded only for approaches that ground with it, and every arm plans on the config's `Human`): play one (approach, benchmark, seed); per task `approach.reset(cfg, human, gen, …)` + `run_episode(cfg, human, …)` into `task_NN_<persona>_<verbalizer>/`, `goals.csv` at the run root. `-m` sweeps approaches/seeds
│   ├── analyze_results.py            # Pools every `interactions.pkl` under its roots: goal/round tables, `summary.csv` (per-approach means of success, reach, user turns, violation count, speed complaints, executed violation, felt over-limit share / peak excess, robot seconds; motion steps and duration ratio over goals reached), `learned_limits.csv` (speed personas: every cost in each episode's `learned_state.json` through `metrics/speed.py::learned_limit_row`, plus `retired`), result breakdown, success-at-k (per approach; per goal index for sequences; bound-transfer learning goals are read from `task_NN_.../learn/interactions.pkl`), per-event grounding/violation plots; every `menu.csv` → `all_menus.csv`, every `probes.csv` → `all_probes.csv` + `probe_summary.csv` (per approach: probes, acceptable share, menus with an acceptable option, mean `peak_violation` over path personas, mean `speed_excess` over speed personas per unit); roots with only CSVs (a `resume_from` run) skip the interaction tables
│   ├── paper_tables/                 # The 2026-10-20 audit's table scripts, in the repo so the paper's numbers regenerate from runs (the package's other scripts are on the `audit-fixes` branch). `grounding_table.py`: a reference `run_grounding.py` run (the LLM grounder or a parent checkpoint) against ours pooled over MDM seeds on their shared cases — direction, arc progress, violation, acceptable rate, position diversity; paired Δ with a case-bootstrap 95% CI and Wilcoxon p; reads the stored `chosen_direction`, recomputing it only for older runs given `--clips-dir`. `prior_evaluators.py` (GPU): the prior table under MDM's 2025 re-uploaded T2M evaluator AND the 2022 original that reproduces the published real-motion values (the re-upload reads R@1 ~0.05 low and invents small FID gaps); samples made as `run_prior.py` makes them and cached, `--pair a:b` for a paired bootstrap on R@3 / FID under the original
│   ├── approaches/cost_gen/          # `CostGen` (base.py: generate + record per-round `CostRound`s; `retire(terms, note)` stops planning with costs a rejected stall proposal left out while keeping their rounds, marked, for consolidation; `record` applies `RoundContext.retire` once the round's cost is accepted, before appending the round, so a consolidation in the same step sees the notes), `ImmediateCostGen` (stack every un-retired round cost), `HiddenLimitCostGen` (`cost_gen: hidden_limit`, the `hidden_limit_ceiling` approach: plans from the first step with the persona's hidden limit hand-written as margins, `benchmarks/speed.py` `CONSTRAINTS`, installed as a `GeneratedPythonCost` so the planner charges it hard and `LearnedSteering` steers with it; `Approach.reset` hands it the persona through `bind(human, user)`; learns and retires nothing — a ceiling, never the method), `ConsolidateCostGen` (within an episode each accepted round's cost stacks onto the unified one, like `ImmediateCostGen`; `consolidate()`, which `run_episode` calls through `Approach.consolidate` when the episode ends, replaces them all with one unified cost via `CombineCostGenerator` over every round — or a single round's own cost — and a failed combination leaves the stack in place; retiring the unified cost marks every round folded into it), `NoCostGen`; `snapshot(root)` / `restore(snapshot, root)` turn what was learned into JSON and back (the rounds' `to_json` with paths relative to `root`, each cost recompiled against its round's `state.pkl` context; consolidate adds the unified cost, the round whose context it runs in and the `pending` rounds still stacked on it). `approaches/base.py` `Approach.save(path)` / `load(path)` write and read `learned_state.json` (`LEARNED_STATE_FILE`: approach name, `resumed_from`, the cost learner's snapshot, the grounder's `memory()` = its conversation `_history`, which `Grounder` owns for the LLM grounders); `run_episode` saves it last; `Approach(plan_with_learned=False)` (approach `mdm_steer_only`) keeps the learned costs out of `planning_costs`, so they only steer the MDM menu
│   ├── approaches/grounders/oracle.py # `OracleGrounder`: ignores the utterance; candidate = `rollout_to_goal` from `q_feedback` under base + `HiddenCostTerm` for the nominal plan's length; receives the goal via `begin_goal` (a `Grounder` hook `run_episode` calls through `Approach.begin_goal` once per goal)
│   ├── benchmarks/scenarios.py       # `ScenarioBenchmark`: tasks from a `generate_scenarios.py` output dir (accepted cases' start pose, goal, serialized synthetic user via `user_from_dict`; `recommended_only` filters by the audit's `visual_review`)
│   ├── benchmarks/episode.py         # `run_episode`: per goal oracle path (base + `HiddenCostTerm`, + `HiddenSpeedTerm` for a speed persona) -> rollout -> trigger (`first_complaint` with the executed history, path or noticed speed; `_Motion.speed` / `Interaction.trigger_speed` / `FeedbackRound.retrigger_speed` record which speed limit, `None` for a path one; a stall proposal is approved when the persona has no complaint about it) -> feedback pose = `corrections.history_cut` steps before it (a fixed count that reads nothing of the hidden limit; the stall pose itself after a rejected proposal) -> rounds (attribute, verbalize — `verbalize_speed(limit)` for a speed complaint, whatever the task's verbalizer — ground, choose with `history=` the executed motion, learn, continue; under `chooser: cost_to_go` the route attribution/verbalizers/chooser compare against is replanned from the arm after each correction, `Interaction.oracle_path` stays the goal's first oracle path; `oracle_steps_to_goal` is that chooser's score); returns `list[Interaction]`, pickles `interactions.pkl`, writes `learned_state.json` (`Approach.consolidate`, then `Approach.save`), `episode_summary.json` (with `felt_limits`: `limit_violation` over every goal's `felt_segments`), `executed.npy`, `goal_NN/{oracle_path,initial_rollout}.npy`, `goal_NN/round_NN/trajectories.npz` (q_feedback, nominal_plan, correction(_q), continuation, candidate_<label>, raw `samples`+`sample_labels` when the grounder sampled; samples are stripped from the pickled `GroundingResult`)
│   ├── run_grounding.py              # Entry point: score a grounder (`--grounder llm` = `LlmTrajectoryGrounder`, 4 interpretations / 5 waypoints -> 50 frames; `mdm` = `MdmGrounder` on `--model-path`, config `feedback.uq`, no steering) on the sampled oracle cases of a captioned clip set — case i = run i, its first caption is the utterance, its hidden bound + oracle window the truth. The simulated user's chooser (`oracle_progress`: zero violation, nearest oracle end; the default `cost_to_go` runs as `oracle_progress` here, a case has no goal) picks from the menu and the scaled pick is what violation/progress score; diversity covers the menu; naive continuation scored as `nominal`. `mdm` grounds from `OracleCase.history` (the naive frames up to `q_feedback`) since 2026-11-05, `--static-prefix` for the earlier static-pose condition. Writes cases.csv / summary.csv and per-case trajectories.npz (reused on rerun)
│   ├── run_prior.py                 # Entry point: how well MDM checkpoints still model HumanML3D, MDM's pretraining distribution (`metrics/prior.py`); one sample per real test caption at its motion's own length + 100 x 20 for multimodality, per-model embeddings cached in `<out-dir>/cache/<name>.npz`; writes metrics.json, `--showcase` -> showcase.png; `--prompt-prefix "sks "` samples a tagged-replay checkpoint with the replay tag (the evaluator still reads the plain captions), `--null-prompt sks` guides against the bare tag (a `--tag_null` fine-tune), `--seed N` draws an independent replicate
│   ├── approaches/grounders/mdm.py   # `MdmGrounder`: MDM samples -> `UqSelector` clusters -> `cluster_selector` pick; grounds from the `Human` at feedback (`gen.generate_positions(…, prefix=True)`, conditioned on the last `N_PREFIX_FRAMES` executed states; `history_prefix=False` = `run_grounding.py --static-prefix` pins the feedback pose repeated, the pre-2026-10-29 condition); every cluster mean is re-anchored onto `human.q` with `anchor_q_trajectory` when `feedback.anchor_correction` (production's seam removal — raw means start ~10 cm off the trigger pose) *before* `cluster_selector` sees the menu, and the correction is `scale_trajectory(anchored chosen, magnitude)` (scaling in axis-angle and anchoring in q do not commute), so the sim user judges exactly what is tracked; candidates are recorded unscaled, so `candidates` and `correction_traj` are anchored; the steering spec is rebuilt from the approach's steering axis at every `ground` call
│   ├── approaches/steering/          # The steering axis (mdm grounder only): `NoSteering` (`steering: none`), `ClassifierGuidanceSteering` (`cg`: the persona's hidden path bounds, the `full_hidden_limit_steering` ceiling; speed limits are not compiled — `hidden_limit_ceiling` steers speed personas with `learned` over `HiddenLimitCostGen`'s hidden limit instead), `LearnedSteering` (`learned`, `approach=full`: classifier guidance from the learned costs themselves — `Approach` binds the cost learner's `learned_terms()`, the costs the planner uses, and `build_learned_steering_spec` compiles them with `torch_features.build_generated_cost`; `approach=full approach/cost_gen=immediate` is the steering-only variant with `mdm_chosen`'s learning; read at every grounding, so it follows each round and a resumed run; nothing learned = unsteered; never the persona's limits)
│   ├── approaches/grounders/nominal.py # `NominalGrounder` (`grounder: none`; nominal_language, cost_only): the nominal plan is the one candidate the persona judges, but the correction is `stop_pose(human)`, the one-frame current pose, so nothing is replayed and the round's motion is the replan under the new cost (requires a `source: nominal` cost generator)
│   ├── approaches/grounders/llm_keypoint.py # `LlmKeypointGrounder`: an LLM maps the utterance to one elbow/wrist keypoint, the nominal plan is ramped toward it (capped at `displacement_cap`) and IK'd back; the single edit runs at magnitude 1 (`rescale: true`, approach `llm_keypoint_rescaled`, plays it at the persona's chosen magnitude instead); `cluster_selector` is still called so the round records the persona's verdict, and `run_episode` stores the grounder's magnitude in the round's `choice`; with no keypoint the nominal plan is judged and the arm holds at `stop_pose`
│   ├── approaches/grounders/llm_trajectory.py # `LlmTrajectoryGrounder`: the LLM writes the correction itself, one candidate per interpretation, converted (IK or features → q) but never smoothed or repaired. Fixed modes: `output_space` positions/anatomical × `n_waypoints` (0 = every frame, 1 = agent_waypoint's single waypoint, k = up to k waypoints) over `n_frames`; `output_space: free` (agent_free_form, own `_FREE_FORM_SYSTEM_PROMPT`) lets each interpretation pick space, waypoints (≤ `MAX_FREE_WAYPOINTS`, optional `times`/`n_frames`) or frames (≤ `MAX_FREE_FRAMES`). `interpretations_NN.json` holds the payloads, each one's `forms` record and the per-call `calls` parse flags (one retry); no converted interpretation → the nominal plan is judged but the arm holds at `stop_pose`. `n_interpretations: 1` asks for one motion instead of a menu (`_ASK_SINGLE`; `grounder/llm_free_form_single.yaml`, free-form; approaches `llm_single` / `llm_single_transcript`, run with `sim_chooser=robot_top`). `history` = what the prompt carries from earlier turns: `utterances` (default), `none`, `transcript` (each earlier turn's scene, utterance, what the LLM wrote and which motion ran, kept in `_history`), `rounds` (`grounder/llm_waypoint_history.yaml`: the cost learner's rounds; `Approach` binds `rounds` to `CostGen.rounds`). `told` quotes something the person said before the session in the system prompt; the free-form prompt states the frame period (`STEP_SECONDS`)
│   ├── approaches/grounders/llm_agent.py # `UnscaffoldedLlmGrounder` (`grounder/llm_unscaffolded.yaml`, approach `llm_unscaffolded`, run with `sim_chooser=robot_top`): an LLM told only the task and that it can say something and/or execute a motion (JSON `say` / `motion`, free-form motion as in `llm_trajectory`) when the person speaks; never told to ask, infer limits or personalize. Speaking without a motion holds the arm and `persona_model` role-plays the persona (its description plus the plan vs a hidden-cost replan), up to `max_questions` per event; one conversation across goals; each event → `agent_NN.json`. No menu, cost learning or steering
│   ├── approaches/grounders/history.py # `past_interactions_text(rounds)`: an LLM grounder's "past interactions" prompt block and images from `CostRound`s — instruction, summaries (floats rounded to 3 decimals), images and per-frame feature tables of the executed motion, interrupted plan, picked correction and marked-wrong candidates (from each round's `state.pkl`); never the generated limits, interpretation or grounding
│   ├── benchmarks/oracle_viz.py      # `build_sampled_case` (clip-set scenario + violating bound + oracle replan, reproduces run i; the correction starts at `crossing_step - 1`, the last naive frame inside the bound, not at the clip's trigger — `detail.start_step`) / `build_persona_case` / `render_case`; `OracleCase` carries user, q_feedback, oracle_correction, nominal_continuation
│   ├── metrics/cost_learning/        # Cost-learning-stage metrics, every function reading an `Interaction` (`benchmarks/structs.py`: one goal attempt — task, approach, persona `user` + `context`, goal, `oracle_path`, `initial_rollout`, `trigger_step`, `rounds` tuple of `FeedbackRound` (q_feedback, nominal_plan, intent, utterance, grounding menu + chosen, persona `choice`, learn `outcome`, correction_q, continuation (through any approved stall proposals and the replans after them), retrigger_step + `retrigger_speed`, timings (`plan_seconds`, `ground_seconds`, `learn_seconds`), `proposal_rejected`, `approvals` and a `resolved` property = no re-trigger and no rejected stall proposal), `result`, `reached`, `executed`, `approvals` + `approved_spans` (stall proposals the persona approved and the `executed` frames spent following them), `stall_rejected` (the motion before feedback ended at a turned-down stall proposal, not a violation), `plan_seconds`, `trigger_speed`; `rounds_used` / `user_turns` (rounds + approvals) / `speed_complaints` (stops for a noticed speed: the first trigger and each re-trigger) / `proposal_approved` / `resolved` / `violation_count` (crossings past `trigger_threshold`: the first motion's stop unless `stall_rejected`, each round's re-trigger, and every separate stretch inside an executed correction, via `crossings`) / `motion_steps` (executed frames; time to complete when reached) / `robot_seconds` (planning + grounding + learning wall-clock) properties). `rounds.py`: `round_rows(interaction)` (one flat record per feedback round: menu coverage, chosen hidden cost, continuation violation and `continuation_over_limit_share` / `continuation_peak_excess` (`metrics/speed.py`, speed limits for a speed persona), proposal_rejected, resolved). `success.py`: `goal_row(interaction)` (one per goal: `result`, `resolved` = result in `RESOLVED_RESULTS` (`ok`, `no_violation`), `reached`, `rounds_used`, `approvals`, `user_turns`, `proposal_approved`, `violation_count`, `speed_complaints`, `motion_steps`, `duration_ratio` (executed steps over the oracle's), `robot_seconds`; capped goals carry the cap, plus executed mean/max violation and `felt_over_limit_share` / `felt_peak_excess` over `felt_segments`), `goal_table(interactions)` (goal rows as a DataFrame), `success_at_k(interactions, max_k, by)` (fraction of goals resolved within k user turns = feedback rounds + approvals, k = 0..max_k; k = 0 is zero-shot, failures never count so no failure value is needed), resolve rate is success at the cap and zero-shot rate success at k = 0; `goal_not_reached` in the goal table's `result` flags over-conservative costs). `analyze_results.py` pools every `interactions.pkl` under its roots and writes `all_goals.csv`, `all_rounds.csv`, `goal_results.csv` (result breakdown per approach; approved-proposal goals as `<result>_via_proposal` columns), `success_at_k.csv/.png`, `success_at_k_by_goal.csv` + `success_by_goal.png` (goal sequences: zero-shot and within-cap success by goal index), `grounding_vs_events.png`, `violation_vs_events.png`
│   ├── metrics/grounding/            # Grounding-stage metrics, all accepting (T,7) q or (T,3,3) arm aa: `violation.py` `correction_violation` (mean per-frame hidden-bound violation, radians), `progress.py` re-exports `simulated_users/progress.py`'s `correction_progress` (endpoint projected onto the oracle's anatomical-feature polyline: `arc_progress`, `alignment`, `per_feature`; plus `direction`, the cosine of the two net changes — the one to report, since `alignment` rests on single frame steps), `expressivity.py` `candidate_diversity` (normalized spread of arclength-resampled candidate paths in anatomical-feature space) / `candidate_position_diversity` (same in elbow+wrist position space), `score.py` `candidate_row` / `case_row` (all three on one case), `structs.py` `GroundingCase` / `GroundingResult`
│   ├── metrics/tempo.py              # Tempo of executed wrist paths: `time_to_fraction` (t90 = first frame at 90% of the sample's largest displacement — scale-free, so a smaller motion cannot pass as slower; t50), `net_vector` / D, `peak_speed` (5-frame), `rush` (mean speed over the first 5 generated steps, where the pinned prefix's catch-up shows), `sample_stats` / `condition_stats` / `case_row`, `case_bootstrap` (90% percentile CI over cases), `speed_verdict` = the pre-registered S1 tempo (t90 slow − fast ≥ 8 frames, CI > 0), S2 both words act, S3 direction kept (median cosine ≥ 0.7), S4 not merely smaller (median D ratio ≥ 0.3); `verdict_table`
│   ├── metrics/prior.py              # MDM's T2M protocol on the rebuilt HumanML3D test split (`consts.HUMANML3D_DIR`): `load_test_set` (40-199-frame motions, one whole-motion caption each), `T2MEvaluator` (T2M text/motion encoders from `consts.T2M_EVALUATOR_DIR`; cuDNN off around its GRUs — the host's LD_LIBRARY_PATH cuDNN fails torch's version check), `prior_metrics` (R@1-3, matching, FID vs real motions, diversity, multimodality, seated fraction, walking root travel), `render_showcase`. Absolute numbers read ~0.05 R@1 under published ones for GT and models alike (re-uploaded evaluator weights); compare against the ground-truth row
│   ├── generate_task_starts.py       # Thin CLI over `benchmarks/task_starts.py::generate_task_starts`: per persona, sample start poses (`sample_arm_q`) for a care-task config's first goal region (bound to each start) and keep up to `--per-persona` that are comfortable, cost nothing under the task's base costs (`infeasible_start`), trigger feedback on the base-cost rollout (`first_complaint`, so a speed persona's start must be noticed as too fast; stall stop as in `run_episode`) and whose oracle (+ `HiddenSpeedTerm` for a speed persona) still reaches the goal; `--sampled-bounds N` swaps the personas for N generated users (one start each: `sampled_bounds.sample_bound` fits a bound the base-cost rollout crosses after comfortable history, with `goal_pose=None` — no goal witness, the oracle's region reach decides — and `clip_window=True` for rollouts shorter than the window; the user is serialized in its row); every attempt + rejection reason in `<out-dir>/starts.json`
│   ├── benchmarks/task_starts.py     # `generate_task_starts` + `TaskStartsBenchmark` (`conf/benchmark/task_starts.yaml`, key `starts_dir`): one `InteractionTask` per kept start (`start_q`; a generated user's row also sets `user` via `scenarios.user_from_dict`), goal = the run config's first `cartesian.goals` region, so pair it with the generating `mpc_config`
│   ├── conf/mpc_task_learning.yaml   # The care-task learning stack (`mpc_procedural.yaml`'s feedback/uq, corrections, simulated_user, llm_cost sections; no geometry)
│   ├── conf/care_tasks/<task>.yaml        # bathing, transfer, dressing_first_sleeve, dressing_second_sleeve, pressure_sore_relief, elbow_extension (the speed evaluation's task for the spasticity persona): `base: [conf/mpc_task_learning.yaml, planners/mpc/configs/<task>.yaml]`, the `mpc_config` every care-task run and start generation takes
│   ├── conf/exp1_care_tasks/<task>.yaml   # Experiment 1 pair construction: `base: [conf/care_tasks/<task>.yaml]` plus `mppi_temperature: 0.3`, `max_angle_delta: 0.005` (the five care tasks under MPPI averaging; `generate_ambiguous_pairs.py`'s default `--config-dir`)
│   ├── speed_test.py                 # Entry point: the pre-registered speed test (`outputs/speed_replay/PROTOCOL.md`): on a templated clip set's sampled cases (`build_sampled_case`, the executed history as the pinned prefix, the run's first caption as the request; histories cached by `--case-cache`), three conditions per case — unmarked, slow and fast = the utterance with each of four phrases (`PHRASES[development|heldout]`, adverbs appended, idioms prepended) — 32 seed-locked samples per prompt, 50 frames, deployed inference settings, re-anchored (`anchor_q_trajectory`), spine3-relative wrists; `metrics/tempo.py` measures and judges; writes per-case samples.npz (reused on rerun), cases.csv, summary.json
│   ├── speed_probe.py                # Entry point: seed-locked MDM samples for several prompts from one `--mpc_config` person (`--history` steps it through a `(T, 7)` arm-state array and conditions on that history, as the planner does); prints each prompt's peak 5-frame wrist speed and frames-to-half-displacement (`wrist_pace`), and with `--video_dir` renders sample `--video_sample` of each prompt via `ArmVisualizer.render_rollout_video` at 20 fps
│   └── visualize_oracle.py           # Thin CLI over `benchmarks/oracle_viz.py` (see Section 11)
├── src/uncertain_feedback/
│   ├── consts.py                     # Project-wide paths (MDM_ROOT, weights)
│   ├── planners/
│   │   ├── run.py                    # Single-run CLI + repeated-correction callbacks/artifacts; `_select_preview_rollout` picks the offline rollout that previews the run by capability (constraints > robot_actions > human), so a constrained run is never previewed unconstrained — plain human-action, constrained, and robot-action stand-ins, the last two against `RobotPlanPreviewEnv`
│   │   ├── correction_session.py     # Edge-triggered repeated correction session state machine; `CorrectionTrigger.evaluate(step, violation, stalled, too_fast)` counts `too_fast` (`moved_too_fast(user, human, threshold)`: `first_complaint` on the current frame, the executed history filling the speed window) as discomfort like a violation over the threshold; `complains(user)` (limits, path or speed, and words) sets `automatic`, also for the demo runner's `Trajectory.advance`, whose `_set_trigger` uses `first_complaint`; it pauses with reason `stalled` when `ArmMPC.goal_stalled`, after `CorrectionSession.approve_stall_proposal(step, human)` (run.py: operator `OperatorPause.confirm` or the simulated persona) declines the proposed path
│   │   ├── interactive.py           # OperatorPause: stdin watcher for --interactive live runs
│   │   └── mpc/
│   │       ├── __init__.py           # Public exports
│   │       ├── config.py             # YAML → MpcRunConfig dataclass
│   │       ├── kinematics.py         # SmplLeftArmFK, SMPL topology constants (SMPL_JOINT_NAMES_22 canonical joint-name table, SHOULDER/ELBOW/WRIST_CHAIN_IDX positions within the left-arm chain); `SmplLeftArmFK(collar_aa=)`; `delta_q(q, q_next)` (the action delta `_compose_q` maps `q` to `q_next` with); free `anchor_q_trajectory(q, current_q)` re-anchors a generated correction onto the current q (drops the pinned frame 0, shifts the rest in q space) to kill the frame-0 seam
│   │       ├── arm_features.py        # Canonical q conversion + shared anatomical arm features (+ `arm_q_from_features` inverse); `STEP_SECONDS` = 0.05, the declared length of one planner step (= one MDM frame; the planner has no clock of its own), `SPEED_FEATURE_NAMES` and `arm_motion_series(trajectory, context, dt)`: pose features at frames 1..T-1 plus, over the step into each, `wrist_speed` / `elbow_speed` (m/s, torso frame, vectorized FK) and the signed `<feature>_rate` of each pose feature (rad/s)
│   │       ├── human.py               # `Human`: the person the robot moves — immutable body (fitted `SmplLeftArmFK`, spine3 frame, decoded `posture`, the pose's `hml_pose`) plus executed arm `history` (`q` = last frame). `Human(pose=, arm=)` decodes a pose file without MDM (`decode_hml_pose`); `step(frames)` / `rewind(frame)` / `reset_human_with_q(q)` return new Humans; properties return copies of byte-backed arrays. Geometry takes an explicit q: `fk_positions_from_q` ↔ `ik_q_from_positions` (arm-chain positions, bone directions only), `wrist_from_q` ↔ `q_from_wrist`, `features_from_q` ↔ `q_from_features`, `arm_aa_from_q` ↔ `q_from_arm_aa`; `measured(fk, spine3_pos, spine3_aa, posture, q)` is the person as an env measured them. Replaces the old `MpcCostContext` and `PlanningRig`: costs, simulated users, goal regions and every planner module take a `Human`; entry points build `Human(pose=cfg.pose, arm=cfg.arm)` from the run config
│   │       ├── costs/                # Planner cost package (public surface: mpc.costs)
│   │       │   ├── __init__.py       # Re-exports the planner-side cost API
│   │       │   ├── base.py           # Cost terms + registry + preference learning
│   │       │   └── generated.py      # Compiled-cost runtime: context, compile/exec, response parsing
│   │       ├── rollout.py            # Headless rollout primitives on `Human`s: run_planning_loop(mpc, n_steps) → `LoopResult.human` (history includes the start), rollout_reference_trajectory / rollout_to_goal (take a Human, return it moved along the rollout — `.history` is the rollout alone, starting at `human.q`; `rollout_to_goal(stop_on_stall=True)` / `run_planning_loop(stop_on_stall=True)` end when the goal phase stalls, `rollout_to_goal(warm_start=)` centers the first solve on given action deltas (`ArmMPC.warm_start`) so a replan continues a motion under way, `propose_unblocked_path` → `StallProposal` (the stall proposal: leaves out the smallest set of generated terms whose removal lets an attempt — stopped at its own stall — reach the goal, singles, then pairs, then all of them, ranked within a size by how much each cost charges a 5-step look-ahead without the learned costs (`_EDGE_LOOKAHEAD`), newer first on ties; `dropped`, `reached_goal`), assemble_full_correction_traj (human.history → correction → continuation; the demo runner's display path only, no longer the cost generator's target), make_cost_eval_rollout, goal_reach, wrist_goal_distances (per-frame spine3-relative wrist distance to a goal, q or axis-angle states)
│   │       ├── mpc.py                # ArmMPC — the one planner class, composed from the module slots below
│   │       ├── action_spaces/        # ActionSpace ABC + RolloutBatch/StageCost contract
│   │       │   ├── base.py           # ABC: rollouts/shape_costs/command/execute/hold
│   │       │   ├── human_action_space.py  # HumanArmActions (Gaussian deltas composed on SO(3))
│   │       │   └── robot_action_space.py  # RobotJointActions + RobotActionsConfig (robot joint deltas projected back through the grasp)
│   │       ├── goal_spaces/          # GoalSpace ABC; regions.py: GoalRegion + Point/Box/ForearmBox/Sphere/Feature/DisplacementRegion
│   │       │   ├── base.py           # ABC: stage_cost/reached/progress
│   │       │   └── cartesian_goal_space.py  # CartesianGoalSpace + CartesianConfig (spine3-relative wrist goals)
│   │       ├── constraints/          # FeasibilityConstraint ABC + CONSTRAINT_BUILDERS registry
│   │       │   ├── base.py           # ABC: rollout_feasible/screen_frames/step_reachable
│   │       │   └── robot_ik_feasibility_constraint.py  # RobotIkConstraint + RobotIkConfig (continuation-IK gate + playback screens)
│   │       ├── feedback/             # FeedbackMethod ABC
│   │       │   ├── base.py           # ABC: playback state machine contract
│   │       │   └── mdm.py            # MdmFeedback + FeedbackConfig (rate-limited MDM playback, stall-skip when constrained)
│   │       └── configs/              # Example YAML config files; bathing.yaml (seated underarm access), transfer.yaml (seated chair transfer), transfer_bed.yaml (supine bed transfer; not for MDM evaluation — MDM's direction words were trained sitting), pressure_sore_relief.yaml (seated: move the elbow ≥0.10 m from its start, `displacement` goal), plus seated dressing_first_sleeve.yaml, dressing_second_sleeve.yaml, bp_access.yaml, edema_elevation.yaml, wheelchair_armrest.yaml (task-motivated wrist/forearm boxes on the seated pose); elbow_extension.yaml (seated passive range of motion: a `features` goal, `elbow_flexion` ≤ 20°); transfer goals use broad height/lateral forearm/wrist boxes with shallow depth (0.06–0.18 m; seated Z, supine Y), without a required midline crossing or elbow sub-box
│   │           ├── mdm.yaml
│   │           ├── mdm_learn.yaml
│   │           ├── mdm_llm.yaml
│   │           ├── mdm_llm_turns.yaml  # backend: turns (multi-turn scored selection)
│   │           ├── mdm_llm_agent.yaml  # backend: agent (codex CLI)
│   │           ├── mdm_llm_transfer.yaml  # persona + transfer goals (demo-runner config; transfer goals await the evaluation/ rewrite)
│   │           ├── mdm_llm_multiround.yaml # pose-dependent multi-round goal sequence
│   │           ├── mdm_llm_real.yaml  # full method on env: real, for --interactive live corrections
│   │           ├── mdm_ik_gated_real.yaml  # full method on env: real with every robot-facing step IK-screened + compliant_joint
│   │           ├── plain.yaml
│   │           ├── plain_sim.yaml  # same, with env: sim_robot_visual
│   │           ├── plain_mannequin.yaml  # same, with env: sim_mannequin (physics; more steps)
│   │           ├── plain_mannequin_kinova.yaml  # same, with robot: kinova_gen3
│   │           ├── plain_mannequin_kinova_mirror.yaml  # same, mirroring the sim robot onto the real Gen3 (real_mirror_host)
│   │           ├── plain_real.yaml  # env: real (OptiTrack-measured human arm + real Gen3)
│   │           ├── robot_real.yaml  # robot-action sampler on env: real
│   │           ├── ik_gated_real.yaml  # robot_ik-constrained goal-seeking on env: real
│   │           ├── ik_gated_replay.yaml  # the IK-gated planner on env: real driven from a saved RealRecording — no hardware, display, or network
│   │           ├── robot_mannequin_kinova.yaml  # robot-action sampler rehearsal on sim_mannequin
│   │           └── mdm_robot_real.yaml  # full method with the robot-action sampler on env: real
│   ├── cost_generation/              # Stage: correction context → executable cost code
│   │   ├── __init__.py               # Stage façade
│   │   ├── generate.py               # generate_cost_for_correction: the stage entry point + CostGenerationResult (used by planners/run.py, the demo runner and the evaluation cost-gen approaches; optional reference_traj override, e.g. run.py's interrupted correction)
│   │   ├── base.py                   # CostGenerator base + create_cost_generator factory + artifact_run_dir
│   │   ├── llm_costs.py              # backend: llm (interpret→ground→author, single pass)
│   │   ├── turns_costs.py            # backend: turns (fixed interpret, ground+author refinement)
│   │   ├── direct_costs.py           # backend: direct (one unstaged call, same inputs)
│   │   ├── agent_costs.py            # backend: agent (codex CLI, or the claude CLI when `agent_cmd` starts with `claude`: only the login's `claudeAiOauth` is staged into the sandbox's `CLAUDE_CONFIG_DIR` and a refreshed one is written back, web tools are disallowed unless `_codex_web_search`) + the Bubblewrap staging, or a Landlock allowlist where bwrap cannot create namespaces (`_bwrap_usable`; the task's sandbox paths are rewritten to the real ones; `TMPPREFIX` points zsh's heredocs at the scratch dir)
│   │   ├── landlock.py               # Stdlib-only Landlock launcher run as a script: confines a command to `--ro`/`--rw` paths (`/proc` unreachable) before exec — the agent sandbox on hosts with `apparmor_restrict_unprivileged_userns`
│   │   ├── combine_costs.py          # CostRound history + unified replacement-cost agent; `CostRound.retired` + `stall_retired_note` mark a round whose cost was deleted mid-run for blocking the goal (kept for consolidation)
│   │   ├── summaries.py              # Prompt summaries JSON + overlay image rendering
│   │   ├── corpus.py                 # TrajectoryCorpus: per-session on-disk log of executed trajectories (npy + per-frame feature csv + manifest.json)
│   │   └── prompts/                  # Staged prompt text files
│   │       ├── __init__.py           # staged prompt builders + image placeholder substitution
│   │       ├── runtime_api.txt       # Shared technical contract
│   │       ├── output_contract.txt   # Shared output rules
│   │       └── stages/               # interpret.txt, ground.txt, author.txt, refine.txt, combine.txt; interpret_language.txt + ground_language.txt = the `language_only` variants (`generate_cost_for_correction(language_only=True)`: correction_traj is the INTERRUPTED plan -> `reference`, recent history fills the correction slot, no `mdm_traj` summary, one `interrupted_plan_img`; ranking then requires the plan to cost more than the accepted history)
│   ├── evaluation_mechanism/         # How the method scores its own generated costs (LLM-facing)
│   │   ├── __init__.py               # Façade
│   │   ├── eval_state.py             # EvalState/EvalMpcConfig (picklable rollout state for agent backend)
│   │   ├── scoring.py                # CostRanking, rank/evaluate/goal-reach, evaluate_and_render
│   │   └── render_cost_comparison.py # CLI the agent backend runs to render rollout-vs-correction overlay
│   ├── motion_generators/
│   │   ├── __init__.py               # MOTION_GENERATOR_BUILDERS registry + make_motion_generator (name, model_path, seed, lock_seed, guidance_param)
│   │   ├── base.py                   # MotionGenerator ABC (shared backend interface)
│   │   ├── steering.py               # Diffusion steering: SteeringConfig/Spec/Event, build_steering_spec (shared bounds→spec guard chain; takes no persona), particle resampler, classifier-guidance cond_fn, conflict diagnostic, `sample_peaks` + `prune_violating` (post-sampling prune of every sample crossing what it was steered toward, exact IK features; torch-free — imported at config-parse time)
│   │   └── mdm/
│   │       ├── transfer_seated_pose.pt # Seated start for transfer and the seated care configs; right arm folded, left arm lowered (normalized HML263)
│   │       ├── transfer_bed_pose.pt    # Supine transfer start; extended legs and same arm setup (normalized HML263)
│   │       ├── mdm_api.py            # MdmMotionGenerator: text → arm trajectory
│   │       ├── torch_features.py     # Differentiable arm features + bound cost read off x̂0 (the steering signal, from hidden or learned bounds; imports torch at module scope, so consumers import it lazily); `motion_features(spine3, shoulder, elbow, wrist, dt)` is the torch mirror of `arm_motion_series` (pose features + `wrist_speed` / `elbow_speed` relative to spine3 + signed rates of the four position-readable pose features), and `features_from_hml` keeps the last pinned prefix frame as the reference for the first free frame's speed
│   │       ├── hml_smpl_conversion.py  # HML263 ↔ SMPL pose conversions; `load_hml_pose` / `decode_hml_pose` decode a pose file with only the HumanML3D Mean/Std (`HML_STATS_DIR`), bit-identical to `MdmMotionGenerator.decode_pose` without loading the model
│   │       ├── mdm_parser_util.py    # CLI arg parser helpers for MDM scripts
│   │       ├── sample_leftarm.py     # Standalone left-arm generation script; `--n_prefix N` (default 1) sets the pinned prefix and `--raw_weights` forces non-EMA weights (`--use_ema` is a `model` group flag restored from the checkpoint's args.json, so it cannot be turned off otherwise)
│   │       ├── train_leftarm.py      # Fine-tuning script for left arm; `--correction_fraction F` re-draws a `dataset_replay_mix` dataset (ids C…/H…) so F of every batch is correction clips (WeightedRandomSampler over `train_mdm`'s loader); `--distill_weight W` (on such a dataset) adds W × the masked L2 between the model's output and a frozen copy of the starting checkpoint's on the correction clips only (told apart by their C… ids, which a patched `Text2MotionDatasetV2.__getitem__` hands on as `y["db_key"]`), the copy unconditioned exactly where MDM's caption dropout dropped the clip's text (a patched `MDM.mask_cond` records which; patches `GaussianDiffusion.training_losses`); `--distill_without_dropout` turns the trained model's dropout layers off so the term has no dropout floor; `--clean_prefix K` / `--prefix_noise N` (2026-11-14) keep the executed-history prefix of C…/R… clips clean (noised to at most step N) in the training input and out of the loss and crop them from frame 0 (`clean_prefix.py`; installed before the distillation patch, whose teacher then sees the same input and frames); `--humanml_root DIR` trains on a mix directly, with a per-mix loader cache under `DIR/mdm_cache` (`--humanml_cache` puts it elsewhere), instead of the `dataset/HumanML3D` swap; `--unfreeze_clip_layers N` / `--clip_lr_scale S` train CLIP's top N text blocks at S × lr and write them into every checkpoint (§14); every flag is written into the run's `args.json`, where `mdm_api` reads `clean_prefix` / `prefix_noise`
│   │       ├── clean_prefix.py       # Clean-prefix contract, pure torch: `splice_prefix`, `loss_mask_without_prefix`, `noised_prefix` / `present_prefix` (the prefix at step min(t, cap)), `CropFromStart`; used by `train_leftarm.py --clean_prefix` and by `MdmMotionGenerator._sample_hml` before every model call for checkpoints whose args.json says so (see "Clean-prefix conditioning")
│   │       ├── finetune_standing.sh  # Swap dataset/HumanML3D -> dataset/<name>, fine-tune with the customv3_fixed recipe, restore on exit
│   │       ├── create_tpose.py       # T-pose demo pose generator
│   │       ├── make_initial_pose.py  # Build an HML pose from a body config
│   │       ├── visualize_sitting_pose.py
│   │       └── motion-diffusion-model/   # Git submodule (GuyTevet/MDM)
│   ├── envs/
│   │   ├── __init__.py               # ENV_BUILDERS registry + make_env
│   │   ├── base.py                   # ExecutionEnv ABC (execute/hold; show_goal displays the goal config for envs that can draw it; preview(plan) rolls the plan out before any of it executes — plan(on_step) streams each step through the env's on_step callback as its solve finishes so the env draws the rollout live while it is planned — and returns False to abort the run, the plan passed as a lazy callable so only envs that show it pay for the rollout; measure(human) attaches the run's person and returns the Human to plan on — default: the person as configured, overridden by envs that measure the person (real: measured arm, torso anchor and segment lengths); abstract visualize/save_video; robot-action interface for the robot-action planners — robot_fk/current_robot_q/robot_joint_limits/robot_max_joint_delta/current_grasp/execute_robot, NotImplementedError by default, plus two IK entry points that differ on purpose: solve_robot_ik_exact_batch (execution: continuation, then enumerate every branch and take the nearest reachable) and track_robot_ik_batch (feasibility gating: continuation only — an off-branch solution is exact but unreachable within a step, and enumerating to find it is serial and dominates the solve), implemented by sim_mannequin and real: execute_robot takes a (7,) robot joint target directly (no grasp FK, no IK; delta capped by uniform scaling so a saturating joint slows the motion instead of bending its direction) and returns the achieved *human* q)
│   │   ├── kinematic.py              # KinematicEnv (pass-through; matplotlib visualize/save_video)
│   │   ├── grasp.py                  # grasp_pose_fk: human q → *nominal* gripper grasp pose on the forearm (sim envs); forearm_frame_fk + MeasuredGrasp: gripper-on-forearm transform measured from an ee pose + forearm pose, rigid over one step and re-measured each step by the real env
│   │   ├── human_mesh.py             # HumanMeshBody: posed SMPL body mesh as a pybullet visual body (remove+recreate per pose — no vertex-update API); shared by sim_robot_visual (offscreen) and real (live GUI); `arm_only` draws just the left arm, for the translucent green goal ghost drawn over the person. `ArmSkeletonBody`: the planner's own 5-joint arm chain as bones + joint balls (real geometry, not debug lines, so it survives into `getCameraImage` screenshots and videos; bones built once at their rigid lengths, then only repositioned, so it can refresh every step while the mesh cannot). `BODY_XRAY_COLOR` is the translucent person the real env draws when the chain is inside them
│   │   ├── sim_robot_visual.py       # SimRobotVisualEnv (no physics: kinematic human rendered as posed SMPL mesh + Panda posed via PyBullet IK)
│   │   ├── sim_mannequin.py          # SimMannequinEnv (physics proxy: robot drags passive 4-DOF mannequin arm via fixed constraint; achieved q read back from link positions; robot: panda (vendored) or kinova_gen3 (URDF from ~/kortex_description); optional real_mirror_host forwards achieved robot q to the real Gen3)
│   │   ├── real_mirror.py            # RealArmMirror: streams sim robot joint configs to the real Kinova Gen3 over ZMQ (emprise-gen3-controller); start(): close gripper → zero → slow streamed ramp to grasp config → confirmed gripper open → 1 kHz joint position mode; start_from_grasp(): position mode only, nothing moved (real env, grasp already taken)
│   │   ├── real.py                   # RealEnv (env: real — human arm measured from OptiTrack rigid bodies via mocap/, including the run's start configuration, the torso anchor, placed on the measured collar, and the skeleton's arm segment lengths (fk.scaled from the calibration frame's marker distances), all returned by measure(human) as the Human the run plans on; grasp *measured* from the real ee pose + forearm frame (MeasuredGrasp, rigid) and re-measured every step since the real grasp shifts, never taken or assumed — which absorbs the FK-vs-real bias and so lets `_drive` command an absolute gripper pose; the measured transform is trusted as-is (no on-forearm sanity check, so a bad registration, a slipped grasp, or a mirror arm that never grasped will not halt the run); IK (`_solve_ik`) is analytical, via `ssik`'s prebuilt Gen3 artifact (`ssik.prebuilt.gen3_ik`, baked geometry verified identical to the kortex URDF; solves `end_effector_link` in `base_link`, so targets are moved out of the pybullet world and off `tool_frame` by `_ee_target_in_base`): it first asks for the Newton continuation from the arm's current configuration (`_ik_solutions(track=True)` → `solve(q_seed=..., max_solutions=1)`, ~0.3 ms, and it rejects its own step if it lands on a different branch), and only if that misses the controller's padded box does it enumerate every analytical branch and take the nearest one that fits. Continuation comes first because the arm is redundant — a pose has a whole self-motion manifold of exact solutions, and picking whichever scores best moved the solution up to 1.5 rad in a step against `robot_max_joint_delta`. Only when *no* branch fits the box does anything numerical run (`_nearest_infeasible_ik`): a bounded least-squares with position-priority weighting (`_IK_ORIENTATION_WEIGHT_M_PER_RAD`), so the gripper stays on the forearm and the wrist attitude carries the miss. Its residual uses `gen3_ik.fk`, not pybullet's — pybullet holds link state in single precision, so differencing it over the optimiser's ~1e-8 step yields a Jacobian that is mostly rounding; `preview(plan)` draws each planned step in the live view as its solve finishes, against the measured geometry, and aborts the run unless the operator approves, before any command reaches the arm — and prints the grasp error over the plan (`_grasp_error` per step, summarised by `_print_grasp_error`: position/attitude between the commanded grasp pose and the pose actually reached, mean/max/worst step), which catches both an unreachable stretch and a plan that outruns `robot_max_joint_delta`; robot commanded through RealArmMirror; PyBullet DIRECT for IK only, no physics — or GUI with `live_view`, drawing the measured person as a translucent SMPL mesh (rate-limited by `live_view_fps`, shaped to the measured arm via `SmplMeshCache(arm_lengths=...)`) with the planner's own 5-joint arm chain (`ArmSkeletonBody`, refreshed every step) inside it, beside the robot's URDF meshes, plus a translucent green goal-pose arm via `show_goal`; `save_scene_video(human_q, robot_q, path)` renders that same scene offscreen (DIRECT, no display) for a headless rollout — mesh + robot at the measured base + goal ghost, framed on the collar/base midpoint so the whole robot is in shot, which a stick-figure joint plot cannot show; closing the window mid-run does not end the process — `_ensure_backend` (called at each step entry point) detects the dead client, reconnects DIRECT, reloads the robot at the registered base, restores its joint state from the `_set_joints` shadow copy, and the run continues headless)
│   │   ├── real_recording.py         # RealRecording: a window of both channels `env: real` senses (every streamed OptiTrack rigid body + the Gen3's full measured state per frame), saved as one .npz with a json metadata blob; ReplayReceiver / ReplayMirror are drop-in stand-ins for NatNetReceiver / RealArmMirror so `RealEnv(recording=...)` runs the whole pipeline — registration, measured segment lengths, measured base, measured grasp, analytical IK, feasibility gate — off the file with no hardware, display, or network. ReplayReceiver advances one frame per `latest()` (not wall-clock: an MPC step outlasts many mocap frames, and per-read stepping makes a replay reproducible) and holds the last frame; ReplayMirror is an ideal tracker seeded at the recorded joints. What replay does *not* reproduce: the person is playback and does not react, so `execute` returns the recorded configuration and the human side of the loop does not advance — a progressing offline rollout comes from RobotPlanPreviewEnv instead. Relative paths resolve from the repo root, since loading MDM chdirs the process
│   │   ├── record_real.py            # CLI: snapshot the live lab to a recording (passive — nothing commanded, no mode switch, gripper untouched); --require-bodies blocks until those streaming ids are tracked so the window does not open on a dropout
│   │   ├── robot_fk.py               # RobotChainFK: batched analytic ee-chain FK, extracted once from a loaded pybullet body (base→ee ancestry, vectorized numpy), so a robot-action MPC can roll out thousands of joint samples per step without pybullet
│   │   ├── robot_preview.py          # RobotPlanPreviewEnv: kinematic stand-in snapshotting the real env's robot chain/grasp/joints/limits/step cap so preview_planned_trajectory can roll out the actual planner offline; serves both action spaces — execute_robot for robot-action planners, execute for human-action ones (grasp pose → the env's own exact IK from the previewed robot's previous configuration → rate cap → joint box; the arm tracks exactly), and delegates exact IK back to the source env so a reachability-gated planner is previewed against the solver and padded box that will run it; records the planned robot joint trajectory for the preview animation
│   │   ├── zero_kinova.py            # CLI: zero the real Gen3's joints via the ZMQ server (RealArmMirror.zero)
│   │   ├── assets/panda/             # Franka Panda URDF + meshes (vendored from empriselab/limb-manipulation)
│   │   └── assets/human/             # Mannequin URDFs + meshes: articulated 4-DOF left arm, plus torso/head, right arm, legs as visual context (vendored from empriselab/limb-manipulation)
│   ├── mocap/
│   │   ├── natnet.py                 # Minimal NatNet 3+/4 client: multicast receiver thread + rigid-body frame decoder (no PyPI dep); MocapStaleError, require_fresh
│   │   ├── registration.py           # ArmRegistration: mocap→pybullet rotation solved from the measured left→right collar axis, the torso's mediolateral direction (yaw-only fit, no arm assumption), so pybullet = the mocap world turned by that yaw — torso anchored on the *measured* collar (`spine3_smpl`/`translation_smpl`, frozen for the run, moves between runs) and robot on its measured base; bone directions → planner q; arm_keypoints
│   │   └── monitor.py                # CLI: verify the live stream (validity, frame rate, derived q, rollout video) with no robot involved
│   ├── uncertainty/
│   │   ├── clustering/               # Trajectory clustering methods (CLUSTERER_BUILDERS registry + make_clusterer)
│   │   │   ├── base.py               # TrajectoryClusterer (template: _positions_to_features/_to_features + _fit_predict), medoid_indices, agglomerative_labels
│   │   │   ├── xyz_clusterer.py      # XyzPositionClusterer (KMeans on end-pose features), AggloEndPoseClusterer
│   │   │   ├── path_pca_clusterer.py # PathPcaClusterer (arclength-resampled arm path + PCA, agglomerative)
│   │   │   └── t2m_clusterer.py      # T2mEmbeddingClusterer (T2M motion-encoder embeddings, agglomerative; needs downloaded evaluator weights)
│   │   └── cluster_picker.py         # Recursive matplotlib cluster picker with refine/back navigation
│   ├── simulated_users/
│   │   ├── base.py                   # SimulatedUser, HiddenBound/CoupledBound, violations, cluster choice, oracle cost term; speed: `SpeedLimit` (cap on one speed feature, optionally rising with a pose feature; `margin` = speed − cap), `SimulatedUser.speed_limits`, `speed_margins`, `noticed_speed_limit` (windowed: `SPEED_NOTICE_WINDOW` steps; `SimulatedUser.speed_notice` = `mean` [default, window mean over the cap] or `every_step` [every step of the window over it, so one jerk cannot trigger]), `HiddenSpeedTerm` (the hidden speed limits as a soft squared cost); `first_complaint(user, human, trajectory, threshold, history)` → `Complaint(step, speed)`: the one rule for when the persona objects — the earlier of a frame past the path limits by `threshold` and a noticed speed (a path complaint wins a tie), `history` (the executed motion ending at the current pose) filling the speed window and `trajectory[0]` taken as that pose
│   │   ├── attribution.py            # attribute_correction: nominal-vs-oracle-window contrast → CorrectionIntent
│   │   ├── verbalizers.py            # vague/everyday/motion_directive/joint_resolved verbalizers + VERBALIZERS registry; `verbalize_speed(limit)` + `SPEED_PHRASES` (what a persona says when moved over a speed limit)
│   │   ├── visual.py                 # PROMPT + render_pose_image (desired pose in blue over the current one in orange; the evaluation-time pair — the clip labeler now draws its own single image instead) and VisualVerbalizer: VLM speaks from those images, disk-cached
│   │   ├── clip_caption.py           # ClipCaptionVerbalizer: speaks the way the clip pipeline captions clips — same render_correction_summary window image + DRAFT_PROMPT via captioning.caption_model, one casual phrase, disk-cached; needs body_pos (bind_verbalizer threads rig.body_pos); registered as "clip_caption"
│   │   ├── chooser.py                # choose_correction: cluster+magnitude chooser over the magnitude grid. Modes: `oracle_progress` (zero hidden-bound violation at any frame, then endpoint nearest the oracle correction's end along its feature path via `progress.correction_progress`, ties by alignment; `oracle_path` must be the oracle *correction*), `intent_aligned` (cosine with the nominal-vs-oracle `CorrectionIntent`, no dead band since 2026-09-09), `progress` (legacy remaining-arc), `random`, `robot_top` (no user choice: the first candidate in the grounder's order — `UqSelector` lists MDM clusters largest first — at magnitude 1, comfortable or not; acceptability still judged as `oracle_progress`), `cost_to_go` (the config default; same acceptability as `oracle_progress`; among those whose largest motion is what the `utterance` names, going the way it says (`_stated` → `_says_so`: the named joint phrase among the joint features, or the arm/elbow direction-word axes via `verbalizers.named_axes` among that referent's xyz; failing any, those whose named components merely move the right way; failing any, all) — fewest `steps_to_goal(candidate)` — the episode passes `evaluation/benchmarks/episode.py:oracle_steps_to_goal`, the oracle planner replanning to the goal after the candidate, `inf` if unreached — ties by the `oracle_progress` key); the others fall back to the least-violating pair. `judge_request(human, intent, utterance, motion)` → `RequestVerdict(follows, follows_strict, moved_enough)`: `_says_so`'s two tests on the motion, and whether the named components change past `verbalizers.FEATURE_DEAD_BAND` (rad) / `OFFSET_DEAD_BAND` (m, offsets un-weighted) — the bound-transfer probe verdict. oracle_cluster_scores
│   │   ├── progress.py               # `correction_progress(oracle, generated, context)` -> `ProgressResult(arc_progress, alignment, direction, per_feature, ...)`: the generated endpoint projected onto the oracle's anchored anatomical-feature polyline (arclength fraction, unclamped), the cosine of the two local headings, and the cosine of the two net changes (`nan` inside `FEATURE_DEAD_BAND`); `feature_path`. Re-exported by `evaluation/metrics/grounding/progress.py`
│   │   ├── personas.py               # Clinically motivated personas (PERSONAS registry); `COMBINED_COMPONENTS` + `_combined`: personas with two single conditions' limits unchanged (stroke_synergy_spasticity, stroke_spasticity_stiff_shoulder, frozen_shoulder_gentle, painful_arc_gentle, ac_arthropathy_gentle, subacromial_ac_pain, frozen_shoulder_ac_pain)
│   │   └── viz.py                    # render_hidden_bounds: shaded forbidden regions + trajectories
│   ├── data_collection/              # One folder per data-generation method (each ends in a HumanML3D dataset dir), plus the building blocks they share. `sam-3d-body/` and `MHR/` submodules sit at this level
│   │   ├── data/                     # **Gitignored**, ~3.4 GB: the data each method generates, in a subfolder named after that method's package — `dataset_video/` (videos/, frames/ + labels.json, mdm_cache/, mdm_cache.mirrored_bak_*) and `dataset_auto_correction/` (one dir per clip set, each with its `session_*` labeling forks; `clips/` is the flagless default both `generate.py` and `label.py` use). Every entry point defaults in here via `common/paths.py`, never via `Path(__file__)` arithmetic
│   │   ├── common/                   # Shared building blocks — no dataset comes out of these
│   │   │   ├── paths.py              # DATA_ROOT / VIDEO_DATA_DIR / AUTO_CORRECTION_DATA_DIR / DEFAULT_CLIP_SET: the per-method `data/` homes, absolute (the MDM loader chdir()s into its submodule and never restores, so a relative default would move under a run). Imports only pathlib, so a path lookup never drags in the pose-estimation stack
│   │   │   ├── hml263.py             # positions → HML263 via official HumanML3D process_file
│   │   │   ├── t2m_example_frame.npy # (22,3) t2m target-skeleton frame for uniform_skeleton
│   │   │   └── dataset.py            # HumanML3D writing helpers every pipeline ends with: `write_splits` (shuffles ids into train/val/test with the ≥2-per-split top-up MDM's `len(dataset) > 1` assert needs), `write_text_file` (caption#w/POS#0.0#0.0 via spaCy), `arm_feature_mask`/`lock_body_to_frame0` (freeze every non-arm feature at frame 0, matching fixed-body inference), `copy_stats` (Mean.npy/Std.npy into the built dataset)
│   │   ├── pose_estimation/          # Shared: images → MHR/SMPL joint positions (the SAM 3D Body stack). Not a dataset on its own — the video pipeline calls it
│   │   │   ├── pose_estimator.py     # MHR human pose estimation wrapper (spawns the worker in the sam_3d_body conda env)
│   │   │   ├── mhr_to_hml263_pipeline.py # MHR → HML263 feature pipeline
│   │   │   ├── _inference_worker.py  # SMPL inference worker (detectron2 / SAM)
│   │   │   ├── _inference_worker_conversion.py
│   │   │   ├── run_demo.py           # End-to-end demo runner (reads this folder's smpl_out.npz → comparison.png)
│   │   │   ├── show_conversion.py    # Visualization for SMPL→HML conversion
│   │   │   └── example.py            # Minimal pipeline-usage example (frames → positions → plot)
│   │   ├── dataset_video/            # Pipeline: recorded video → frames → hand-captioned segments → dataset
│   │   │   ├── video_to_frames.py    # One video → frames
│   │   │   ├── extract_all_frames.py # Every video in a directory → frames
│   │   │   ├── labeler.py            # Browser-based text labeling UI (Flask)
│   │   │   ├── build_dataset.py      # Build HumanML3D dataset from video/labels; caches `(N, 22, 3)` positions per segment under `data/mdm_cache/` (`_CACHE_VERSION` invalidates)
│   │   │   └── build_speed_dataset.py # Derivative of the same pipeline: speed variants re-read from that mdm_cache and retimed (fast/normal/slow + above-shoulder-slow; `--caption_style adverb|vivid|none`, `none` = speed-free captions for scalar-channel runs)
│   │   ├── dataset_auto_correction/  # Pipeline: sampled MPC reaches → oracle corrections → hand or VLM captions → dataset (the whole method, stages (a)–(b), in one folder)
│   │   │   ├── clips.py              # CorrectionClipConfig / sample_arm_q (draw a start arm / a goal from START_FEATURE_RANGES on the person's clavicle; a goal is `human.wrist_from_q` of a draw) / sample_violating_bound / assemble_clip / ClipSource (one run at a time, seeded on (seed,index); `sample_scenario` draws that run's start, goal and naive rollout) / clip_source_from_dir (rebuild the rollout context from the manifest's config — `ClipSource.human` is `Human(pose=cfg.pose, arm=cfg.arm)`, no MDM — what the labeling UI generates with) / new_session_dir (fork a per-launch labeling session off a clip set: empty manifest, timestamp as seed) / generate_correction_clips (refuses to overwrite an existing clip set): samples a reach, then a hidden bound its naive rollout crosses at a directly sampled step (violation guaranteed), replans from the induced trigger under the oracle cost, then cuts a clip out of the run's one continuous motion. `motion_frames` builds that motion (naive approach + whole oracle rollout), `assemble_clip(motion, anchor, window, n_prefix)` cuts at any anchor (`clip_bounds` clamps to MIN_WINDOW/MAX_WINDOW), `ClipSource.cut` rewrites clip.npy + features + derived manifest fields — the shared path for the sampled default and a UI drag — and `human.fk_positions_from_q` gives the browser previewer its arm-chain positions, so no video is ever written. No geometry.npz / base_pose.npy / manifest clavicle any more
│   │   │   ├── generate.py           # Entry point: stage (a), N sampled reaches → oracle-corrected, hand-labelable clips. Writes to `data/dataset_auto_correction/clips` unless `--out_dir` says otherwise. `--n_runs` defaults to **0** (bootstrap only: an empty manifest — the labeling UI plans runs on demand; no MDM load); pass `--n_runs N` to batch a set up front
│   │   │   ├── label.py              # Flask captioning UI for a clip set (default port 6768): forks a `session_<timestamp>/` per launch via `new_session_dir` (`--resume` labels into --clips_dir itself); per card, three canvas projections (Front XY / Side ZY / Top XZ; `VIEW_FLIP` mirrors the last two horizontally so the camera is on the person's left and above rather than on their right and under the floor — otherwise the moving left arm reads as the right one, and the same flip is applied in `render_correction_summary`) animating the whole naive→correction motion via `motion_frames`, the sampled bound, a **draggable clip window** (POST /clip re-cuts via `ClipSource.cut`, no replan), a **list of caption rows** (`+ caption` / `✕`, POST /caption writes the run's `captions` list on blur — every row sent each time, blanks dropped), and a **Draft caption** button (POST /suggest → `ArmVisualizer.render_correction_summary` — ONE image: posed SMPL body at the window start, its left arm again in blue at the window end, wrist and elbow traces — + `llm_cost.model`, needs OPENAI_API_KEY) that appends `n` drafts (1-5) parsed from ONE completion (all of it in `captioning.py`) under an **editable prompt** (POST /prompt → the manifest's session-level `caption_prompt`, defaulting to `captioning.DRAFT_PROMPT`, which describes that one image — NOT `simulated_users.visual.PROMPT`, whose wording is for the verbalizer's image pair). Reads the manifest (and the config it names, for the person) plus the per-run naive.npy/clip.npy/continuation.npy — no video, no MDM env, no GPU
│   │   │   ├── captioning.py         # The VLM draft path, shared by `label.py`'s Draft caption button and `autolabel.py` so hand- and auto-labeled sets are drawn identically: `DRAFT_PROMPT` (stock, describes the ONE window image — not `simulated_users.visual.PROMPT`) / `DRAFT_N_INSTRUCTION` (n lines from one completion, varying expression and level of abstraction) / `draft_lines` (strips list markers and quotes) / `caption_prompt_from` (a set's or session's saved `caption_prompt`, else stock) / `caption_model` / `render_window` (the run's *currently cut* window → `ArmVisualizer.render_correction_summary` → `<run>/suggest.png`) / `draft_captions` / `autolabel_clip_set` (whole set, mesh+model+source built once, manifest rewritten after each run). No MDM env, no GPU — just OPENAI_API_KEY and `llm_cost.model`
│   │   │   ├── motion_facts.py       # What a clip's described window actually DOES, and which words may claim it — shared by both ends of the caption pipeline so a line the captioner accepted is not dropped later for another reason. `motion_facts(clip, context, n_prefix)` → frozen `MotionFacts` (wrist Δx/Δy/Δz, elbow Δx/Δy/Δz in m, elbow-flexion Δ in rad, from frame `n_prefix - 1` to the last frame; FK via `fk_batch` + `arm_feature_series`, no duplicated kinematics); `.text` is the natural-language facts string ("wrist: 6 cm down, 11 cm to the person's left (outward…), ~0 forward/back; … elbow bends 15 degrees more") with a 2 cm / 0.05 rad dead band → "~0"/"unchanged"; `.signs()` is +1/-1/0 per quantity. `AXES` is the word→(quantity, sign) table — hand up/down, hand out-left/in-right, hand forward/back, elbow up/down, elbow out/in, elbow forward/back, bend/straighten — where each direction word is attributed to the body part named LAST before it (clause-safe: "move my hand toward my right and my elbow forward" is hand-inward + elbow-forward); `asserted(caption)` returns every axis a line claims, `caption_conflicts(caption, facts)` the ones the measurement contradicts (a dead-band axis has sign 0, so ANY direction on it conflicts). Idiom guards: "left/right <body noun>" is a landmark not a direction, "out in front" is depth, "straighten out" is flexion, "back up/down/in/out" and "my back" are not depth, and tempo idioms ("speed up", "hurry up", "pick up the pace", "slow down") are not up/down
│   │   │   ├── templated_captions.py # Caption text written straight from a clip's own `motion_facts`, the alternative to the VLM captioner used by `build_dataset.py --templated_captions`. `templated_captions(facts)` returns, for one motion: the `_TEMPLATES` imperative of every axis outside the dead band in both grammatical persons ("Lower my hand." / "Lower your hand."), ONE two-clause line joining the two axes that move most ("Move my hand down and straighten my elbow."), and two synonym paraphrases of the axis that moves most ("Bring my hand down.", "Drop my hand lower."), also in both persons — ~13 lines per motion, ≤10 words each, single-axis except the join, which is the shape a bag-of-words CLIP encoder can weigh (the VLM captioner's lines are 10-14 words over ~2 axes). Axes are ranked by travel in DEAD-BAND UNITS (`_scaled`) so metres and radians compare; `elbow_dz` has no template so it never contributes a line nor is dominant; a motion whose every axis is dead-band names its largest anyway, since a motion with no text is not trainable. Direction words come from `motion_facts.AXES`, and because that table attributes a word to the part named LAST before it, the two-clause `clause` forms put the part first ("move my hand down", not "lower my hand") and avoid a bare "in" (the table reads "in and" as the landmark phrase "in a …"). `second_person` is the my/me → your/you twin; `templated_report` prints lines per motion, unique lines, register split and the up:down / left:right line ratios against the motion ratios
│   │   │   ├── autolabel.py          # Entry point: headless twin of Draft caption. Captions every run whose `captions` list is empty, in place in `--clips_dir`, `--n_captions` per run (default 5); skips already-captioned runs and saves after each one, so it is resumable and re-runnable to top up a set. `--prompt_from <clip set or session dir>` reuses that directory's `caption_prompt` instead of `--clips_dir`'s own; the prompt used is recorded in the labeled manifest. (The `--grounded` fact-checked captioning path was removed 2026-09-08; `build_dataset.py --templated_captions` is the fact-grounded text path now)
│   │   │   ├── augment_captions.py   # Entry point: text-only second register for a captioned set. `second_person` swaps my/me/mine/I/myself → your/you/yours/you/yourself (deterministic — the auto-labeled captions carry no other first-person forms) and `augment_clip_set` appends each rewrite next to its original in the manifest, in place, idempotently. The drafts are all first-person ("Lower my hand") while a quarter of evaluation utterances are second-person, and CLIP puts those further apart than *raise* from *lower*. No LLM, no rendering, no GPU
│   │   │   ├── tempo_captions.py     # Entry point: LLM tempo text for a dataset built with `build_dataset.py --retimes`. For every motion in `paces.json` (pace = wrist speed over the set's median clip's), one text-only completion per line-set and pace (`TEMPO_PROMPT`: rewrite each line in place adding only how fast — briefly, as said mid-motion, wherever it comes naturally, wording varied, same wording/register/person otherwise, no numbers/fractions/multiples, no negations, near-usual paces returned unchanged) gated by `paraphrase_captions.consistent_paraphrases`; REPLACES the motion's lines (unchanged returns keep the path-only text) or, with `--keep_plain`, ADDS the rewrites after the path-only lines as written (duplicates kept); `--usual_band LOW HIGH` keeps the lines of motions whose pace lies inside the band without a call (what counts as usual is then ours, not the LLM's); `--budget $` meters the spend through `llm/spend.SpendLedger` (`<out>/api_cost.jsonl`, carried across restarts), stops drafting at the budget and fails rather than write a dataset with undrafted motions; motions symlinked, completions cached in `tempo.json` keyed by pace + line-set, so transplants share their clip's. Needs OPENAI_API_KEY, no GPU
│   │   │   ├── paraphrase_captions.py # Entry point: LLM paraphrase augmentation of a BUILT dataset's texts. Per distinct templated line-set, one text-only completion (`PARAPHRASE_PROMPT`, `--n` lines, care-recipient voice, varied register/abstraction/complaints) gated by `consistent_paraphrases` (may not `assert` a direction the source lines do not); writes a new dataset dir with the source's motions symlinked and source + paraphrase texts, completions cached in `paraphrases.json`. Needs OPENAI_API_KEY, no GPU
│   │   │   └── build_dataset.py      # Hand-labeled correction clips → HumanML3D dataset (stage (b)); `run_captions` reads a run's `captions` list (falling back to the pre-list single `caption`) and writes them as the LINES of the clip's text file — one motion, several wordings the humanml loader samples between, not duplicated motions; `--clips_dir` takes several clip sets / labeling sessions and merges them into one dataset; `--transplants N` + `transplant_clip`/`transplant_is_valid` augment each clip by replaying it from random naive frames (gated on the joint box and bounded-feature amplification); encodes via `smpl_arm_aa_seq_to_hml263_frames`, the same function inference uses for its pinned prefix, then un-normalizes to the raw `new_joint_vecs` convention; `--consistent_captions` (default off) first reconciles the text with the motion through `motion_facts`, so all seven quantities are checked (wrist and elbow x/y/z at ±0.02 m, elbow flexion at ±0.05 rad), not just the wrist's x/y: `consistent_captions` keeps the lines `motion_facts.caption_conflicts` clears (a run whose every line contradicts keeps its least-contradictory one) and `rebalance_vertical` duplicates down lines until the up:down line ratio matches the up:down motion ratio. The filter also runs PER TRANSPLANT (`transplant_captions`, 2026-09-02): a transplant replays joint deltas from another pose, and over 400 transplants of `clips_auto100` a non-zero axis flips sign on 6-20% of copies (flexion, a joint angle, never) which left 10% of the base clip's surviving lines false for the copy they were attached to — so each accepted transplant is measured with `motion_facts` and the base clip's kept text is re-filtered against that copy's own motion, same least-contradictory fallback, with a `=== transplant consistency ===` total of copies re-filtered, lines dropped and fallbacks fired. `--templated_captions` (default off, supersedes `--consistent_captions`) instead DISCARDS the labeled lines and gives every motion — transplants measured on their own landing — the short single-axis lines `templated_captions.py` writes from its own facts, still put through `consistent_captions` so a template that stops agreeing with the word table shows up as a dropped line, and reports them with `templated_report`. `--retimes N` (default 0) adds N copies per clip from `retime_clip`: the pinned prefix unchanged, the window replaying the run's own motion (`clips.motion_frames` of naive + continuation, from `clip_anchor`) at a target PACE (window wrist speed over the set's median clip's, `window_speed`) log-uniform within `_MAX_RETIME` (3x), alternating faster/slower, drawn from a separate RNG stream so transplant draws are unchanged; a fast copy past the motion's end holds its last frame, capped at `_MAX_HELD_FRACTION` (40%) of the window, and the recorded pace is the achieved one; captioned like a transplant; with `--retimes` every motion's pace (originals/transplants at their clip's own) is written to `paces.json` for `tempo_captions.py`; `--retimes_only` writes only the retimed copies (the originals still set the pace reference and the gated lines the copies are re-filtered from), and `--retime_clear_of LOW HIGH` draws paces clear of the usual band, slower in [1/3, LOW] and faster in [HIGH, 3] (`retime_pace`; default 1 1 = the original draw, same RNG stream)
│   │   ├── dataset_replay_mix/       # Pipeline: rehearse MDM's pretraining data during a correction fine-tune
│   │   │   └── build_dataset.py      # Entry point: correction dataset + HumanML3D (`consts.HUMANML3D_DIR`) train split -> one dataset of symlinks; correction train clips repeated `--repeats` times under distinct ids `C<id>_r<k>` (a repeated id would push the loader's longest motions out of reach), HumanML3D ids `H<id>`; the id's first letter is the clip's source, read by `train_leftarm.py --distill_weight` / `--correction_fraction`; refuses mismatched Mean/Std
│   │   └── trajectory_editor/        # Pipeline: hand-authoring UI that writes the dataset directly
│   │       ├── server.py             # Flask web UI for hand-authoring trajectories
│   │       └── hml_decode.py         # HML decode utilities for the editor
│   ├── demo_runner/                  # Sole browser demo tool: guided pipeline (scenario → language correction → cost generation → apply feedback), demo/dev modes, session replay. Port 6781
│   │   ├── core.py                   # DemoRig: process-lifetime state (config, personas+CRUD, named start/goal configs, motion gen, the config's `Human` (follows `arm:`), mesh cache) + begin/list/resume session
│   │   ├── session.py                # Session (one persona: corpus + rounds + unified cost, session.json persistence/resume; rounds record root-to-leaf cluster_labels) and Trajectory (live MPC stepping + per-trajectory correction scratch, including per-level explicit undesirable-cluster marks; a discomfort pause gives feedback from `corrections.history_cut` steps earlier (`Trajectory.set_feedback_frame`; any other pause from its own frame), applying a correction rewinds to it, ignoring resumes from the live frame). Replay defers provisional cluster/cost events and records only the final accepted selection path
│   │   ├── server.py                 # create_app(static_dir) factory holding every pipeline route + boot() (stdout tee + rig) + read-only /api/artifact/<path> rooted at demo artifacts, plus runner-only one-step live MPC routes and /api/replay/<name>[/<i>] (re-mints dead mesh ids from recorded arm_positions)
│   │   └── static/                   # Demo/dev mode toggle + replay UI: session lifecycle bar/resume picker/corpus controls, Three.js body views, persona/feature graphs, generated-cost rationale disclosures; cluster selection is independent of exclusion, with Next gated on an included selection
│   ├── llm/
│   │   ├── base_model.py             # BaseModel ABC (get_full_output)
│   │   ├── claude_model.py           # ClaudeModel: headless `claude -p` (no tools, `--safe-mode`, empty temp cwd so no CLAUDE.md/memory) billed to the CLI's Claude subscription; text + base64 images over stream-json; `converse` folds the history into one user turn
│   │   ├── factory.py                # make_model(model, system_prompt, ...): `claude*` names → ClaudeModel, else OpenAIModel; used by cost_generation, the llm_keypoint/llm_trajectory/bridge grounders and the visual verbalizer
│   │   └── openai_model.py           # OpenAI wrapper implementing BaseModel (Chat + Responses APIs)
│   └── utils/
│       ├── plot.py                   # ArmVisualizer (live MPC window + static drawing); the live window and `render_rollout_video` draw the three square orthographic panels only, formatted like `render_correction_summary` (shared cube limits via `_cube_lims`, Side/Top flipped by `_faces_viewer` so every panel looks from the person's front/left/above, step and distance in the figure band); axis limits span the drawn backdrop and arm, not the T-pose legs, and `compact=True` draws a single 3-D perspective panel instead; `render_correction_summary` draws one correction as a single image — posed SMPL surface via `SmplMeshCache.preview` at the window start, its left arm again at the end, plus wrist and elbow traces — for the clip labeler's Draft caption; `render_rollout_video(overlays={label: (start, frames, color)}, rollout_label, legend_title)` draws extra arms (bones + dashed wrist trace) over the rollout from their start frame, legend below the panels
│       ├── mesh_video.py             # Offscreen (EGL) SMPL-mesh video of an executed trajectory. `MeshLayer` = one mesh sequence + its window + colour (optional per-vertex tint); `render_layers` composites them per frame across `front`/`side` cameras with an optional caption band and a shared `bounds` camera box; `goal_layer` marks the Cartesian wrist goal; `render_correction_video` builds the correction shot (candidates fan out at the trigger, chosen cluster tints the body's own arm). CLI: `mesh_video.py <executed_trajectory.npy> <out.mp4> [--cluster-means round_00/cluster_means.npz --trigger-step N --caption TEXT --hide-clusters K.. --hold-seconds S --goal X Y Z]`
│       └── smpl_mesh.py              # SmplMeshCache: coherent SMPL mesh fitted to decoded body joints, arm re-posed per frame (demo runner UI + sim_robot_visual + real envs + the clip labeler's Draft caption image); optional `arm_lengths` fits `betas` to measured clavicle/upper-arm/forearm lengths (only bone *directions* survive into a mesh pose, so a neutral body draws a neutral-length arm — cm-scale error at the wrist once the planner's FK is calibrated to a person); every pose is shifted to land the mesh's shoulder on the FK's, so the drawn arm sits on the chain the MPC costs instead of on the torso fit's residual
├── README.md                         # Full setup + run instructions
├── CODEBASE_MAP.md                   # This file
├── CLAUDE.md                         # Instructions for AI assistants
├── .claude/
│   └── POSE_REPRESENTATION_AUDIT.md  # Canonical reference for all pose formats
└── pyproject.toml                    # Python 3.10, uv-managed dependencies
```

---

## 3. Planner Modules (one `ArmMPC` class)

There is a single planner class, `ArmMPC` (`mpc.py`), composed of four
pluggable module slots. Every solve call runs one loop: warm-start the sampling
mean (shift the previous best plan by one step), draw and integrate rollouts
through the **action space**, evaluate the **goal space**'s stage cost under
the **constraints**, and keep the argmin as the next warm start. While a
**feedback** trajectory is queued, `step()` plays it back directly (rate-limited,
no sampling) before the goal phase resumes.

| Slot | Base class | Implementations | Config section | Absent means |
|------|-----------|-----------------|----------------|--------------|
| goal space | `GoalSpace` (`goal_spaces/base.py`) | `CartesianGoalSpace` — a queue of `GoalRegion`s (`goal_spaces/regions.py`): `PointRegion` (a spine3-relative wrist point, today's default), `BoxRegion`, `ForearmBoxRegion` (both elbow and wrist inside a convex box, with optional simultaneous `elbow` and `wrist` sub-boxes), `SphereRegion` in wrist space, `FeatureRegion` (bounds on the five anatomical features), `DisplacementRegion` (move the elbow or wrist at least `min_distance` m from where the goal started: `bind(arm_aa, human)` fixes its `origin` once per goal — `run_episode`/`probe_menu` at each goal's start pose, `generate_task_starts` per start, `run.py`'s `build_run` at the run's start — and an unbound one raises in `distance`, since anchoring on a replan's start would move the goal; every other region's `bind` returns itself). The stage cost is the squared `distance` to the front region (zero inside), `reached`/`progress` test `distance < threshold`; each region also exposes `marker()` (representative wrist point, `None` for feature regions) and `outline()` polylines for the visualizer. `as_goal_region` wraps raw `[x,y,z]` goals, `goal_point` gives legacy point consumers (`run.py`, demo runner payload, the cost-gen context's display `cartesian_goal`) the marker. The `evaluation/` harness carries goals as `GoalRegion`s end-to-end (`InteractionTask.goals`, `rollout_to_goal`, `goal_reach`), so a benchmark without explicit/persona goals runs a task config's region goals; cost-candidate scoring (`EvalMpcConfig.cartesian_goals`, `GeneratedCostContext.cartesian_region` → `goal_reach_report`) also judges the region, not its marker. With `cartesian.stall` (`GoalStallConfig`), `progress` also tracks the best distance and arm state over a window; `stalled` (exposed as `ArmMPC.goal_stalled`) is true when the arm is outside the goal, the best distance gained less than `min_gain` and the net joint change stayed under `max_travel`; the window restarts on a pop, `set_extra_costs` and `push_trajectory` | `cartesian:` | no goal phase (hold after feedback) |
| action space | `ActionSpace` (`action_spaces/base.py`) | `HumanArmActions` — Gaussian deltas composed on SO(3), clavicle zeroed (a robot holding the forearm cannot actuate the shoulder girdle); `RobotJointActions` — robot joint deltas capped at the execution inf-norm cap, projected back through the rigid `MeasuredGrasp` (`project_forearm_frames`) so every cost still scores the human arm, projection residual hard-gated (`max_grasp_residual` over the leading `grasp_residual_frames`) and soft-penalized | `robot_actions:` | human-arm sampling |
| feedback method | `FeedbackMethod` (`feedback/base.py`) | `MdmFeedback` — validated MDM trajectory played back one rate-limited frame per step (`max_playback_delta` per joint), with an optional UQ layer (`UqSelector`, `uncertainty/uq_selector.py`): draw N diffusion samples, cluster, pick interactively or headlessly (`auto_cluster` / `cluster_selector`), scale, enqueue the chosen mean. The UQ layer can also **steer** sampling toward the user's cost model before clustering (`feedback.uq.steering`, §14) | `feedback:` (nested `uq:`) | no correction phase |
| constraints | `FeasibilityConstraint` (`constraints/base.py`) | `RobotIkConstraint` — masks rollouts whose leading frames continuation IK (`track_robot_ik_batch`, never execution's enumerating fallback) cannot place within `max_residual`; also screens feedback playback at push time (drop unreachable frames), step time (hold), and via the closest-approach stall-skip (`playback_stall_steps`) | `constraints:` (named entries, `CONSTRAINT_BUILDERS` registry) | unconstrained |

Composition rules (enforced in the loader and `ArmMPC.__init__`):
`feedback.uq` requires `feedback`; `constraints` and `robot_actions` are
mutually exclusive (robot rollouts are feasible by construction and carry no
per-sample human-q frames for the gate); `constraints`/`robot_actions` require
an env with a robot (`real` or `sim_mannequin`). With constraints present the
human sampler forces sample 0 to a zero-motion hold so an all-infeasible draw
holds instead of selecting the least-infeasible motion.

**Learned limits act through the sampling cost only.** A generated limit, path
or speed, scores the sampled rollouts in the goal phase (hard: the worst step's
excess at `llm_cost.limit_weight`, see Section 6) and is enforced nowhere else:
no step is slowed at execution, and feedback playback bypasses it as it bypasses
every extra cost.

Capability flags for consumers: `has_feedback`, `has_uq`, `has_goal_space`,
`has_constraints`, `uses_robot_actions` — code never branches on planner
names.

**Module sections → capabilities** (the retired `planner:` names, for
orientation):

| Old `planner` value | Equivalent sections |
|---------------------|---------------------|
| `plain` | `cartesian:` |
| `arm_mpc_cartesian` | `cartesian:` + `feedback:` (with `uq:`) |
| `plain_ik_gated` | `cartesian:` + `constraints: robot_ik:` |
| `arm_mpc_cartesian_ik_gated` | `cartesian:` + `feedback:` + `constraints: robot_ik:` |
| `plain_robot` | `cartesian:` + `robot_actions:` |
| `arm_mpc_cartesian_robot` | `cartesian:` + `feedback:` + `robot_actions:` |

(The joint-space `arm_mpc`/`arm_mpc_mdm`/`arm_mpc_mdm_uq` planners were retired
with the joint-goal queue; Cartesian goals are the only goal space.)

---

## 4. Main Data Flow

```
Text prompt
    │
    ▼
MotionGenerator.generate_positions(text, human, prefix=)   [base.py / mdm_api.py]
    │   Conditions on human.hml_pose patched with the current arm (or its
    │   recent history), inpaints non-arm joints, runs diffusion
    │
    ▼  (N, n_frames, 22, 3)  raw SMPL positions (MDM's own frame and proportions)
    │
    │  [if UQ]
    ├── UqSelector clusters the raw positions
    │       │
    │       ▼
    │   XyzPositionClusterer.cluster_positions()      [clustering/xyz_clusterer.py]
    │       KMeans on end-pose positions at frame ~100
    │       (Demo Runner instead builds the clusterer via make_clusterer
    │        from uq.clusterer / its UI dropdown)
    │       Each cluster is represented by its medoid sample — an actual
    │       MDM sample — never the elementwise mean (UqSelector and Demo
    │       Runner alike; `UqClusterResult.cluster_means` holds medoids)
    │       │
    │       ▼
    │   pick_cluster() / pick_cluster_positions()     [cluster_picker.py]
    │       Interactive matplotlib window
    │       Returns chosen label → medoid of the picked (possibly refined) samples
    │
    ▼  human.ik_q_from_positions(medoid arm chain) → chosen (n_frames, 7) on the person
    │
SmplLeftArmMPC / subclass
    │   MDM trajectory validated against safety costs, then played back at a
    │   bounded angular speed (rate-limited, push_trajectory); after
    │   playback the MPC samples toward the final goal.
    │   CorrectionSession monitors each executed pose. The first text-time or
    │   discomfort event starts MDM; later discomfort threshold crossings replace
    │   the active suffix and start MDM again from the actual pose. With
    │   --interactive an operator request (interactive.OperatorPause) triggers
    │   instead, supplying that round's text and outranking both. Per-correction
    │   generated costs stack during execution and are unified at trajectory end.
    │   Each MPC step: sample N×H action sequences, rollout, compute cost, take best
    │
    ├── Joint-space cost: L2 to current goal in 7-DOF q-space
    └── Extra costs: CompositeTrajectoryCost terms [costs/base.py]
            ElbowHeightCost
            ElbowFlexionAngleCost
            ShoulderAbductionAngleCost
            GeneratedPythonCost [costs/generated.py]
    │
    ▼  next_q (7,) each step; converted to (3,3) arm aa for visualization
    │
ArmVisualizer.update_step()                          [utils/plot.py]
    Live matplotlib 3D window + optional video capture
```

---

## 5. Kinematics (`kinematics.py`)

`anchor_q_trajectory(q_traj, current_q)`: a generator's frame 0 is the
last pinned prefix frame and frame 1 the first free one, so a model pulled toward its
training-prior start teleports between them (0.114 m measured on correction_demo1 vs a
~0.005 m step). This drops frame 0 and shifts the rest to start at `current_q`, keeping
every per-frame displacement. Gated by `feedback.anchor_correction` (default true);
call sites are `Mpc.query_mdm_with_uncertainty`, `run.py`'s single-sample branch, and
`demo_runner/session.py::_activate_cluster_level` (which anchors every cluster mean, so the
browser previews, oracle scores, Magnitude slider and pushed correction all inherit it — the
demo runner assembles and pushes its own correction and does NOT go through the Mpc helper).
Also decouples `feedback.uq.scale` from the seam — `scale_trajectory` anchors at frame 0,
so on a raw sample the Magnitude slider scales the teleport too.

- **`SmplLeftArmFK`** — loads SMPL neutral PKL once; stores T-pose bone offsets for the arm chain. Immutable: `collar_aa` is fixed at construction, and `scaled(clavicle, upper_arm, forearm)` returns a copy with the arm bones at measured segment lengths (directions and hinge axis unchanged) — `RealEnv._register` calls it with the calibration frame's marker distances, so real runs plan on the person's proportions
- Joint chain: `spine3 (9) → left_collar (13) → left_shoulder (16) → left_elbow (18) → left_wrist (20)`
- MPC controls 7 DOFs: clavicle rotvec (3), shoulder rotvec (3), and elbow flexion (1) — but samples actions only in the shoulder + elbow slots (see Section 3)
- Key methods:
  - `fk(arm_aa, spine3_pos, spine3_aa) → (5, 3)` world positions
  - `fk_batch(arm_aa, ...) → (N, 5, 3)` batched
  - `q_reaching_wrist(fk, wrist_target, q_seed, ...) → (7,)` inverse of a Cartesian goal: nearest configuration whose wrist hits a world point (least squares, pulled toward `q_seed` since 3 constraints leave the posture free) — used to show a Cartesian goal as a *pose*
  - `bone_world_rotations(arm_aa, spine3_aa) → [Rotation] * 4` the rotations `fk` applies to each bone ([spine3→collar, clavicle, upper arm, forearm]); the forearm entry is the frame a measured grasp rides (`envs/grasp.py`), flip-free unlike a positions-plus-world-up frame
  - `arm_aa_from_positions(positions, spine3_aa) → (3, 3)` inverse: XYZ → local axis-angles
  - `arm_aa_to_q(arm_aa, spine3_aa) → (7,)` boundary conversion; off-hinge elbow rotation is anatomically decoded
  - `q_to_arm_aa(q, elbow_hinge_axis) → (..., 3, 3)` FK/visualization/cost boundary
  - `full_body_positions(arm_aa, ...) → (22, 3)` for visualization
- **`anatomical_elbow_wrist_slots(...)`** (module function) — anatomically-constrained
  elbow + wrist slot rotations for the left arm, shared by the three reconstruction sites
  (`arm_aa_from_positions`, `hml_smpl_conversion.positions_to_smpl_body_pose`,
  `utils/smpl_mesh._generate`). The elbow slot carries the recovered shoulder
  internal/external rotation (twist about the upper arm onto the observed flexion-plane
  normal); the wrist slot is a pure forearm hinge with locked (neutral) pronation,
  referenced to the stable elbow frame. Positions are preserved exactly. See audit §3a.
- **`project_forearm_frames(fk, ee_pos, forearm_rot, grasp_offset, q_ref, ...)`** (module
  function) — batched projection of grasp-implied forearm frames onto the 4-DOF arm
  manifold, **anchored on the gripper position** (the component a grasp couples firmly,
  while orientation slips — which is also what the physics does): shoulder fixed from
  `q_ref`'s clavicle, elbow at the nearest point of the two-sphere intersection circle
  (upper-arm length ∩ rigid elbow-to-gripper distance), forearm rotation minimally
  re-anchored so the gripper stays at the commanded ee position, roll dropped. Returns
  `(..., 3, 3)` arm axis-angles (vectorized `anatomical_elbow_wrist_slots` conventions),
  projected wrist positions, and a residual (elbow projection metres + untransmitted
  roll radians). The robot-action planners' rollout→cost boundary (~45 ms per 1000×11
  batch). The earlier direction-preserving (non-anchored) projection made the sampler
  *diverge* on sim_mannequin — the optimizer exploited motion the projection discarded.

---

## 6. Cost System (`planners/mpc/costs/base.py`)

### Cost term protocol

All cost terms implement `TrajectoryCost`: callable `(q_trajs: np.ndarray) → np.ndarray` with `(N,)` per-rollout output. The MPC currently decodes its `(N, H+1, 7)` state batch to the `(N, H+1,3,3)` FK/cost boundary once before invoking the cost system; every anatomical feature immediately canonicalizes through `arm_features.py`, so q and boundary inputs have identical feature semantics. Generated costs receive the decoded boundary for source compatibility, while their context trajectories are canonical q.

### Learnable preference costs (`LearnablePreferenceCost` Protocol)

Expose `min_value`, `max_value`, `feature_values()`, `with_range()` so the runner can automatically update bounds from MDM demonstrations after trajectory generation.

### Registered cost terms (YAML keys → classes)

| YAML key                  | Class                       | Feature                                      |
|---------------------------|-----------------------------|----------------------------------------------|
| `elbow_height`            | `ElbowHeightCost`           | Spine3-relative elbow Y position (meters)    |
| `elbow_flexion_angle`     | `ElbowFlexionAngleCost`     | Upper-arm/forearm bend angle (radians; 0 = straight) |
| `shoulder_abduction_angle`| `ShoulderAbductionAngleCost`| Signed sideways upper-arm angle, the `shoulder_abduction_adduction` feature (radians) |

### Always-on cost terms (not YAML-registered)

- `JointLimitCost` — linear (L1) penalty on rollout joint rotations that leave a per-slot axis-angle box. Not a YAML key: `build_run()` builds it from the active persona's `joint_limits` (`SimulatedUser.limit_cost()`) and appends it to the composite, so the planner refuses to *generate* motions outside the same anatomical box the persona uses to *score* them. Linear (not squared) so the gradient stays firm at the boundary.

- `HiddenSpeedTerm` (`simulated_users/base.py`) — the persona's hidden speed limits as a soft rollout cost, `weight * mean(max over limits of clamp(margin, 0))²`; the limit evaluation's `hidden_soft` arm only (the old penalty form, kept as the comparison).

### Generated limits (`costs/generated.py`): margins in, penalty by the system

Generated code states constraints, not costs. It defines `path_margins(features, params)` and/or `speed_margins(features, params)`, each returning `{name: margin}` with `(N, T)` torch margins in physical units (rad for a path limit; rad/s or m/s for a speed limit), positive when violated, never clamped, squared or weighted. `path_margins` is handed the five pose features only; `speed_margins` also gets `SPEED_FEATURE_NAMES` (`wrist_speed`, `elbow_speed` in m/s; signed `<feature>_rate` in rad/s), each measured over the step into its frame at `STEP_SECONDS`. `GeneratedPythonCost` (the name is kept; it is the planner term built from that code) owns every penalty:

- **Planner (hard).** `__call__` = `context.limit_weight` × (`path_excess` + `speed_excess`): the worst step's excess, linear, summed over margins — not squared, not averaged over time. `limit_weight` comes from `llm_cost.limit_weight` (default 1000) through `GeneratedCostContext` / `EvalMpcConfig`.
- **Only beyond the start.** `path_excess` charges each path margin only past the excess the rollout's first frame already has, so an arm that starts past a limit can still plan as long as it goes no further past it. Speed margins are charged in full: a kinematic planner can always take a slower step.
- **Pull-back.** `__call__` adds `context.pullback_weight` × `path_lingering`: the path excess past the limit itself, averaged over the rollout's steps and summed over margins. Small (`llm_cost.pullback_weight`, default 10), so an arm a chosen correction left past a limit returns inside as it goes on, without the term acting as a second wall.
- **Absolute, per pose.** `pose_excess(q)` is the summed path excess at given poses, for the corpus check, combine verification and the demo runner's penalty field.
- **Steering (smooth).** `margins(features)` returns the `(path, speed)` margin dicts for torch features; `torch_features.build_generated_cost` turns them into the steering cost (below).

`generated_cost_feature_dependencies` reports every feature name the code mentions (steering uses it to skip limits it cannot compute). Playback of a chosen correction is exempt from all of it.

### Steering costs (`motion_generators/mdm/torch_features.py`)

A third, narrower cost surface, used **only inside diffusion sampling** (§14) — never to score or select a trajectory. `build_user_bound_cost(user, hml_mean, hml_std)` compiles a persona's `HiddenBound`/`CoupledBound` terms into a differentiable `x̂0 → (N,)` torch cost with `HiddenCostTerm`'s shape (time-averaged square of the summed per-frame violation, weight omitted: resampling is scale-free and cg folds the scale into λ). `build_generated_cost(costs, hml_mean, hml_std, speed_scale)` is learned steering's path: it evaluates each learned `GeneratedPythonCost.margins` on `features_from_hml(x̂0)`, so steering reads the limits the planner enforces, and turns them into a smooth cost of fixed scale, the squared excess averaged over time, summed over margins — rad² for path limits and `speed_scale` × (rad/s)² or (m/s)² for speed limits. `build_learned_steering_spec` passes `speed_scale = speed_guidance_weight / guidance_weight`, so the two config weights are each limit kind's guidance weight (defaults 1e5 and 1e4 — speed tuned 2026-11-19, README "Speed personas in the episode loop"; the generated code contributes no scale of its own). Speed margins skip their first step, the one out of the pinned prefix: the correction plays re-anchored on the live pose (`anchor_q_trajectory`), which drops it, and charging it diverged at 1e4. A limit reading shoulder rotation (or its rate) is switched off, all its margins, on frames whose elbow flexion is under `ROTATION_DEAD_ZONE` (0.3 rad), where the forearm cannot show the twist. Caveats, all deliberate:

- **Facing-frame features.** Flexion, elevation, abduction and shoulder flexion/extension are read straight off the RIC joint positions in the HML263 block, so no IK runs in the loop (the numpy IK path costs ~8.5 s per scoring event). Elbow flexion matches `arm_feature_series` exactly; shoulder elevation is measured from world-down instead of torso-down, and shoulder abduction and flexion/extension from the root's lateral and forward axes instead of spine3's, so the two agree only for an unleaned, untwisted torso — which is what `test_torch_position_features_match_arm_feature_series` pins (upright fixture, `spine3_aa = 0`). Demo runs use `frozen_body=False`, so the body *can* lean and the steering signal then reads slightly stricter than the oracle.
- **Every feature, but rotation only with a bent elbow.** `motion_features` computes all five pose features, their signed rates and `wrist_speed` / `elbow_speed` — the full set generated limits can read (pinned by `test_torch_features_agree_with_the_planner_on_the_same_motion`). Shoulder internal/external rotation (`shoulder_rotation`) is read off the forearm: the twist about the upper arm from the T-pose bend carried along by the swing. It equals `arm_feature_series`'s swing-twist angle exactly for a T-pose collar and clavicle and is off by a median 0.04 rad (max 0.15) for the seated demo pose's collar; with the elbow nearly straight it is undefined (errors up to π), so any bound or generated limit reading it is inactive below `ROTATION_DEAD_ZONE` of elbow flexion (the planner's q-based feature has no such blind spot). `JointBoxLimit` is structurally excluded (it needs axis-angles); `build_user_bound_cost` prints the ones it skips and returns `None` when the persona has no feature bounds.
- **TODO(frame) — abduction and flexion/extension are read in the wrong yaw frame.** RIC positions sit in the pelvis-facing frame, `arm_feature_series` in spine3's, and both (unlike elevation) are yaw-dependent, so coupled bounds conditioned on it (`cross_body_pain`, sampled coupled bounds) steer toward a threshold offset by the pelvis-to-spine3 twist. Fix noted in the module docstring: build the lateral axis per frame from the RIC shoulder pair and tighten the parity test to a twisted `spine3_aa`. Added 2026-09-11.
- **Speeds are on the MDM clock and skeleton.** `motion_features` differences positions `1 / 20` s apart and takes the wrist and elbow relative to spine3, so a swaying body does not read as arm speed; the first free frame's speed is measured from the last pinned prefix frame (in the features; `build_generated_cost` leaves that step out of speed limits). Given the same joint positions it matches `arm_motion_series` (`test_torch_features_agree_with_the_planner_on_the_same_motion`); on a real sample the metres are those of MDM's skeleton, not the person's, and a leaning torso still carries the arm.
- **Time-averaged, so mildly hackable** toward violating late frames only. Acceptable here because the cost never decides anything: oracle evaluation and cluster scoring keep going through the exact IK path.

### Cost structure

- `_range_rollout_cost()` — shared helper: penalizes out-of-range feature values across predicted rollout, plus a progress penalty when already violating and moving farther out
- `CompositeTrajectoryCost` — sums a list of `TrajectoryCost` terms
- `replace_cost_in_composite()` — swap one term type in a composite
- `update_preference_cost()` — snaps one bound (min or max) from MDM vs. MPC trajectory statistics

**Adding a new cost term:**
1. Write a frozen dataclass implementing `TrajectoryCost` (and optionally `LearnablePreferenceCost`)
2. Add a `_build_<name>()` factory
3. Register in `COST_BUILDERS` dict
4. Update this map

---

## 7. LLM Cost Pipeline (`cost_generation/`)

When `llm_cost.enabled: true` in the YAML:

1. `build_motion_summaries()` (`cost_generation/summaries.py`) — text summaries of recent MPC steps and the MDM trajectory, plus rollout-labeled chosen-vs-marked-wrong terminal joint-feature comparisons when explicitly rejected UQ candidates are available
2. `render_prompt_images()` (`cost_generation/summaries.py`) — delegates to `ArmVisualizer.render_trajectory_overlay()` for the 3-view overlay (optional)
3. Staged prompt builders (in `cost_generation/prompts/__init__.py`) assemble `interpret` (instruction + images + compact summary), `ground` (interpretation + full summaries), and `author` (numeric spec + `runtime_api.txt`/`output_contract.txt`) prompts from `cost_generation/prompts/stages/*.txt`
4. LLM (OpenAI, configurable model) streams its opt-in reasoning summary to stdout, then returns final author JSON: `{description, code, params, explanation, recipient_explanation}`
5. `parse_llm_cost_response()` → `LlmCostResponse`
6. `GeneratedPythonCost.__post_init__()` → `compile_generated_cost()` compiles the code snippet with only `torch` and `interp` (an `np.interp` for tensors: linear between anchors, the end values beyond) in scope. The code defines `path_margins` / `speed_margins` (Section 6, "Generated limits"): torch functions of `(N, T)` per-frame feature tensors, so the same margins plan (`__call__`, features from `arm_feature_series` / `arm_motion_series`, no gradients) and steer (`margins(features)` on the diffusion sample's features, differentiable)
7. `GeneratedCostContext` provides the per-round kinematics the features are computed with (`fk`, `spine3_pos/aa`, `current_q`, `mdm_traj`, `recent_q`, FK helpers) to summaries, images and scoring; generated code never sees it
8. Artifacts (stage prompts/responses, `stage_log.md`, images, cost.py, `reference_with_correction.mp4`) saved to `llm_cost_artifacts/<timestamp>/`; `CostGenerator.save_rationale()` also writes `rationale.json`, chaining the instruction, self-reported modality evidence, grounded terms and per-number sources, final explanations, and the winning `CostRanking` table (or `null` when unavailable)

### Cost-generation backends (`cost_generation/base.py`)

`create_cost_generator()` selects one of four mechanisms via `llm_cost.backend`; all but `direct` share the staged prompting strategy, and all share `CostGenerator` (stage helpers, compile/validate, save, install):

- `llm` (`llm_costs.py`) — single-pass staged calls: interpret → ground → author; only the author output is parsed/compiled. Stage prompt/response pairs are aggregated in `stage_log.md`; the authored cost is ranked for `rationale.json`.
- `turns` (`turns_costs.py`) — interprets once, then runs a stateful ground+author conversation; keeps the best cost by ranking consistency (`rank_candidate_cost`, falling back to the L2 rollout score when the context has no comparison trajectories). `stage_log.md` includes the interpretation plus each refine turn's prompt snapshot and response, and the winning turn's ranking is copied into `rationale.json`.
- `direct` (`direct_costs.py`) — one unstaged call: `build_direct_prompt` sends the instruction, the same images, and the full summaries with `stages/direct.txt` (bound shapes a cost can take + the ranking requirement) and the runtime API, and parses the cost JSON from it. Validation, ranking, and `rationale.json` (with null stage fields) are as for `llm`.
- `agent` (`agent_costs.py`) — delegates the staged method to the `codex` CLI, which emits the same `response.json` and must write `stage_log.md` with Stage 1 / Stage 2 / Stage 3 responses; those sections are parsed leniently for `rationale.json` and the final cost is ranked locally.
- `CombineCostGenerator` (`combine_costs.py`) is constructed directly by its caller (the Demo Runner's multi-round flow), not selected as a backend. It replays all successful `CostRound` contexts and replaces every prior `GeneratedPythonCost` with one unified cost: `combine.txt` asks it to consult the biomechanics/clinical literature on arm mobility limits for hypotheses (the agent runs with live web search, `_codex_web_search`; sources go under `## Literature consulted` in `stage_log.md`) and allows any differentiable function of the five features that every round supports; the prompt separates ACCEPTED motion (each round's executed history, and the corpus) from a merely PREFERRED chosen correction: accepted motion must stay inside every unified limit, while a chosen correction may end up past one as long as it still exceeds the limits by strictly less than the plan and the candidates it was chosen over. `_verify_rounds` enforces exactly that on every round's `EvalState` (history `pose_excess` and `speed_excess` at zero; `rank_candidate_cost(...).admitted`), records it under `verification` in `scores.json`, and fails the combination otherwise, which leaves the stacked costs in place. Its user-visible Codex agent output is teed live to stdout (and therefore the Demo Runner console) while remaining in `codex.log`. Its `scores.json` evaluates that same cost independently against every round's pickled `EvalState`. Each `CostRound` also carries the round's root-to-leaf `cluster_labels` path and generation evidence chain — `description`, `explanation`, `interpretation` (stage-1 response), `grounding` (stage-2 response), all defaulted to `""` — populated from the round's `rationale.json` (via `CostGenerationResult`/`_rationale_fields` in `cost_generation/generate.py`) and rendered under a "Why this cost was generated:" block in the combine prompt (`build_combine_task_body`, empty fields skipped). A round with a non-empty `retired` note (its cost was deleted mid-run after a rejected stall proposal; see README "Goal stalls") stays in the list and gets a "Deleted during the run: …" line, so the unified cost re-derives that round's preference with a looser bound; prompts without retired rounds are unchanged. The evaluation's `ConsolidateCostGen` runs it once per episode, after the last goal and before `learned_state.json` is saved, into `<episode>/combine/`; within the episode the round costs stack.
- Every generator accepts an optional `corpus_dir: Path | None` threaded from `generate_cost_for_correction` through `create_cost_generator`. `llm` and `turns` receive per-entry accepted-pose feature ranges in their grounding prompt; agent/combine retain the staged per-frame corpus workflow. Shared `CostGenerator` validation (`require_comfortable_corpus_unpenalized`) evaluates the authored path limits at every pose before `comfortable_until` (`pose_excess`) and rejects them if any accepted pose is past one. `None` leaves non-corpus callers unchanged.

### Cost evaluation & visual feedback

- `rank_candidate_cost()` (`evaluation_mechanism/scoring.py`) is **admission by ordering**, in physical units, over exactly three kinds of motion: the chosen correction (`mdm_traj`), the plan the user interrupted (`reference_traj`) and every candidate they explicitly marked wrong (`context.rejected_trajs`; unmarked clusters carry no signal). Each motion's excess is the planner's own measure, `path_excess + speed_excess` (worst step, summed over margins, path limits only beyond the shared start pose). Path limits see each motion resampled to equidistant joint-space-arclength points (`resample_equidistant`), so only the path matters; speed limits see each one frame for frame, all on one clock (`STEP_SECONDS` per planner step and per MDM frame). It returns a `CostRanking` (`excess` per motion, `rank_accuracy`, `separation`, `inert`, `sort_key`, and `admitted`: the chosen correction's excess is strictly below every other's), or `None` without comparison trajectories — then `turns` falls back to the L2 rollout score. `CostGenerator.require_admission` is every backend's gate: limits are rejected only for failing that ordering, never because the chosen correction itself exceeds them.
- `evaluate_candidate_cost()` rolls the goal-seeking MPC with a candidate cost installed (`make_cost_eval_rollout` in `planners/mpc/rollout.py`) and returns the mean FK-position L2 distance to the MDM correction (`_score_rollout`; both trajectories resampled equidistant-in-arclength, so the score is path-only). Lower is better; `inf` when the planner has no Cartesian goal. Drives the `turns` fallback.
- **Goal-reachability check** (`goal_reach_report()`): because ranking/`_score_rollout` grade only against the correction preferences, a cost can score well while stopping the arm short of the goal. `goal_reach_report(context, rollout)` reproduces the MPC's own `ArmMPC.goal_reached` criterion for a one-goal queue (the final rollout frame's `context.cartesian_region.distance` within `context.cartesian_threshold`, in the region's units: metres for point/box/sphere, radians for feature regions; the turns/agent messages word it unit-neutrally), returning `{reached, distance, threshold}` (or `None` for non-Cartesian planners). The goal region (`cartesian_region`; `cartesian_goal` is its marker point for summaries/images) + threshold are threaded onto `GeneratedCostContext` via `build_generated_cost_context` / `EvalState`. Missing the goal always counts against a candidate: every goal is assumed reachable within the person's limits (the stage-1 `goal_conflict` flag still exists, but only lets the ground stage rule out the goal *posture*, not the goal). In the `turns` backend selection is keyed on `(reach_rank, *ranking.sort_key)` so a goal-reaching candidate beats a non-reaching one and ranking consistency orders candidates within that, and each turn's feedback tells the model whether the goal was reached; in the `agent` backend `render_cost_comparison.py` prints a `goal reached:` line and `TASK.md` instructs codex to keep revising until the goal is reached.
- `CostGenerator.begin()` writes `reference_with_correction.mp4` into every generated-cost artifact directory using `context.full_correction_traj` when present, falling back to `context.mdm_traj`.
- `evaluate_and_render()` does the **same single rollout** and additionally renders `ArmVisualizer.render_cost_feedback_overlay()` — a rollout (red) vs target-corrected-path (green) overlay — returning `(score, image_path)`. When an `angle_path` is passed it also renders `ArmVisualizer.render_joint_angle_comparison()` — a joint-angle-over-time graph (one subplot per anatomical joint feature; green target vs red rollout, per-frame series from `_joint_angle_series()`) — so the model sees the temporal shape of the motion, not just endpoints. The green target is `context.full_correction_traj` when present (what the person saw: executed history, then the chosen correction; `generate_cost_for_correction` joins the two and adds nothing after the correction, since no later motion was shown to them), falling back to the MDM correction segment (`mdm_traj`) alone. The score (`_score_rollout`) still measures distance to the MDM correction segment only. It can also persist the exact rollout array and MP4 used for that feedback image. When `use_images` is on:
  - `turns` feeds `turn_<i>/comparison.png` + `turn_<i>/angles.png` + score back through the conversation each turn; callers passing `save_candidate_videos` also write `turn_<i>/rollout.npy` and `turn_<i>/rollout.mp4`.
  - `agent` self-iterates: `EvalState` (`evaluation_mechanism/eval_state.py`, picklable bundle that rebuilds the rollout + context off-process) is saved to `state.pkl`, the initial overlay paths are listed as text in `TASK.md`, and codex is instructed to load those local image files and append image observations, revision rationale, and the final stop reason to `ITERATION_LOG.md`. Before serialization, the full `MpcRunConfig` is reduced to frozen `EvalMpcConfig`, which retains only operational rollout fields (Cartesian goals/threshold, step/sampling parameters, seed, and a `has_constraints` flag — constrained rollouts need the env's robot IK, which cannot ride a pickle, so their candidates are not scoreable); `user`, `persona_goals`, and all other config metadata are absent. Combine staging always load/re-saves each round state so sessions stay sanitized. Codex runs `evaluation_mechanism/render_cost_comparison.py` (writing both `comparison.png` and `angles.png`) to render and inspect its own rollout before finalizing `response.json`; the wrapper appends `ITERATION_LOG.md` into `codex.log`. With `--archive-dir` and `--save-video`, each self-check is archived under `candidate_<i>/` with JSON, score, rollout, and MP4 artifacts.

---

## 8. Configuration System (`config.py`)

`MpcRunConfig` (frozen dataclass) loaded from YAML by `load_mpc_config(path)`. A top-level `base:` (path or list, repo-root-relative) merges those files' sections underneath (`_read_config_data`: later bases replace earlier ones per top-level section, the file's own replace all; cycles raise).

**Top-level YAML keys:**

| Key                    | Type     | Purpose                                               |
|------------------------|----------|-------------------------------------------------------|
| `motion_generator`     | str      | Text-to-motion backend: `mdm` (default, only backend) |
| `env`                  | str      | Execution environment realizing each MPC step: `kinematic` (default), `sim_robot_visual` (no-physics PyBullet scene with a Panda IK'd to a forearm grasp point), `sim_mannequin` (physics proxy: Panda drags the passive limb-manipulation mannequin arm; achieved q measured back from link positions), or `real` (real world: human arm measured from OptiTrack rigid bodies, real Gen3 commanded over ZMQ). Passed to the planner constructor (`build_run`, demo runner), which is built on the Human `env.measure(human)` returns; every planner's `step` returns the env-achieved q. Envs render via `visualize()`/`save_video()` (`run.py --env-video`). |
| `env_params`           | mapping  | Keyword args forwarded to the env constructor by `make_env` (empty default). `sim_mannequin` accepts `robot` (`panda` default, or `kinova_gen3` — Gen3 7-DOF + Robotiq 2F-85 URDF loaded from `~/kortex_description`), `robot_max_joint_delta` (per-step robot joint travel cap, rad), `robot_base_offset` (robot base position relative to spine3, pybullet frame), `robot_joint_limit_padding` (rad; shrinks robot joint limits so commands clear the real controller's soft limits), and — kinova_gen3 only — `real_mirror_host`/`real_mirror_confirm_start` (mirror the sim robot's achieved joint trajectory onto the real Gen3 via an emprise-gen3-controller ZMQ server, planning against the controller's enforced joint-limit table; see `envs/real_mirror.py`). `real` accepts `mocap_host` (OptiTrack PC address), `mocap_rigid_bodies` (Motive streaming ids for `robot_base`/`collar`/`collar_right`/`shoulder`/`elbow`/`wrist`; the right-collar body — read at calibration only — makes the registration yaw measurable: the left→right collar axis is the torso's facing, so its measured direction solves the yaw with no arm assumption, and the robot is loaded at that solved yaw), `mocap_hold_timeout` (s, default 0.5 — dropout hold before raising `MocapStaleError`), `recording` (path to a `RealRecording` .npz — replays both sensed channels instead of the live streams; set this *or* `mocap_host`, not both; `real_mirror_host` then only says whether a robot is in the loop at all, not what it talks to), plus `robot`, `robot_max_joint_delta`, `robot_joint_limit_padding`, `real_mirror_host` (null = mocap-only dry run, no command reaches the arm), `real_mirror_confirm_start` (one prompt before tracking starts — the real env moves nothing at startup, since the grasp must already be taken and is measured from the real ee pose), `control_mode` (default `position_joint`; `compliant_joint` tracks targets with the emprise controller's joint-space impedance so the arm yields to the person — gains are server-side), `live_view`/`live_view_fps` (PyBullet GUI window with the measured person as an SMPL mesh next to the robot's meshes; needs a display, mesh refresh rate-limited because each refresh replaces the whole mesh), and `preview_plan` (default true; draw each planned step in the live view as it is solved and wait for operator approval before the first command — needs `live_view`). |
| `steps`                | int      | Total MPC steps to run                               |
| `horizon`              | int      | MPC look-ahead steps                                 |
| `n_mpc_samples`        | int      | Candidate action sequences per step                  |
| `seed`                 | int      | MPC action-sampling seed (default 0); also locks each MDM generation request in Demo Runner |
| `max_angle_delta`      | float    | Sampling std dev (radians)                           |
| `mppi_temperature`     | float?   | Execute the MPPI cost-weighted mean of the samples instead of the argmin (smoother motion; human action space only). Temperature is a fraction of the best-to-median sample-cost gap; the average is kept only if its own rollout costs no more than the samples' weighted mean cost (else argmin). Averaging slows the arm, so raise `max_angle_delta` with it (0.3 with 0.005 keeps the care tasks' pace at about a third of the elbow jitter). Default null = argmin |
| `robot_actions.*`      | RobotActionsConfig | Presence switches the action space to robot joint deltas. `max_joint_delta` (per-step inf-norm cap on sampled robot joint deltas, rad, default 0.005 — the same cap `execute_robot` enforces; the env's `robot_max_joint_delta` remains the hardware backstop), `joint_delta_std` (sampling-noise std around the warm-started previous plan, rad; default null = a third of the cap — keep it well below the cap or the uniform rescale drowns the warm-started mean in noise), `infeasibility_weight` (weight on the squared grasp-transmission residual from `project_forearm_frames`, default 1.0), `max_grasp_residual` / `grasp_residual_frames` (hard gate: rollouts whose first `grasp_residual_frames` frames [default 3] exceed `max_grasp_residual` per frame [default 0.02; m + rad] are discarded before the argmin; fallback: least-violating sample if none pass). Mutually exclusive with `constraints:`. |
| `constraints.*`        | mapping  | Named feasibility constraints (registry: `CONSTRAINT_BUILDERS`). `robot_ik:` takes `max_residual` (maximum gripper pose error, metres + radians, default 0.001, over the leading `grasp_residual_frames` [default 3]; the real env evaluates it with the same analytical IK and padded joint-limit box as execution; also the threshold for the feedback push and per-step playback screens), and `playback_stall_steps` (consecutive playback steps without closest-approach progress before the cursor skips the frame, default 40). Requires `env: real` or `sim_mannequin`. |
| `pose`                 | path?    | HML pose `.pt` file for initial body state. **Defaults to `consts.MDM_START_POSE_PATH`** when omitted — no config sets it any more; set it only to deviate, or `null` for configs that supply `arm:` and need no HML pose. Must match the checkpoint's training body (see "Checkpoint training bodies") |
| `arm`                  | 3×3 list? | Initial left-arm `[shoulder, elbow, wrist]` axis-angle override on top of `pose` (same semantics as `--arm`, which wins when both are given) |
| `feedback.*`           | FeedbackConfig | Presence enables the MDM feedback method. `max_playback_delta` (max per-joint rotation, radians, per step while following the MDM trajectory, default 0.05 — rate limit easing the initial jump into the trajectory and any large frame-to-frame jump), `trajectory_fraction` (fraction of MDM frames to enqueue, default 1.0), `frames` (exact MDM frames the generator *returns*; the pinned prefix is sampled on top of it, so the cap is `196 - (N_PREFIX_FRAMES - 1)`; null = generator default), `text_time` (step at which the scripted correction triggers), and a nested optional `uq:` (below). |
| `feedback.uq.*`        | UqConfig | Presence enables the UQ layer: `diffusion_samples`, `n_clusters`, `clusterer` (kmeans_end_pose \| agglo_end_pose [default] \| agglo_path_pca \| agglo_t2m; Demo Runner dropdown default), `auto_cluster`, `scale` (default motion-magnitude scale for the chosen cluster; slider initial value in the GUI, applied directly when headless), `user_cluster` (delegate cluster choice to the configured user when it has bounds; precedence over `auto_cluster`/GUI) |
| `feedback.uq.steering.*` | SteeringConfig | Cost-steered diffusion sampling (§14). `mode` (`cg` [default] \| `resample` \| `off`), `resample_steps` (denoising-loop indices at which to score and resample, default `[15, 25, 35, 45]`), `temperature` (resample only: softmax temperature over z-scored costs, default 0.5 — scale-free, transfers across costs), `guide_from` (cg only: first guided loop index, default 10), `guidance_weight` (cg only: λ on the cost gradient, default 1e5; useful band 1e4–1e5; for learned limits it weighs path limits, whose steering cost is the mean squared excess in rad²), `speed_guidance_weight` (cg only, learned limits: λ for speed limits, mean squared excess in (rad/s)² or (m/s)² after the step out of the prefix, default 1e4), `bounds` (the only cost steering compiles — `HiddenBound` entries; the persona's hidden bounds are never a fallback, so without `bounds` sampling is unsteered). Validated in `SteeringConfig.__post_init__`; checked-in configs ship `mode: "cg"`. Honored by both frontends; the demo runner's Steering dropdown overrides `mode` per generation. |
| `preference_learning`  | bool     | Auto-update cost bounds from MDM (default true)      |
| `preference_alpha`     | float    | Blend weight for preference update (default 0.5)     |
| `preference_window`    | int      | MPC step history for preference update (default 50)  |
| `user`                 | str      | Simulated-user persona name (default `unrestricted`); loaded by `build_run` into `RunSetup.user` for every run |
| `corrections.*`        | CorrectionConfig | `history_cut` (default 10: feedback after a complaint is taken to be given this many steps before it, the motion up to there accepted and the rest discarded; a fixed count, so nothing of the person's limits is read), `trigger_threshold` (default 0.02 rad). Restricted users trigger on a new above-threshold episode after returning to comfort; legacy `transfer.trigger_threshold` is accepted as a fallback. |
| `cartesian.*`          | CartesianConfig | Presence enables the goal space: `goals` (non-empty list; each entry `[x,y,z]` or one of `{box: {low, high}}`, `{forearm_box: {low, high, elbow?: {low, high}, wrist?: {low, high}}}`, `{sphere: {center, radius}}`, `{features: {<FEATURE_NAME>: [low\|null, high\|null]}}`, `{displacement: {joint: elbow\|wrist, min_distance}}`; parsed by `_parse_goal_region`, plain lists stay lists), `threshold` (slack past the region boundary — metres, radians for `features`; default 0.01), optional `stall` (`GoalStallConfig`: `window` [40 goal steps], `min_gain` [0.01, goal units], `max_travel` [0.15 rad net joint change]; `stall: {}` takes the defaults; absent = no stall detection. A stall offers `propose_unblocked_path` for approval — `run.py` operator y/N or the simulated persona, the demo runner's Accept proposed path, the `evaluation/` persona — and a rejection pauses with reason `stalled` / starts a round against the proposal) |
| `costs.*`              | dict     | Named cost terms with their params                   |
| `llm_cost.*`           | LlmCostConfig | `enabled`, `model` (default `gpt-6-luna`; reasoning effort follows the model: `gpt-6-luna` → `high`, `gpt-5.6-sol` → `low`; every shipped config uses luna, sol is not used for now; a `claude*` name, e.g. `claude-opus-5-5`, runs on the `claude` CLI's subscription instead of the OpenAI API), `strict`, `artifact_dir`, `use_images`, `backend`, `max_turns`, `agent_cmd` (a `codex exec ...` or `claude -p ...` command for the `agent` backend and the combiner), `limit_weight` (default 1000: the planner's penalty per rad, rad/s or m/s the worst step goes past a learned limit), `pullback_weight` (default 10: its penalty per rad of path excess averaged over a rollout, which brings an arm that is past a limit back inside), `enforcement` (`hard` [default]: the two weights; `soft`: unit-weight squared excess averaged over the rollout, the form steering uses; carried into `EvalMpcConfig` so reloaded limits keep it) |
| `transfer.*`           | TransferConfig | `goals` (held-out spine3-relative wrist targets). Consumed (with `persona_goals`) by the repo-root `evaluation/` benchmarks: `InteractionBenchmark(use_persona_goals=true)` appends them to a persona's goal sequence. Legacy configs may still provide `trigger_threshold` as a fallback for `corrections.trigger_threshold` |
| `persona_goals.*`      | dict[str, PersonaGoals] | Per-persona override of `cartesian`/`transfer` goals for simulated-user experiments. Consumed by the repo-root `evaluation/` benchmarks (`InteractionBenchmark(use_persona_goals=true)` resolves each persona's cartesian + transfer goals into its task's goal sequence); nothing in `src/` applies it. Each restriction needs its own goal geometry to make the default plan visibly require a correction. |
| `simulated_user.*`     | SimulatedUserConfig | Automated episode settings. `chooser` (`cost_to_go` [default since 2026-11-20], fewest oracle-planner steps to the goal after the candidate among the `oracle_progress`-acceptable ones whose largest motion is what the sentence names, and the user's route replanned after each correction (episode/transfer; `run_grounding.py` runs it as `oracle_progress`) \| `oracle_progress` \| `intent_aligned` \| `progress` \| `random` \| `robot_top`, the robot's own first candidate with no user choice) selects the candidate-choice model in `simulated_users/chooser.py` — oracle_progress rejects any hidden-bound violation and picks the endpoint nearest the oracle correction's end along its path (ties by alignment); intent-aligned picks the comfortable candidate best aligned with the private `CorrectionIntent`; acceptability = peak playback violation ≤ trigger threshold (any frame past the limit rules the candidate out, the same max-based test the execution trigger uses). The repo-root `evaluation/` episode loop consumes `magnitudes` and `nominal_steps`; `verbalizer`/`seed`/`max_rounds` are superseded there by the benchmark's task fields (verbalizer grid, hydra seed, per-benchmark round cap) and remain unconsumed: `verbalizer` (`vague` \| `everyday` [default] \| `motion_directive` \| `joint_resolved` \| `visual`), `seed` (everyday sampling rng), `max_rounds` (default 3; capped episodes log as failures), `magnitudes` (chooser grid, default `[0.5, 0.75, 1.0, 1.25, 1.5]`), `nominal_steps` (base-MPC continuation length for attribution, default 20) |

---

## 9. Data Collection Pipeline (`data_collection/`)

Full pipeline from raw video to fine-tuned MDM model:

```
Step 0 (optional): Hand-author synthetic trajectories
    └── trajectory_editor/server.py  (Flask browser UI)
        └── trajectory_editor/hml_decode.py

Step 1: Extract frames from videos
    └── dataset_video/extract_all_frames.py → data/dataset_video/frames/

Step 2: Label video segments with text
    └── dataset_video/labeler.py (Flask browser UI) → labels.json

Step 3: Build MDM dataset
    └── dataset_video/build_dataset.py → HumanML3D dataset dir
        Uses: common/hml263.py, common/dataset.py,
              pose_estimation/mhr_to_hml263_pipeline.py

Step 3b (optional): Build speed-variant dataset from cached positions
    └── dataset_video/build_speed_dataset.py → HumanML3D dataset dir
        Retimes each mdm_cache segment to fast/normal/slow (51/96/180 frames)
        plus a conditional variant (3× slower while wrist above shoulder),
        captioned with matching speed language for speed-conditioned fine-tuning

Step 3c (optional): Graft the left-arm motion onto a standing body
    └── graft_standing_dataset.py → dataset/custom1_standing/
        Splices each custom1 clip's left collar/shoulder/elbow/wrist rotations
        into one static standing body_pose sampled from the base checkpoint and
        re-encodes with process_file (49 frames/clip); texts, splits and stats
        are copied from custom1 unchanged, so a fine-tune from the base
        checkpoint no longer learns the seated posture

Step 3d (optional): Official-encoding re-encode of custom1 (and skeleton-only
                    control for step 3c)
    └── canonicalize_seated_dataset.py → dataset/custom1_seatedcanon/
        Re-encodes the unchanged seated custom1 motions through the same
        process_file pipeline, isolating the canonical-skeleton retarget from
        the seated→standing posture change.  This is the drop-in
        official-encoding replacement for custom1 (see the dataset provenance
        note below)

Step 3e (optional): Correction-clip dataset over RANDOMLY SAMPLED reaches
    (a) data_collection/dataset_auto_correction/generate.py → data/dataset_auto_correction/clips/
        conf/mpc_demo_low1.yaml supplies the body pose, MPC settings,
        cartesian.threshold, corrections.trigger_threshold and llm_cost.model;
        its `cartesian.goals` is NOT used and only the clavicle of its `arm:` is
        (manifest `clavicle`, inherited by every sampled start).  `--n_runs 0` writes
        only the base artifacts and lets the labeling UI plan each correction on
        demand; `--n_runs N` batches them.  Both give identical runs — each is
        seeded on (seed, index), not a streaming generator, with the draw order
        (scenario, then bound) as the contract.
        Per run, `ClipSource.sample_scenario` draws its OWN reach: `sample_arm_q`
        picks a start arm uniformly from START_FEATURE_RANGES (redrawn until it
        is inside DEFAULT_ARM_JOINT_LIMITS) and a second draw's wrist
        (`human.wrist_from_q`, spine3-relative) is the Cartesian goal.  Draws are
        rejected when the two wrists are closer than `min_goal_distance`
        (default 0.25 m, checked before any rollout), when the naive rollout
        misses the goal, or when the reach is shorter than trigger_window's low
        end; 10 attempts then RuntimeError.  `arm_q_from_features` resolves the
        over-determined flexion/abduction/elevation triple (via
        `human.q_from_features`, on the person's clavicle), so realized features
        differ from drawn ones — the draw is for coverage, not a target pose.
        Then: sample a hidden bound that run's naive rollout crosses — a
        `crossing_step` is drawn from `trigger_window` and the value drawn
        uniformly from the gap between the feature's running extremum over the
        earlier frames and its value at that step, so every frame before it has
        positive clearance, the crossing step is the first frame on the wrong
        side, and `first_violation_step` on the naive path (the accept test,
        which also sees the joint-limit term) lands at or shortly after it as
        the violation builds through the threshold; `peak_violation` records the
        naive path's worst violation of the bound.  Replan from the trigger
        under `HiddenCostTerm`, and write
        clip = 8-frame naive history prefix + W corrected frames.  The prefix is
        built with the same rule `planners/run.py` uses for the pinned inference
        prefix (left-padded by repeating frame 0 when trigger < 7), so clip frame
        7 is the state inference pins last.  Writes naive.npy + clip.npy +
        continuation.npy (the WHOLE oracle rollout, not just the window the clip
        keeps — the labeling UI shows the rest as context) + clip_features.csv per run and
        manifest.json with an EMPTY `caption` per run, each row carrying its own `goal` and
        `naive_file`; the manifest records the config path, and every stage rebuilds
        the person from it (`Human(pose=cfg.pose, arm=cfg.arm)`, no MDM env).  NO video:
        rendering was 3.5 MB of a 3.9 MB 32-clip set vs 436 KB without, so previews are
        drawn in the browser from the trajectories instead (`motion_frames` +
        `human.fk_positions_from_q`).
        `--max_angle_delta` (default 0.00125) overrides the config's
        action-sampling std and is the ONE knob for how big/fast a clip's motion
        is: it sets distance per frame, and a clip is a fixed frame budget, so
        halving it halves both speed and ground covered (0.0025 -> 85 fr reach,
        0.351 m wrist path per clip; 0.00125 -> 165 fr, 0.186 m, on the old fixed
        low1 start). Clip length and padding unchanged. `trigger_window` is now
        the range the bound's crossing step is drawn from, so it places the
        trigger rather than merely bracketing it; it counts
        naive frames so it scales with max_angle_delta: (12,100) at 0.00125,
        (6,50) at 0.0025 — sampled reaches vary (74-191 fr at the defaults), and
        `min_goal_distance` scales with it for the same reason.
        `clips_elbow500_s{1,2,3,4}` (2026-09-02; 125 runs each at seeds 1-4,
        `--max_angle_delta 0.0025 --trigger_window 6 50`, same `mpc_demo_low1.yaml`
        body and base pose as `clips_auto500_s{1,2,3,4}`) were generated with a
        since-removed rejection floor that redrew any run whose clip window moved
        the elbow less than 0.03 m on either the lateral or the vertical axis, so
        every clip has a captionable elbow direction (elbow net 0.143 m, wrist net
        0.242 m, 2.2x / 1.9x the default-paced clips; bound mix 295 upper / 205
        lower, 64% on `shoulder_internal_external_rotation` +
        `shoulder_flexion_extension`). Not reproducible from this tree's generate.py.
        REFUSES to generate into a directory that already holds a manifest — the
        manifest is rewritten wholesale, so that would blank its captions and
        orphan the labeling sessions under it.
    (b) label: `dataset_auto_correction/label.py` (Flask, default port 6768)
        forks a session per launch — `new_session_dir` writes
        <clips_dir>/session_<timestamp>/ with the base artifacts copied in, an
        empty manifest, `base_dir` provenance and the timestamp as its seed, then
        labels THERE, so a session never writes into the set it came from or into
        an earlier session.  Runs are seeded on (seed, index), so the fresh seed
        is what keeps two sessions off the same scenarios.  Clip sets from before
        per-run scenarios cannot be labeled or forked (no `clavicle`, no per-run
        naive) — only stage (c) still reads both layouts.  A session dir is
        self-contained: stage (b) reads it exactly like a clip set, and several
        combine into one dataset.  `--resume` labels into --clips_dir itself
        (point it at a session dir to carry on captioning it).  The UI
        shows ONE run at a time — three canvas projections animating the whole
        naive→correction motion, the sampled bound, residual violation, Prev/Next
        — and writes typed captions back into manifest.json.  A run holds a LIST
        of captions (`+ caption` / `✕`): the client sends every row on each save
        and the server stores the non-blank ones as `runs[i].captions`, so an
        emptied box is a deletion.  Draft caption appends `n` (1-5) VLM drafts as
        new rows rather than overwriting a box.  All n come from ONE completion,
        one per line: `DRAFT_N_INSTRUCTION` (appended when n > 1) asks for that
        many phrasings of the same change varying in expression AND level of
        abstraction, and `draft_lines` splits the reply, stripping numbering,
        bullets and quotes.  One call rather than n independent samples is what
        makes the phrasings differ deliberately instead of by sampling noise.
        Every piece of that draft path lives in `captioning.py`, shared with the
        headless `autolabel.py` in (b2), so the two label sets are drawn the same
        way.  The prompt behind it is editable in a panel, stored per session as the
        manifest's `caption_prompt` (defaults to `captioning.DRAFT_PROMPT`, the
        labeler's own one-image wording; `simulated_users.visual.PROMPT` still
        describes the image PAIR the evaluation-time verbalizer renders).  Next plans the run
        if it does not exist yet (`ClipSource.generate`, now a naive rollout AND
        an oracle one, ~5-20 s) and prefetches the one after it in a background
        thread, so Next normally returns in ~0.1 s.  The goal marker is the run's
        own sampled goal, so it moves between runs.  A _GEN_LOCK serializes rollouts (a click
        racing the prefetch waits for the same result instead of duplicating it)
        while a separate _FILE_LOCK guards manifest read-modify-write, so caption
        saves never block on a rollout.  `motion_frames`
        walks the naive rollout from frame 0 to the trigger then into the clip's
        corrected frames, so the branch is seen in context.  Three colour-coded
        phases: gray naive approach (frame 0 → trigger), BLUE the training clip
        (what the labeler captions), orange the rest of the oracle rollout as
        context for where the correction was still heading (clips end mid-reach by
        design).  The blue clip window is DRAGGABLE — by either end to resize or
        in the middle to slide — so a labeler can caption a later stretch of the
        rollout instead of the sampled default; release POSTs /clip, which re-cuts
        clip.npy and recomputes window_violation from the row's own bound with no
        replan.  The clip's pale head is the pinned prefix (conditioning, not
        described).  Boundaries are scrubber ticks and are named in the frame
        counter, plus a ghost of the trigger pose.  DRAFT CAPTION (POST /suggest)
        renders the currently selected window as ONE image with
        `ArmVisualizer.render_correction_summary` — three ortho panels of the POSED
        SMPL SURFACE (`SmplMeshCache.preview`, fitted once per session by `_mesh()`:
        a few seconds on the first draft, reused after), left arm orange at the
        window start, the arm alone in blue at its end (a whole second body would
        coincide everywhere else), wrist and elbow traces arrow-headed between them,
        depth-sorted and depth-shaded per panel — and sends it to
        `llm_cost.model` behind
        `DRAFT_PROMPT`, appending the reply as caption rows; the manifest is
        untouched until the normal blur save, `_SUGGEST_LOCK` serializes
        render+call, and it needs OPENAI_API_KEY (the tool's only network call,
        ~8 s).  The image stays as run_*/suggest.png.
        Reads the manifest (and its config, for the person) plus the per-run
        naive.npy/clip.npy/continuation.npy (~9-40 KB JSON per run), so it needs no
        MDM env or GPU.  Editing manifest.json by hand
        works identically.  Leave a caption empty to skip that run.
        `window_violation`
        is measured on the corrected window itself; `continuation_reach` is NOT
        — it describes the whole continuation, of which a clip keeps only
        `correction_frames` (median 46% on the 32-clip demo set, so 30/32 clips
        end mid-reach at a median 0.11 m from the goal).  Clips ending mid-reach
        is the intended shape: inference emits a `feedback.frames`-length
        correction that the MPC tracks before finishing the reach itself, so a
        clip teaches a steering nudge, not a completed reach.  On the
        demo goal every `elbow_flexion upper_bound` run fails to reach (the cap
        puts the goal out of geometric range) yet still carries as much arm
        motion as the reaching runs, so reach=false is a prompt to look, not a
        rejection.
    (b2) autolabel (instead of (b), or after it): `dataset_auto_correction/autolabel.py`
        runs the SAME draft path with no browser and no human — `autolabel_clip_set`
        walks the manifest and writes `--n_captions` (default 5) drafts straight
        into each run's `captions`.  It labels IN PLACE in `--clips_dir` (point it
        at a session dir if the base set's captions matter), skips runs that
        already have captions and rewrites the manifest after EVERY run, so it is
        resumable, interruptible and safe to re-run to top up a set.  The mesh fit,
        the VLM client and the `ClipSource` are per-set and built once.  The prompt
        is that set's own `caption_prompt` else `DRAFT_PROMPT`; `--prompt_from
        <clip set or session dir>` reuses the wording settled on elsewhere, and
        whichever is used is recorded in the labeled manifest.  Needs
        OPENAI_API_KEY + `llm_cost.model`; one call per run (~4 s) and each run's
        suggest.png is left behind, which is what to inspect when checking labels.
    (b3) augment_captions.py (optional, after (b)/(b2)): appends a second-person
        rewrite of every caption line to the manifest, in place, so one motion
        trains both registers.  Pure pronoun substitution (`second_person`), no
        LLM call — the drafts contain no first-person form other than my/me/I.
        Re-running is a no-op.  Registers end up ~50/50 where drafting alone
        leaves the set 100% first-person, which matters because a quarter of the
        evaluation utterances are second-person and CLIP separates "my" from
        "your" more than it separates "raise" from "lower".
    (b4) paraphrase_captions.py (optional, AFTER (c) on a templated build): text-only
        LLM paraphrase augmentation.  Templated lines are true by construction but
        span ~170 phrasings; this keeps them as the ground truth and, once per
        distinct line-set (554 in E500, 1071 in the 1100 set), asks a text-only
        LLM (`--model gpt-6-luna`) for `--n` (12) things a care recipient might say
        to ask for the same change.  Each paraphrase is gated with the builder's
        own `motion_facts.asserted` (no direction claim the sources do not make).
        (Templated builds encode uncaptioned runs since 2026-09-09, so a fresh clip
        set needs no autolabel pass first.)
        Output is a NEW dataset dir: `new_joint_vecs` symlinked to the source,
        Mean/Std/splits copied, texts = source + kept paraphrases, so a fine-tune
        on it isolates language coverage.  `correction_elbow500_paraphrased`
        (2026-09-09): 16214/17988 kept (90%), 3250 unique lines vs 157.
    (b5) tempo_captions.py (optional, AFTER (c) with `--retimes N`): the builder's
        retimed copies replay each clip's window at another rate (prefix
        untouched, clip length unchanged) and every motion's pace — wrist speed
        over the set's median clip's — goes to `paces.json`; this step asks a
        text-only LLM to rewrite each motion's lines in place so they also say
        how fast (everyday words, never quantified, near-usual paces returned
        unchanged), direction-gated like (b4), and REPLACES the lines.
        `correction_auto1850_vlm_tempo` (2026-09-28): 15 clip sets, 9249
        motions, 7568 with tempo text, +3.1 words on average.
    (c) data_collection/dataset_auto_correction/build_dataset.py → dataset/<name>/
        Each clip becomes ONE motion whose text file carries all of that run's
        captions, one per line (`run_captions`, falling back to the pre-list
        single `caption` field) — the HumanML3D convention for alternative
        wordings, sampled per epoch by the loader.
        `--clips_dir` takes SEVERAL directories (a clip set plus the sessions
        forked off it, e.g. `data/dataset_auto_correction/clips/session_*`); each carries
        its own manifest and base pose, and ids are handed out across the whole
        run, so separate labeling sessions merge into one training set.
        `--transplants N` augments each captioned clip with N copies replayed
        from RANDOM frames of that run's own naive rollout (`transplant_clip`:
        real arm history at that frame as the prefix, the clip's joint deltas as
        the window; sets captioned under the old single-scenario layout fall back
        to the manifest-level naive_file), decoupling a behaviour from the arm
        height it was labeled at —
        the coupling matters because inference inpaints the prefix.
        `transplant_is_valid` rejects draws that leave DEFAULT_ARM_JOINT_LIMITS
        or inflate the bounded feature past _MAX_AMPLIFICATION (3x, floored at
        0.05 rad); rejected draws are redrawn up to 20x.  Measured at
        --transplants 4 on 31 clips: 0 rejections, top-height-band clips 2 -> 57.
        Shape transfers exactly, absolute feature values do NOT — so captions
        must describe a behaviour, not a limit.
        Encodes each captioned clip with `smpl_arm_aa_seq_to_hml263_frames` — the
        same function inference uses for its prefix, so training clips and
        query-time prefixes share a body and encoding by construction — then
        un-normalizes (`raw = norm * (std + 1e-8) + mean`) to the raw
        `new_joint_vecs` convention.  K frames in → K feature frames out (the
        encoder duplicates the last frame to absorb process_file's N→N−1 drop).
        Reuses `write_text_file` and `write_splits` from common/dataset.py.
        `--consistent_captions` (off by default, so the original build is
        unchanged) reconciles text with motion before encoding: `motion_facts`
        signs all SEVEN quantities over the described window (wrist and elbow
        world x/y/z at ±0.02 m and elbow flexion at ±0.05 rad, frame n_prefix−1
        to the last frame), lines whose direction words contradict a sign — or
        assert a direction on an axis the clip barely moves along — are dropped,
        and `rebalance_vertical` then duplicates down
        lines until the up:down LINE ratio matches the up:down MOTION ratio
        (duplicating, not capping, because the loader draws one line per motion
        per epoch, so a repeated line is simply drawn more often).  A run whose
        every line contradicts keeps its least-contradictory one — a motion with
        no text is not trainable.  Measured on clips_auto100: the captioner says
        up:down 2.27:1 where the wrists move 46 up / 40 down / 14 flat.
        Every accepted TRANSPLANT is then re-filtered against its OWN measured
        motion (`transplant_captions`): the joint deltas land differently from a
        different base pose, so a non-zero world axis flips sign on 6-20% of
        copies (flexion never does), which used to leave 10% of a copy's
        inherited lines false of it.
        `--templated_captions` (also off by default) replaces the labeled text
        rather than filtering it: every motion, transplants measured on their
        own landing, gets `templated_captions.py`'s short single-axis lines
        written from its own facts — one imperative per live axis in both
        grammatical persons, one two-clause join of the two largest axes, two
        synonym paraphrases of the largest, ≤10 words each — still passed
        through `consistent_captions` so a template that stops agreeing with the
        word table shows as a dropped line.  It supersedes
        `--consistent_captions`, whose filtering and rebalancing generated lines
        already do by construction.

    (d) dataset_replay_mix/build_dataset.py (optional, AFTER (c)): the built
        correction set + HumanML3D's train split in one dataset of symlinks, the
        corrections repeated (`--repeats 9` ~ 1:1 for the 1100-clip sets), so a
        fine-tune rehearses MDM's pretraining distribution instead of forgetting it.
        HumanML3D itself is rebuilt from AMASS on DATA_DIR (`humanml3d_build/`).

Step 4: Fine-tune MDM
    └── motion-diffusion-model/train/train_mdm.py
        (or train_leftarm.py for left-arm-specific training)

Step 5: Generate with fine-tuned model
    └── sample_leftarm.py / mdm_api.py
```

**From real video (alternative Step 1–3):**
```
Videos → pose_estimation/_inference_worker.py (detectron2 + SAM → SMPL .npz)
       → pose_estimation/mhr_to_hml263_pipeline.py → HML263 features
       → dataset_video/build_dataset.py → dataset
```

> **Camera→world handedness:** `pose_estimation/_inference_worker.py` converts SAM-3D-Body's
> right-handed OpenCV camera keypoints (Y-down) to world (Y-up) by negating
> **Y and Z** (180° about X). Negating Y alone mirrors body chirality (fixed
> 2026-06-29). Any `data/mdm_cache/*` or `new_joint_vecs/*` collected before that
> fix is mirrored and must be regenerated. See
> `.claude/POSE_REPRESENTATION_AUDIT.md` §6.

> **HML263 encoding (2026-07-07):** `positions_to_hml263` now delegates to the
> **official** HumanML3D `process_file` (MDM submodule) — `uniform_skeleton`
> retargeting onto the t2m skeleton, quaternion IK for 6D rotations,
> heading-local forward-difference velocities, squared-velocity foot contacts.
> It returns **N-1** feature frames for N position frames. The custom feature
> assembly (min-rotation identity-root IK, world-frame backward-difference
> velocities) is gone; `smpl_params_to_hml263` / `smpl_params_to_positions`
> were deleted (dead). `dataset_video/build_dataset.py` now caches `(N, 22, 3)` positions
> (not features) in version-tagged files (`_CACHE_VERSION`), clamps sequence
> length at the positions level, and applies augmentation noise to arm features
> only. Start poses (`demo_pose.pt`) created with the old encoder should be
> regenerated before the next fine-tune.

> **HML263 decoding (2026-07-09):** the official encoding above stores 6D
> rotations relative to the **t2m reference skeleton** (arms hanging down),
> not this repo's SMPL T-pose — so the 6D block can no longer be read as
> repo-convention `body_pose`. `hml263_to_smpl_body_pose` /
> `hml263_batch_to_smpl_body_pose` now decode via `recover_from_ric`
> positions + minimum-rotation IK (the direct 6D read produced ~90° arm
> errors on officially-encoded poses), and `smpl_arm_aa_to_hml263_frame`
> re-encodes the patched frame with the official `positions_to_hml263`
> instead of writing repo-convention 6D features in place. Note the official
> encoder re-faces the body to Z+ from hips+shoulders, so re-encoding a frame
> whose arm moved shifts the canonical heading slightly.

> **Multi-frame prefixes (2026-08-09):** `smpl_arm_aa_seq_to_hml263_frames`
> encodes a `(K, 3, 3)` arm history as `(K, 263)` in a **single**
> `positions_to_hml263` call, so the velocity blocks (`[0:3]`, `[193:259]`)
> carry the real arm motion instead of the ~0 a stack of independently encoded
> static frames would give. `smpl_arm_aa_to_hml263_frame` is the `K = 1` case
> and delegates to it. `process_file` Gaussian-smooths the hips+shoulders
> heading along the clip (`sigma = 20` frames), so a `K << 20` prefix gets one
> clip-averaged heading while the single-frame pin gets its own pose's heading;
> since that heading is arm-dependent, the last prefix frame sits a pure yaw
> away from the static pin (0.13 rad / 0.08 m at the wrist for a 0.5 rad
> shoulder sweep) with root position and body pose unchanged. The shared
> heading is what keeps the prefix's encoded velocities pure arm motion rather
> than spurious body yaw. Compare against the single-frame pin on decoded
> positions after yaw alignment, not on raw channels.

> **How many frames to pin — measured (2026-08-09).** `N_PREFIX_FRAMES` is the
> single biggest lever on the frame-0 seam teleport. Sweep: demo pose, 4
> prompts, 2 arm anchors along the nominal rollout, 16 seed-locked samples,
> steering off, seam = left-wrist jump at frame `K-1 → K`.
>
> | K | `lr1e7_10k@9250` | `lowlr_v1@1250` |
> |---|---|---|
> | 1 | 0.2333 | 0.2749 |
> | 3 | 0.1261 | 0.2633 |
> | 5 | 0.1062 | 0.2080 |
> | 8 | **0.0998** | **0.1937** |
> | 12 | 0.1052 | 0.1961 |
>
> Seed-paired against the `K = 1` control on `@9250`: median −0.133 m at
> `K = 8`, 95% of samples improve. Saturates at `K = 8`; past it wrist rise
> decays (0.352 → 0.292 at `K = 12`) as pinned frames eat the 50-frame clip.
> Laterality (mean) is unharmed, 0.93–0.98.
>
> **Prefix content is irrelevant — length is the mechanism.** Prefix spacing is
> invariant (`K = 5`: 0.1062 / 0.1074 / 0.1088 for 0.01 / 0.05 / 0.10 rad
> between frames) and a *fully static* prefix of K identical frames ties the
> real history (`K = 8`: 0.0978 vs 0.0998; paired −0.140, 96% improve). One
> pinned frame is too weak to bind the sampler; a `(K, 263)` static prefix
> builds **bit-identical** sampler tensors to a `(263,)` pin with
> `N_PREFIX_FRAMES = K`, so no `prefix_stride` knob is warranted.
>
> **Implemented contract (2026-08-09).** `N_PREFIX_FRAMES = 8`, and the prefix
> is *generation-time conditioning only*:
>
> - **Additive frames.** A request for `n` frames samples `n + K - 1`
>   (`_resolve_total_frames`, which raises past the 196-frame limit), so
>   `feedback.frames` still means *returned* frames.
> - **Generator-side stripping.** `generate_left_arm_position_samples` (and
>   `generate_positions` on top of it) returns frames `[K-1:]` of the decoded
>   motion, so frame 0 is the last pinned frame — the configuration the arm is
>   in now — and no consumer (playback cutoff, `set_mdm_goal`, UQ clustering)
>   ever sees the prefix. Strip **after** `recover_from_ric`: raw HML263 root
>   features are frame-to-frame velocities integrated from frame 0. The
>   `save_path` MP4 still shows the full clip, prefix included.
> - **History prefix everywhere.** `run.py::handle_correction`, the demo
>   runner (`Session.generate`) and the evaluation `MdmGrounder` ask for
>   `prefix=True`: `MotionGenerator.start_pose` builds the prefix from the
>   last `K` states of `human.history` via `build_prefix_from_arm_history`
>   (left-padded when the history is shorter). This matches the fine-tuning
>   clips, whose prefix is the arm's real history before the correction
>   (`dataset_auto_correction/build_dataset.py`). Measured as a tie with static
>   on the planner path. `run_grounding.py` grounds from `OracleCase.history`
>   (the naive or nominal frames up to `q_feedback`), so its cases carry the
>   same prefix; `--static-prefix` (`MdmGrounder(history_prefix=False)`) pins
>   the feedback pose repeated, how every grounding result before 2026-10-29
>   was sampled. `prefix=False`, a `(263,)` pose that `build_prefix_tensor`
>   expands to a static prefix, is still accepted by `start_pose`.
> - **One prefix length everywhere.** `build_prefix_tensor` rejects a 2-D
>   `start_pose` whose length is not `N_PREFIX_FRAMES`, because the steering
>   cost slice `torch_features.py` `ric[:, N_PREFIX_FRAMES:]` reads the same
>   constant. `train_leftarm.py` uses it as the `--n_prefix` default, so raising
>   it also changes what future fine-tunes pin (preview samples only).
>
> End-to-end on `customv3_fixed/model000750500.pt` (the default at the time;
> superseded 2026-08-09, so these figures predate the checkpoint switch)
> (`mpc_detour.yaml`, "raise my left arm", 500-sample UQ): the correction's
> frame 0→1 wrist jump is 0.057 m — 3× a normal frame step, against 0.74 m
> (184×) for the same prompt/anchor/seed at `K = 1`. Frame 0 lands 0.042 m from
> the executed configuration, which is the HML263 re-encode round-trip (3.9 cm),
> not a hand-off gap.

> **Dataset encoding provenance (2026-08-09):** two HML263 encodings exist on
> disk and they are not interchangeable.
>
> | Dataset | Encoding | Notes |
> |---|---|---|
> | `dataset/custom1` | **old** homegrown (built 2026-06-29) | 44 clips, `(50, 263)`; non-rigid bones (collar→shoulder ≈ 0.081 m, varying), old rotation conventions, constant foot contacts. Training data of `save/customv3_fixed/model000750500.pt`, the default checkpoint until 2026-08-09 |
> | `dataset/custom1_seatedcanon` | **official** `process_file` | Same 44 clips/captions/splits, `(49, 263)`; the drop-in official-encoding training set, and training data of the **current default** `save/custom_seatedcanon_lr1e7_10k/model000759250.pt` (`consts.py`). Re-encode fidelity: spine3-relative wrist deviation mean 3.9 cm / max 7.4 cm (canonical-skeleton retarget); pelvis stays seated (0.597 m → 0.656 m) |
> | `dataset/custom1_standing` | **official** `process_file` | Same arm motions grafted onto a standing body — changes posture *and* skeleton |
> | `dataset/correction_demo1` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-08-18 from the hand-labeled correction clips: 31 captioned clips x (1 + 4 transplants) = 155 motions, 50-68 frames, 123 train. **One caption for the whole set** (`"raise my arm a bit"`) — deliberate, so one prompt yields behaviourally different corrections. Training data of `save/correction_demo1_lr1e7_10k` and `save/correction_demo1_lr1e5_5k` |
> | `dataset/correction_auto100` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-08-27 from `data/dataset_auto_correction/clips_auto100`, the VLM-auto-labeled set: 100 captioned clips x (1 + 4 transplants) = 500 motions, 50-64 frames, 400 train, 0 transplant rejections. Unlike `correction_demo1` each clip carries its **own** sampled start/goal/bound and ~5 VLM captions (2495 caption lines, 464 unique), so the set is text-steerable rather than one-prompt: left-wrist dy over the described window splits 242 up / 234 down / 24 flat. Clip motion 0.0036 m/frame, 0.198 m per clip, cross-clip wrist spread 0.287 m. Training data of `save/correction_auto100_lr1e5_5k` |
> | `dataset/correction_auto100_v2` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-09-02 from `data/dataset_auto_correction/clips_auto100_v2` — the same 100 clips, re-captioned rather than re-collected. Same 500 motions and splits; only the text differs. `augment_captions.py` added a second-person rewrite of every line (498 lines, so registers split ~50/50 where the original set was 100% first-person, a gap CLIP scores wider than *raise* vs *lower*), then `build_dataset.py --consistent_captions` dropped the lines whose direction words the clip's own wrist does not follow and duplicated down lines to match the motion ratio: 4510 lines, 718 unique, up:down 1.15 (was 2.32) against a 46:40 motion split, left:right 0.79 (was 0.65) against 33:45. Vertical words that agree with the encoded motion: 95.5%, from 80.3% |
> | `dataset/correction_auto600_templated` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-09-02 from the same five clip sets, same seed and `--transplants 2`, with `--templated_captions` instead of `--consistent_captions`: the `new_joint_vecs` and the 1440/180/180 splits are **byte-identical** to `correction_auto600_grounded` (verified 1800/1800), so the pair isolates caption style from data. 1800 motions, 24058 lines / **153 unique** (grounded: 9862 / 2007) at 13.4 lines per motion, max 9 words, registers 12921 first / 11137 second (the gap is the one-per-motion two-clause line, written first-person), up:down 1.04 against a 1.09 motion ratio, left:right 0.76 against 0.79 (grounded: 0.65). 95 lines dropped by the fact gate, all on the 19 motions measuring dead-band on every axis, where the generator names the largest axis anyway and the gate cuts it to one line. **Outcome** (checkpoint-adherence benchmark, since removed; 8 poses x 88 instructions x 100 samples): check_rate 0.516 +/- 0.010 at guidance 2.5 against the grounded run's 0.510 and the deployed checkpoint's 0.541, but "Lower my hand." adherence 0.460 against 0.144 / 0.318 and "Lift my hand up." 0.824 against 0.990 / 0.955 — the up-bias is what short single-axis text fixes. Best of all checkpoints at guidance 7.5 (0.589) and 10 (0.601), and the only one whose sample spread survives strong guidance (0.070 at g10 vs 0.048 grounded), so the direction gain is not mode collapse. Used as the START of the best 600-clip recipe found: 2419 more steps on `correction_auto600_grounded` on top of it (`correction_auto600_templated_then_grounded_5k/model000767500.pt`) reaches 0.529 +/- 0.012 at g2.5 — indistinguishable from the deployed checkpoint (paired -0.011 +/- 0.008, p 0.18) and +0.013 +/- 0.006 (p 0.02) over templated alone — and tops every checkpoint on the 16 real verbalizer utterances (0.600 at g2.5, 0.695 at g10). Running that grounded phase the full 5000 steps undoes it (0.494, up-down d 0.61 from 1.46), so stop it early |
> | `dataset/correction_auto200_s5` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-09-08 from `data/dataset_auto_correction/clips_auto200_s5`: 200 fresh clips at the default pacing, seed 5, `mpc_demo_low1.yaml`, captioned image-only by `autolabel.py --n_captions 5` then given the second register by `augment_captions.py` (629 lines added). The `correction_auto100_v2` recipe, `--transplants 4 --consistent_captions`: 999 motions (1 transplant rejected), 799/100/100 split; base clips 1629 -> 1478 lines (123 duplicated, 10 fallbacks), up:down 396:461 over 79:92 motions; 799 transplants re-filtered, 328 lines dropped, 49 (6.1%) fallbacks. Training data of `save/correction_auto200_s5_from_deployed_8k` (8000 steps continuing the deployed `correction_auto100_lr1e5_5k/model000755051.pt`, lr 1e-5) |
> | `dataset/correction_auto600_grounded` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-09-02 from five clip sets on one body and base pose: `clips_auto100_grounded` (the 100 `clips_auto100` clips re-captioned) plus `clips_auto500_s{1,2,3,4}` (125 runs each at seeds 1-4, same `mpc_demo_low1.yaml`). 600 clips x (1 + 2 transplants) = **1800 motions**, 50-64 frames, 1440/180/180 split, 0 transplant rejections. Captioned by `autolabel.py --grounded --n_captions 6`: 3585 of 3600 lines survived the captioner's own fact check (99.6%), 1 clip needed a second request, min 4 lines per clip. `--consistent_captions` therefore dropped nothing on the base clips (0 dropped / 0 duplicated / 0 fallbacks) and did all its work per transplant — 893 of the 1200 copies' inherited lines dropped, 21 copies (1.8%) down to their least-contradictory line. 9862 lines / 2007 unique, registers 50/50, up:down 1.08 against a 1.09 motion ratio, left:right 0.65 against 0.79; base-clip wrist dy 280 up / 240 down / 80 flat, and elbow dy inside the dead band on 49.7% of clips (dx 46.3%). Vertical words that agree with the ENCODED wrist travel: 99.7%. 7 clips measure dead-band on every axis, so ~10 of their lines are meta-commentary rather than speech |
> | `dataset/correction_elbow500_templated` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-09-02 from `clips_elbow500_s{1,2,3,4}` with `--transplants 2 --templated_captions`: 500 clips x (1 + 2 transplants) = **1499 motions** (one transplant rejected), 1199/150/150 split, 23743 lines / **157 unique**. Exists because every checkpoint trained on the 600 default-paced clips has ~ZERO text control of the elbow — up/down flip d ~ 0, elbow categories 0.2-0.7 (the prior, not the words) — since half those clips move the elbow less than the 0.02 m dead band and no caption in them could name an elbow direction. Here the generator's floor guarantees it: 27.5% of the lines name an elbow direction (in/out/up/down). Grounded twin `dataset/correction_elbow500_grounded` (same motions, `autolabel.py --grounded` text, 8480 lines / 1570 unique, 34.6% elbow-direction) exists but is **not** trained on. Training data of `save/correction_elbow500_templated_lr1e5_12k/model000762070.pt` (12000 steps, loss 0.0161 -> 0.0096). **Outcome: the BEST checkpoint on every headline number** (checkpoint-adherence benchmark, since removed; 8 poses x 88 instructions x 100 samples): check_rate 0.550 +/- 0.010 at guidance 2.5 against the deployed 0.541 / templated600 0.516, 0.612 +/- 0.018 at g7.5 and 0.605 +/- 0.019 at g10 (deployed 0.560 / 0.551) — the first checkpoint to beat the deployed one at the DEFAULT guidance as well as at 7.5-10 (paired: vs templated600 +0.034 +/- 0.005 p<1e-4, vs deployed +0.009 +/- 0.006 p 0.15 at g2.5 and +0.052 / +0.054 p 0.002 at g7.5 / g10). It keeps the templated down-fix ("Lower my hand." 0.540 vs 0.460 / 0.318), has the widest clouds of any run (spread 0.116 at g2.5, 0.075 at g10 vs the deployed 0.084 / 0.052 — so not mode collapse) and the best flexion separation anywhere (bend-straighten d 0.83 at g7.5-10). Elbow up-down d 0.28 / 0.49 / 0.58 (g2.5 / 7.5 / 10) — better than every 600-clip run but far short of E1100's. Inherits the templated caption hole: "Move my hand forward." per-check 0.11 at g7.5 |
> | `dataset/correction_auto1100_templated` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-09-02 from the five `correction_auto600_*` clip sets PLUS `clips_elbow500_s{1,2,3,4}`, same `--transplants 2 --templated_captions`: 1100 clips -> **3299 motions**, 2639/330/330 split, 47744 lines / 167 unique, 22.2% of them naming an elbow direction. It is **not** a concatenation of the two smaller builds: the 1499 elbow motions reappear byte-identical (1461/1461 distinct arrays), but merging a fourth clip source shifts the transplant anchor stream, so the old clips' 1200 transplants land on different naive frames (639 of `correction_auto600_templated`'s 1769 distinct arrays survive = the base clips plus a few coincident redraws) and every id is renumbered — so this is a fresh build, not an append. Grounded twin `dataset/correction_auto1100_grounded` (18364 lines / 2959 unique, 29.3% elbow-direction) exists but is **not** trained on. Training data of `save/correction_auto1100_templated_lr1e5_26k/model000776650.pt` (26500 steps in 38.4 min, loss 0.0155 -> 0.0085). **Outcome: the first checkpoint with real text control of ELBOW POSITION.** The elbow up-down flip d — how far apart it puts "Lift my elbow up." and "Lower my elbow." — is 0.86 at guidance 2.5 and 1.42 at g10, against 0.13-0.19 / 0.33-0.65 for EVERY earlier checkpoint (which were reading the pose prior, not the words), and it is the best hand-axis separator too (up-down 3.07, left-right 1.16 at g10); "Lift my elbow up." per-check 0.38 -> 0.83 at g2.5 and "Move my elbow out." 0.30 -> 0.71 at g10. check_rate 0.545 +/- 0.012 at g2.5 (paired vs templated600 +0.029 +/- 0.007 p<1e-4, vs the deployed checkpoint +0.004 +/- 0.009 p 0.63 = a tie), 0.588 at g7.5 and 0.597 at g10. **The cost is flexion**: bend-straighten d goes NEGATIVE (-0.11 at g2.5, -0.57 at g10) — the elbow-rich clips are 64% upper-arm-swing bounds, so "bend"/"straighten" lost signal while the position axes gained it. **The old 600 clips no longer pay for themselves**: `correction_elbow500_templated` alone (less than half the data, 12000 steps) matches or beats it at every guidance and is never significantly worse (E1100 - E500 = -0.005 +/- 0.006 p 0.46 at g2.5, -0.025 +/- 0.015 at g7.5, -0.009 +/- 0.017 at g10), so prefer the 500-clip run unless the elbow up-down d is what you need |
> | `dataset/correction_elbow500_paraphrased`, `dataset/correction_auto1100_paraphrased` | same motions as the templated twins (symlinked `new_joint_vecs`, identical splits) | Built 2026-09-09 by `paraphrase_captions.py --n 12`: texts = templated lines + LLM paraphrases that pass the direction-word gate. E500: 3250 unique lines (was 157). Training data of `save/correction_elbow500_paraphrased_lr1e5_12k` and `save/correction_auto1100_paraphrased_lr1e5_26k` (overnight chain `outputs/mdm_overnight_20260909/`, results in its `grounding_*/summary.csv`) |
> | `dataset/correction_auto1100_vlm` | `smpl_arm_aa_seq_to_hml263_frames` (the query-time encoder) | Built 2026-09-15 as the pure-VLM control for the paraphrased run: the deployed checkpoint's nine clip sets (`clips_auto100`, `clips_auto500_s{1..4}`, `clips_elbow500_s{1..4}`) copied to `clips_*_vlm` with captions blanked and recaptioned by `autolabel.py --n_captions 5` (stock `DRAFT_PROMPT`, gpt-5.6-luna, ~$1 for 1100 calls), no fact filter, no second-person augmentation, then `build_dataset.py --transplants 2` with no caption flags. 3300 motions (0 rejections), 2640/330/330 split, 16500 lines / 2729 unique, 5.3 words per line, ~59% first person. The 1100 base motions match the templated/paraphrased builds but the transplant draws do not (1187 shared arrays), so it is same-clips-different-text, not byte-identical motions. Training data of `save/correction_auto1100_vlm_lr1e5_26k` |
> | `dataset/correction_elbow1000_templated`, `dataset/correction_elbow1000_paraphrased` (and the `elbow2000_*` pair over `s{1..16}`) | `smpl_arm_aa_seq_to_hml263_frames` | Built by the 2026-09-09 chain (rebuilt 11:38 after the fix that lets templated builds encode uncaptioned runs — the first builds held only the 500 captioned clips) from `clips_elbow500_s{1..8}`: s5-6 repeat the E500 cell at new seeds, s7 uses `--max_angle_delta 0.00375 --trigger_window 4 33`, s8 `0.005 --trigger_window 3 25` (pacing diversity), all with the since-removed 0.03 m elbow-travel floor; `--transplants 2 --templated_captions`, then paraphrased: elbow1000 = 2995 motions / 4241 unique lines, elbow2000 = 5994 motions / 5374 unique lines. Training data of `save/correction_elbow1000_paraphrased_lr1e5_24000` (best arc progress 0.619 on the 80-case `clips_auto200_s5` grounding eval) and `save/correction_elbow2000_paraphrased_lr1e5_48000` (0.589 but violation 0.022 / acceptable 0.63). Full table in README §fine-tune results |
>
> Query-time pinned frames (`smpl_arm_aa_to_hml263_frame`) are **always**
> official-encoding — it re-encodes through `process_file`, so its output is
> official-convention no matter what the base frame was. Patching a training
> frame's own left-arm angles back in therefore measures the training/query
> encoding gap directly (44 clips, frame 0, normalized space):
>
> | rot6d `[67:193]` | `custom1` | `custom1_seatedcanon` |
> |---|---|---|
> | block L2 | 16.25 (worst 18.50) | 0.196 (worst 0.637) |
> | RMS / max | 1.45 / 4.90 | 0.018 / 0.086 |
> | arm slots only (16/18/20) RMS / max | 1.98 / 4.34 | 0.0002 / 0.0006 |
>
> The former default `customv3_fixed` therefore could not read the arm
> rotations it was conditioned on; only checkpoints fine-tuned on
> official-encoding data (`custom1_seatedcanon` / `custom1_standing`) receive
> pinned frames on-manifold. **Resolved for the deployed path on 2026-08-09**:
> the default is now `custom_seatedcanon_lr1e7_10k/model000759250.pt`, trained
> on `custom1_seatedcanon`. **Use `custom1_seatedcanon`, not `custom1`, for any
> new fine-tune.** (The `[0:3]` / `[193:259]` velocity blocks and `[259:263]`
> contacts always differ — the encoder duplicates a static pose — and RIC-Y
> picks up a constant floor-grounding offset; those are by construction.)

> **Checkpoint training bodies (2026-08-10).** Each fine-tune saw exactly one
> rest-of-body pose, and **`args.json` does not record which** — it says
> `dataset: humanml` for every run, because the fine-tune runner symlinks the
> chosen dataset into `dataset/HumanML3D` and restores it on exit. `--start_pose`
> / `--n_prefix` / `--body_mode` are consumed before MDM's parser and are not
> saved either. This table is therefore the only durable record; **update it
> when you train anything.** Bodies measured at frame 0 of every clip:
>
> | checkpoint(s) | training set | body | pelvis y | knee flex | spread |
> |---|---|---|---|---|---|
> | `humanml_enc_512_50steps/model000750000.pt` | upstream HumanML3D (not on disk here) | all poses, no fixed body | — | — | — |
> | `customv2`, `customv3_fixed` | `dataset/custom1` (old encoding) | seated | +0.597 | 95° ± 6 | 0.022 m |
> | `custom_seatedcanon_lowlr_v1`, `_truelr1e5`, **`_lr1e7_10k`** | `dataset/custom1_seatedcanon` | seated | +0.656 | 95° ± 6 | 0.043 m |
> | `custom_standing_v1` | `dataset/custom1_standing` | standing | +0.933 | 9° ± 0 | 0.014 m |
> | `correction_demo1_lr1e7_10k`, `correction_demo1_lr1e5_5k` | `dataset/correction_demo1` | seated (MPC rig base pose) | +0.599 | 91° ± 0 | 0.000 m |
> | `correction_auto100_lr1e5_5k` | `dataset/correction_auto100` | seated (MPC rig base pose — **identical** to `correction_demo1`) | +0.599 | 91° ± 0 | 0.000 m |
> | `correction_auto200_s5_from_deployed_8k` | `dataset/correction_auto200_s5`, resumed from the deployed `correction_auto100_lr1e5_5k` weights and optimizer | seated (MPC rig base pose, `mpc_demo_low1.yaml`) | +0.599 | 91° ± 0 | 0.000 m |
> | `correction_auto600_grounded_lr1e5_15k`, `correction_auto600_templated_lr1e5_15k`, `correction_auto600_templated_then_grounded_5k` | the `dataset/correction_auto600_*` builds | seated (MPC rig base pose, `mpc_demo_low1.yaml`) | +0.599 | 91° ± 0 | 0.000 m |
> | `correction_elbow500_templated_lr1e5_12k`, `correction_auto1100_templated_lr1e5_26k` | `dataset/correction_elbow500_templated` / `dataset/correction_auto1100_templated` | seated (same MPC rig base pose — the elbow clip sets reuse `mpc_demo_low1.yaml`) | +0.599 | 91° ± 0 | 0.000 m |
> | `speed_v1` … `speed_v8_*` | speed datasets (built into the `dataset/HumanML3D` slot) | HumanML3D bodies | — | — | — |
| `correction_elbow500_paraphrased_lr1e5_12k` (+ `_24k`, `_48k`: the same set trained 2x/4x longer — the chain's mis-built elbow1000/2000 runs, renamed), `correction_elbow500_templated_lr1e5_12k_local`, `correction_auto1100_paraphrased_lr1e5_26k/model000776650.pt` (deployed 2026-09-09 to 2026-09-16), `correction_elbow1000_paraphrased_lr1e5_24000`, `correction_elbow2000_paraphrased_lr1e5_48000` | the 2026-09-09 `*_paraphrased` builds / templated E500 retrained locally as the control | seated (MPC rig base pose, `mpc_demo_low1.yaml`) | +0.599 | 91° ± 0 | 0.000 m |
| **`correction_auto1100_vlm_lr1e5_26k/model000765000.pt` (15k of 26500 steps; deployed 2026-09-16 to 2026-11-17; the MDM `save/` dir is a symlink into `DATA_DIR/mdm_save`, so no copy is needed)** | `dataset/correction_auto1100_vlm` (pure-VLM captions), fine-tuned 2026-09-15 with the paraphrased run's recipe; the 5k/10k/15k/20k/25k/26.5k checkpoints were all scored on the 80-case grounding eval (`outputs/vlm_dataset_20260915/`): alignment 0.13 / 0.31 / **0.43** / 0.28 / 0.33 / 0.35, so 15k was picked | seated (MPC rig base pose, `mpc_demo_low1.yaml`) | +0.599 | 91° ± 0 | 0.000 m |
| `speed_v9_scalar` | speed dataset, `--caption_style none` + `--speed_cond` scalar channel | HumanML3D bodies | — | — | — |
| `correction_auto1100_vlm_hml50_lr1e5_20k` (5k/10k/15k/20k + final 771134) | `dataset/correction_auto1100_vlm_hml50` (`dataset_replay_mix`, `--repeats 9`): `correction_auto1100_vlm` + HumanML3D's 23384 train motions ~1:1, batch 16, lr 1e-5, 20k steps (2026-10-17) | mixed: the seated MPC rig base pose on correction clips, every HumanML3D body on replay clips | — | — | — |
| `correction_auto1100_vlm_hml50_lr1e5_40k` (25k/30k/35k/40k + final 791134) | the same `correction_auto1100_vlm_hml50` run resumed from its `model000770000.pt` with optimizer state, 20k more steps (2026-10-20 recipe search R2; 30k trails deployed on held-out grounding by ~0.07–0.08 over 8 seeds) | mixed, as above | — | — | — |
| `correction_auto1100_vlm_hml50_from_deployed_10k` (2.5k/5k/7.5k/10k + final 777077) | deployed `correction_auto1100_vlm_lr1e5_26k/model000765000.pt` continued on `correction_auto1100_vlm_hml50` for 10k steps, lr 1e-5, fresh optimizer (that run saved no `opt` file) (2026-10-20, R3; 2.5k = `model000767500.pt` matches deployed's direction and arc progress over 8 seeds and keeps the HumanML3D prior, but its menus are 0.05 less diverse) | mixed, as above | — | — | — |
| `correction_auto1100_vlm_hml50_from_deployed_dense` (every 250 steps to 3k) | R3's recipe with dense saves (R5; bit-identical to R3 at 2.5k). 1750 = `model000766750.pt` is the earliest checkpoint whose prior passes | mixed, as above | — | — | — |
| `correction_auto1100_vlm_mix75_from_deployed_dense` (every 250 to 5k) | deployed continued on `correction_auto1100_vlm_hmlmix` with `--correction_fraction 0.75`, lr 1e-5 (R6; prior passes from 1750) | mixed, as above | — | — | — |
| **`correction_auto1100_vlm_hml50_from_deployed_lr3e6_dense` (every 250 to 6k)** | deployed continued on `correction_auto1100_vlm_hml50` at lr 3e-6 (R7). **4750 = `model000769750.pt`, the closest prior-preserving model to deployed: same direction, arc progress, violation and acceptable rate over 8 held-out seeds; menus 0.023 less diverse** | mixed, as above | — | — | — |
| `correction_auto1100_vlm_mix90_from_deployed_dense` (every 250 to 5k) | deployed continued with `--correction_fraction 0.9`, lr 1e-5 (R8); the prior never passes within 5k steps | mixed, as above | — | — | — |
| `correction_auto1100_vlm_from_deployed_corrections_only` (every 250 to 1750) | control C1: deployed continued on `correction_auto1100_vlm` alone, lr 1e-5; prior stays collapsed | seated (MPC rig base pose) | +0.599 | 91° ± 0 | 0.000 m |
| **`correction_auto1100_vlm_hml50_tagged_srcnull_from_deployed` (every 500 to 4500; OOM-killed at ~4.7k) + `_cont` (resumed with optimizer state, 5000–13500 + 13558)** | U1 (2026-10-21, rounds 14–15): deployed continued on `dataset/correction_auto1100_vlm_hml50_tagged` (`dataset_replay_mix --tag "sks "`) with `train_leftarm.py --uncond_tag "sks " --tag_null --strip_tag`, lr 1e-5: per-source text dropout, the tag only marks replay clips. **2000 = `model000767000.pt` matches deployed on direction, arc progress and menu diversity over 8 held-out seeds and keeps the HumanML3D prior under MDM's standard sampling (R@3 0.719 / FID 0.57 / seated 0.092, three-seed means)**; 6000 (picked by the prior sampled against "sks") loses direction and arc progress | mixed: seated corrections, every HumanML3D body on replay clips | — | — | — |
| `correction_auto1100_vlm_hml50_tagged_srcnull_from_deployed_seed11` (every 500 to 12000 + 12077) | U1r: the same recipe with training seed 11, trained on Slurm; 2000 = `model000767000.pt` is its round-15 pick (prior 0.715 / 0.77 / 0.093) — trails the deployed checkpoint (direction −0.078, arc progress −0.130 over 8 held-out seeds). Seed 12: `…_srcnull_from_deployed_seed12`, pick 3000 = `model000768000.pt` (−0.065 / −0.075). Pooled over the three seeds the recipe matches deployed's recipe (corrections only, seeds 10/11/12 = `correction_auto1100_vlm_lr1e5_26k` and `_seed11`, `_seed12`) only marginally: direction −0.022 p 0.06, arc −0.038 p 0.07, diversity +0.008 | mixed, as above | — | — | — |
| **`correction_auto1100_vlm_hml50_tagged_srcnull_lr3e6_v10` / `_v11` / `_v12` (every 500 to 12000 + 12077)** | Round 18 (2026-10-26, confirmatory): the U1 recipe at lr 3e-6, fresh optimizer, continuing each correction-only parent — deployed (seed 10), `correction_auto1100_vlm_lr1e5_seed11` / `_seed12` (read from optimizer-free copies `parent_d11_noopt`, `parent_d12_noopt`). **Picks by the prior rule: V10 5000 = `model000770000.pt`, V11 5000, V12 4500 = `model000769500.pt`; on 200 fresh cases (`outputs/recipe_search/fresh/clips_auto200_s6`, 8 MDM seeds) non-inferior to their parents at margin 0.05: direction −0.019, arc progress −0.006, diversity +0.003; prior R@3 0.709–0.713 / FID 0.58–0.72 / seated 0.09**; NOT equivalent on 400 more (round 19, `fresh/clips_auto400_s7`, templated instructions): direction −0.030, arc −0.038 | mixed, as above | — | — | — |
| **`correction_auto1100_vlm_hml50_tagged_srcnull_lr3e6_kd10ndsh_k10` / `_kd10ndsh_k11` / `_kd10ndsh_k12` (every 500 to 12000 + 12077)** | Round 22 (2026-10-29): round 21's K-nd with MDM's shared caption dropout (`--shared_dropout` instead of `--tag_null`), continuing deployed / D11 / D12 (seeds 10 / 11 / 12, fresh optimizer). **Picks by the prior rule: K10-ndsh 6500 = `model000771500.pt` (the recommended prior-preserving replacement for deployed), K11-ndsh 5500 = `model000770500.pt`, K12-ndsh 7500 = `model000772500.pt`; EQUIVALENT to their parents on 400 fresh cases (`outputs/recipe_search/fresh/clips_auto400_s11`, templated instructions, 8 MDM seeds, TOST with round 19's margins, also inside the strict ones): direction +0.003, arc progress −0.001, diversity −0.000; prior R@3 0.708–0.715 / FID 0.34–0.46 / seated 0.093–0.109**; **also EQUIVALENT under VLM instructions (round 23, 2026-11-01, 400 fresh cases `fresh/clips_auto400_s12`, strict margins too): direction +0.001, arc progress +0.007, diversity +0.001** | mixed, as above | — | — | — |
| **`correction_auto1100_vlm_hml50_tagged_srcnull_lr3e6_kd10nd_k10` / `_kd10nd_k11` / `_kd10nd_k12` (every 500 to 12000 + 12077)** | Round 21 (2026-10-28/29): round 20's K plus `--distill_without_dropout`, continuing deployed / D11 / D12 (seeds 10 / 11 / 12, fresh optimizer). **Picks by the prior rule: K10-nd 7000 = `model000772000.pt`, K11-nd / K12-nd 6500 = `model000771500.pt`; EQUIVALENT to their parents on 400 fresh cases (`outputs/recipe_search/fresh/clips_auto400_s10`, templated instructions, 8 MDM seeds, TOST with round 19's margins, also inside the strict ones): direction −0.013, arc progress −0.008, diversity +0.004; prior R@3 0.710–0.712 / FID 0.41–0.55 / seated 0.090–0.096**; on round 18's VLM cases (development, K10-nd vs deployed): direction −0.012, arc +0.009, diversity +0.002 | mixed, as above | — | — | — |
| `pc_speed_rg_cp_pn25_clip2lr01/model000771469.pt` (the PC's `speed_rg_cp_pn25_clip2lr01`, copied 2026-11-16) | The PC's speed recipe (2026-09-30): deployed continued on `dataset/correction_auto1850_vlm_tempo_rg` (retimed copies + tempo rewrites beside the path-only lines), lr 1e-5, batch 8, 5549 steps, `--clean_prefix 8 --prefix_noise 25 --unfreeze_clip_layers 2 --clip_lr_scale 0.1`. HumanML3D prior gone (R@3 0.151, FID 76, seated 1.000); "slowly" makes the motion smaller (D 0.76–0.86x), not slower (t90 moves ≤ 1 frame) | seated (MPC rig base pose) | +0.599 | 91° ± 0 | 0.000 m |
| **`replay_kd10ndsh_hml50_on_pcspeed/model000778000.pt` (DEFAULT since 2026-11-17, `consts.MDM_MODEL_WEIGHTS_PATH`)** | The replay recipe (K10-ndsh's: `correction_auto1100_vlm_hml50`, lr 3e-6, batch 16, `--distill_weight 10 --distill_without_dropout`, seed 10) continued 6500 steps from `pc_speed_rg_cp_pn25_clip2lr01`, keeping `--clean_prefix 8 --prefix_noise 25`; its CLIP weights ride along frozen. Prior PASS (seed-1 R@3 0.725 / FID 0.37 / seated 0.083); "slowly" keeps the size effect (travel 0.87x); against K10-ndsh (8 seeds, dev s11, history prefix) direction +0.128, arc progress +0.102, position diversity −0.140, acceptable −0.144 (README, "Speed with the prior kept") | mixed, as above | — | — | — |
| **`correction_auto1100_vlm_hml50_tagged_srcnull_lr3e6_kd10_k10` / `_kd10_k11w10` / `_kd10_k12w10` (every 500 to 12000 + 12077)** | Round 20 (2026-10-27/28): V's recipe plus `--distill_weight 10`, continuing deployed / D11 / D12 (seeds 10 / 11 / 12, fresh optimizer). **Picks by the prior rule: K10 10500 = `model000775500.pt`, K11 10000, K12 10000 = `model000775000.pt`; EQUIVALENT to their parents on 400 fresh cases (`outputs/recipe_search/fresh/clips_auto400_s8`, templated instructions, 8 MDM seeds, TOST with round 19's margins): direction +0.006, arc progress +0.005, diversity −0.007; prior R@3 0.710–0.715 / FID 0.61–0.63 / seated 0.087–0.092**; under VLM instructions (round 18's `fresh/clips_auto200_s6`, secondary): direction +0.004 and arc −0.000 equivalent, diversity −0.022 and acceptable −0.030 not (mostly K10) | mixed, as above | — | — | — |
| `…_srcnull_lr3e6_kd1_k10` (every 500 to 12000 + 12077), `correction_auto1100_vlm_from_deployed_lr3e6_c2` (every 500 to 5000 + 5116) | Round 20 development (on s7): K10w1 = distillation weight 1 (pick 5000; barely differs from V10), C2 = deployed continued 5000 steps at lr 3e-6 on `correction_auto1100_vlm` alone (no replay; loses V's direction: continuing is the cost, not replay) | as above | — | — | — |
| `correction_auto1100_vlm_lr1e5_seed11`, `correction_auto1100_vlm_lr1e5_seed12` (5k/10k/15k + final 765181) | D11 / D12 (rounds 16–17): deployed's recipe (corrections only from base MDM, lr 1e-5, batch 8, `--n_prefix 8`) at training seeds 11 / 12; their 15k checkpoints trail the deployed checkpoint (a favourable draw) by 0.03–0.04 direction and 0.05–0.08 arc progress on runs 80–199 | seated (MPC rig base pose) | — | — | — |
| `correction_auto1100_vlm_hml50_tagged_uncondcorr_from_deployed` (every 500 to 12000 + 777077) + `_20k` (resumed, every 1000 to 21000 + 786058) | T2 (round 12): the tagged mix read WITH the tag, `--uncond_tag "sks "` (replay text never dropped); its tagged prior first passes at 17–21k, where the corrections have grown: 21000 fails (direction −0.042, arc −0.059, diversity −0.037) | mixed, as above | — | — | — |
| `…_tagged_uncondcorr_from_deployed_seed11` (every 1000 to 21000 + 786134), `…_tagged_tagnull_from_deployed` (every 500 to 12000 + 777077), `…_tagged_tagnull_from_deployed_seed11` (cancelled after ~7k steps) | T2r (T2's replication; its tagged prior never passes), T3 (`--tag_null` with the tag read; screen stopped at 2000, R@3 tracking T2r), T3r (partial) | mixed, as above | — | — | — |
| `…_tagged_from_deployed_dense` (every 250 to 3000), `…_tagged_from_deployed_10k` (resumed, every 500 to 10000) | T1 / T1b (round 11): tagged mix with MDM's shared dropout; no whole-body leak, menus still narrowed (validation diversity 0.703 at 3000) | mixed, as above | — | — | — |
| `correction_auto1100_vlm_r3_10k_polish_lr3e6` (every 100 to 1500 + 1600), `correction_auto1100_vlm_wise_r3_10k_a030`…`a080`, `correction_auto1100_vlm_mix75_from_deployed_lr3e6_dense` | P1 (R3 10k polished on corrections at lr 3e-6; 1600 at 4 seeds: diversity −0.042), WiSE-FT interpolations of deployed and R3 10k (no a ≤ 0.8 keeps the prior), R9 (3:1 at lr 3e-6; never screened) | mixed / interpolated | — | — | — |
| `correction_auto1100_vlm_mix75_lr1e5_20k` (5k/10k/15k/20k + final 770389) | `dataset/correction_auto1100_vlm_hmlmix` (`--repeats 1`: 2640 correction + 24546 HumanML3D loader entries) with `--correction_fraction 0.75`, from base, 20k steps (2026-10-20, R1) | mixed, as above | — | — | — |
>
> **Query poses must match the checkpoint's training body.** Distance from the
> deployed `custom1_seatedcanon` body, pelvis-relative, mean over non-arm joints
> — compare against that set's own 0.043 m internal spread:
>
> | start pose | distance | knee flex | wrist seam (`lr1e7@9250`, K=8) |
> |---|---|---|---|
> | `demo_pose_v3.pt` | 0.032 m | 92° | 0.0795 |
> | `demo_pose.pt` | 0.035 m | 99° | 0.0875 |
> | **`mdm_sit_pose.pt`** (`consts.MDM_START_POSE_PATH`) | 0.162 m | 91° | 0.0548 |
> | `standing_template.pt` | 0.193 m | 9° | 0.0450 |
> | `stock_stand.pt` | 0.237 m | 42° | 0.0371 |
>
> Counter-intuitively the seam is *inversely* related to training-body
> proximity, and instruction-following does **not** degrade off-manifold:
> between-prompt divergence rises (0.213 for `mdm_sit_pose` vs 0.182 for
> `demo_pose_v3`) and the elbow response to "keep my elbow bent" is +28–32°
> versus "move my arm up" for every pose including standing ones. Laterality
> spans 0.77–0.92 across poses, but at 64 samples/cell that is within ~2 standard
> errors — do not read it as a ranking without a larger run.

> **`dataset/HumanML3D` is a swap slot, not HumanML3D (2026-08-10).**
> `opt.data_root` is hardcoded to `./dataset/HumanML3D`, so `finetune_standing.sh`
> symlinks the real training set into that path. It currently holds the **vivid
> speed dataset** (127 clips, captions like "move my left arm back, sprint"), so
> a fine-tune launched without swapping would silently train on that. Check the
> contents before training and before reading anything as "the base dataset".

> **From-source rebuild (2026-08-09):** the capture sources that produced
> `custom1` are still on disk — `data_collection/data/frames/{IMG_3503,IMG_3537}`
> (+ `labels.json`, verified caption-for-caption identical to `custom1/texts`,
> so the segment ranges and captions have not drifted), the SAM-3D-Body
> checkpoint, and 40 of 44 `(N, 22, 3)` position caches in
> `data/mdm_cache/*_v2.npy`. Rebuilding
> through the current pipeline yields `(50, 263)` clips directly from capture
> positions instead of `custom1_seatedcanon`'s decode→re-encode round-trip
> (`(49, 263)`, one extra `process_file` frame drop). Four IMG_3503 segments
> (f624-637, f794-814, f818-831, f932-945) have no `_v2` cache — the frames are
> present but the 2026-07-07 pipeline run skipped them, so they need a GPU
> pose-estimation retry; their untagged `.npy` caches are pre-2026-07-07
> *features*, not positions, and must not be reused. **Id caveat:**
> `build_dataset` numbers ids over *successes only*, so all 44 succeeding gives
> ids `000001–000044` and custom1's exact 36/4/4 split, while those 4 failing
> again gives 40 clips with every id from `000012` on shifted down by one and a
> different 32/4/4 split — i.e. no longer id-comparable to `custom1` or
> `custom1_seatedcanon`. Command (repo root; `--hml_stats_dir` must be overridden
> because the default `dataset/HumanML3D` is the fine-tune symlink target):
> ```
> uv run python src/uncertain_feedback/data_collection/dataset_video/build_dataset.py \
>     --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/custom1_official \
>     --hml_stats_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/custom1
> ```
> (`custom1` used no `--fix_body` and no `--n_augment`, and the default
> `--val_fraction 0.1 --test_fraction 0.1 --seed 42` reproduce its 36/4/4 split.)

---

## 10. Pose Representations

See `.claude/POSE_REPRESENTATION_AUDIT.md` for full reference. HML263 exists in
two mutually incompatible encodings on disk — see §9 "Dataset encoding
provenance". Key formats:

| Format                  | Shape      | Where used                                    |
|-------------------------|------------|-----------------------------------------------|
| Planner arm state       | `(7,)`     | Clavicle (3), shoulder (3), elbow flexion (1)|
| Controlled arm aa       | `(3, 3)`   | FK, visualization, costs, motion-gen boundary|
| HML263 feature vector   | `(263,)`   | MDM input/output                              |
| SMPL body_pose          | `(21, 3)`  | SMPL model; intermediate conversion format   |
| XYZ joint positions     | `(22, 3)`  | FK output, visualization, clustering features|
| Arm chain positions     | `(5, 3)`   | FK arm output (spine3 through wrist)          |
| Spine3 anchor           | `(3,)`×2   | Position + axis-angle; fixed reference frame  |
| Cartesian wrist goal    | `(3,)`     | Spine3-relative target for Cartesian MPC      |
| MPC rollout batch       | `(N,H+1,7)` | N samples × H+1 steps × 7 arm DOFs          |

---

## 11. Key Entry Points

| Command / Script                                      | Purpose                              |
|-------------------------------------------------------|--------------------------------------|
| `uv run python src/.../planners/run.py --mpc-config <yaml>` | Single MPC run (plan → language correction → finish) |
| `uv run python src/.../planners/run.py --mpc-config <yaml> --interactive` | Same run, but each correction's trigger and text come from the operator mid-run (`OperatorPause`); `text_time`/`--text` ignored. Full method on the real rig: `mdm_llm_real.yaml` |
| `uv run python src/.../evaluation_mechanism/render_cost_comparison.py --state state.pkl --response response.json --out cmp.png [--angles-out angles.png] [--archive-dir candidates --save-video]` | Render/archive a candidate cost rollout vs the correction — spatial overlay plus optional joint-angle-over-time graph (agent backend self-service tool) |
| `uv run python src/.../demo_runner/server.py [--mpc-config <yaml>] [--trajectory-configs-file <json>] [--port 6781]` | Browser tool (run from the repo root; artifact root is CWD-relative). Named initial-pose and goal libraries persist through `/api/trajectory-configs/<kind>`; clicking the header summary opens a dropdown to start/resume/delete sessions (one locked persona), the corpus panel browses/deletes executed evidence, and session-owned rounds/unified costs carry into successive trajectories; sessions persist to `session.json` and are resumable after restart (`/api/session/start`, `/api/sessions`, `/api/session/resume`, `DELETE /api/sessions/<name>`, `DELETE /api/corpus/<i>`); cluster selection exposes `/api/pick_cluster` and the explicit-negative `/api/mark_cluster`; pending-cost and committed-round payloads include `rationale`, rendered as *why this cost*, while `/api/artifact/<path>` serves their `rationale.json`/`stage_log.md` files from the demo artifact root (see README). Both **demo** and **dev** use a collapsible Scenario configuration above the guided Trajectory decision → Language correction → Cost generation → Apply feedback stages; it auto-collapses on trajectory start while Start/Exit and live status remain visible. The right column begins with persistent pending/active cost summaries whose disclosures show the generated Python; a unified cost replaces individual round entries after combination. Runner-only `/api/live_trajectory/start`, `/step`, `/request_correction`, and `/apply_round` routes animate initial and post-cost MPC execution one frame at a time until discomfort or completion; `/request_correction` (`Session.request_correction`, trigger reason `operator`) pauses for a correction at any frame regardless of comfort, and at an already-executed frame rewinds the rollout there (`Session._rewind_to`: truncate `executed`, rebuild the planner from `Session._active_costs`, rewrite `executed_trajectory.npy`) so applying the correction re-rolls the remainder — committed rounds survive the rewind, and `ignore_violation` resumes an operator pause without feedback, and `accept_proposal` (`Session.accept_proposal`) follows the proposed path at a `stalled` pause (the payload's `proposal`, drawn as the *proposed path* layer); tab 3 streams cost-generation progress and the opt-in OpenAI reasoning summary through `/api/logs` character cursors. Scenario always exposes saved start-pose/goal selection, the decision stage chooses correction or ignore/continue, cluster selection remains in Language correction until its explicit Next action, and completed cost generation similarly waits for an explicit Next action before Apply feedback; refinement and Exclude controls remain available in both modes, cluster oracle/violation diagnostics are dev-only, completed stages are reviewable, and repeated feedback returns to the decision. Dev exposes advanced controls inside this organization; demo hides scenario authoring, bound dragging, sampling knobs, cost backend/code in the workflow panel, corpus, and console. The Cost functions panel's Combine rounds (codex) action is visible in both modes. The choice persists in `localStorage`. Every session records a beat stream to `<session>/replay/` (`index.json` + one `NNNN_<kind>.json` per beat, each with the payload the UI received and a per-beat persona snapshot); `GET /api/replay/<name>` and `/api/replay/<name>/<i>` serve it, and Replay steps through it with no MDM/LLM/MPC calls while synchronizing the stage navigator |
| `uv run python evaluation/run_grounding.py --grounder {llm,mdm} [--model-path <pt>] --clips-dir <clip set> --out-dir <dir> [--n-cases 20] [--first-case 0] [--seed 0] [--guidance G] [--frozen-body]` | Score a grounder with the grounding metrics (per-frame hidden-bound violation, oracle arc progress, alignment and direction of the chooser's pick; menu diversity) on a captioned clip set's sampled cases; the naive continuation is scored alongside as `nominal`. `llm`: one GPT call per case, no GPU; `mdm`: loads the generator on `--model-path` (GPU). Cached menus are re-scored, not regenerated. `--guidance` overrides the checkpoint's CFG scale; `--frozen-body` generates only the left arm (every other joint held at the person's pose) |
| `uv run python evaluation/run_prior.py --out-dir <dir> --model <name>=<pt> [--model ...] [--showcase] [--limit N]` | Score MDM checkpoints on HumanML3D, MDM's pretraining distribution (R-precision, matching, FID vs the real test motions, diversity, multimodality, seated fraction, walking root travel) next to a ground-truth row; per-model embeddings cached, so adding a checkpoint samples only that one. GPU |
| `uv run python evaluation/visualize_oracle.py --out-dir <dir> (--clips-dir <clip set> [--n-cases N] [--first-case N] \| --mpc-config <yaml> [--personas ...] [--no-generator])` | Render the oracle correction grounders are evaluated against. `--clips-dir` (sampled cases: random start/goal, hidden bound sampled to be crossed at the induced trigger, oracle replan from it — reproduces the clip set's runs, no MDM/GPU) or `--mpc-config` (fixed-persona benchmark). Per case: 3-view overlay PNG, a bounded-feature-over-time PNG with the forbidden region shaded, oracle/nominal MP4s, and `oracle_cases.json` |
| `uv run python evaluation/run_speed_eval.py --out-dir <dir> [--correction <npz>] [--personas ...] [--tasks ...] [--starts 3] [--seed 0] [--max-attempts 20] [--weight 10] [--limit-weight 1000] [--pullback-weight 10]` | Hidden-limit evaluation without LLM or MDM: per speed persona, care task and sampled start, correction playback (exempt from every limit) then the reach under `none` / `hidden_soft` (old squared cost, `--weight`) / `constraint` (hand-written margins, hard penalty, `--limit-weight`), for speed and path personas; `speed_eval.csv`, `summary.csv`, `runs/*.npz`, `videos/*.mp4` |
| `uv run python src/.../sample_leftarm.py`             | Standalone MDM generation            |
| `uv run python src/.../data_collection/dataset_video/labeler.py` | Browser labeling UI       |
| `uv run python src/.../trajectory_editor/server.py`   | Synthetic trajectory editor          |
| `uv run python src/.../data_collection/dataset_video/build_dataset.py` | Build HumanML3D dataset |
| `uv run python src/.../data_collection/dataset_auto_correction/generate.py [--out_dir <dir>] [--n_runs N] [--config <yaml>] [--max_angle_delta 0.00125] [--trigger_window LOW HIGH] [--correction_frames LOW HIGH] [--min_goal_distance 0.25]` | Stage (a): N randomly sampled reaches, each with its own start arm, goal and naive rollout → one oracle-corrected clip apiece (8-frame naive prefix + corrected window) plus a `manifest.json` whose `caption` fields are left empty for hand-labeling. `--out_dir` **defaults to `data/dataset_auto_correction/clips`** — the same set `label.py` opens, so neither step needs a path flag. `--n_runs` **defaults to 0**, which writes only the base artifacts and lets the labeling UI plan runs on demand; pass `--n_runs N` to batch a set up front. Defaults to `conf/mpc_demo_low1.yaml`, which now supplies only the body pose, MPC settings, thresholds, `llm_cost.model` and the start clavicle (its `cartesian.goals` is unused). Refuses to write into a directory that already holds a clip set. The only step needing the GPU/MDM env |
| `uv run python src/.../data_collection/dataset_auto_correction/label.py [--clips_dir <dir>] [--resume] [--port 6768]` | Caption a clip set in the browser (`--clips_dir` defaults to `data/dataset_auto_correction/clips`) (`ssh -L 6768:localhost:6768 user@host`). Each launch forks `<dir>/session_<timestamp>/` and labels there, so it never overwrites the set or an earlier session; `--resume` labels into `<dir>` itself. One run at a time in three canvas projections, whole naive→correction motion with a **draggable clip window** (resize by either end, slide from the middle; re-cut on release, no replan), Prev/Next generating runs on demand, **several captions per run** (`+ caption` / `✕`, stored as the run's `captions` list and written as the lines of its text file), and **Draft caption** appending 1-5 VLM drafts (one completion, one line each, told to vary expression and abstraction) from the anchor and window-end poses under a per-session editable prompt (needs `OPENAI_API_KEY` + `llm_cost.model`; the human still edits and saves them). Trajectories only — no video, no MDM env, no GPU. Pre-per-run-scenario clip sets cannot be labeled |
| `uv run python src/.../data_collection/dataset_auto_correction/autolabel.py [--clips_dir <dir>] [--n_captions 5] [--prompt_from <dir>]` | Caption a whole clip set with the VLM, headless — the same `captioning.py` draft path as the UI's **Draft caption** button, so hand- and auto-labeled sets match. Labels **in place** in `--clips_dir`, skips runs that already have captions, and saves the manifest after every run (resumable, interruptible, re-runnable to top up a set). Prompt = that set's saved `caption_prompt` else `DRAFT_PROMPT`; `--prompt_from` reuses another set's or session's wording, and the prompt used is recorded in the manifest. Needs `OPENAI_API_KEY` + `llm_cost.model`; one call per run and each run's `suggest.png` is left behind to check the captions against. No MDM env, no GPU |
| `uv run python src/.../data_collection/dataset_auto_correction/augment_captions.py [--clips_dir <dir>]` | Optional stage between captioning and building: appends a second-person rewrite of every caption line to the clip set's manifest, **in place** (point it at a copy if the set's captions matter). Deterministic pronoun substitution — no LLM, no rendering, no GPU — and idempotent, since a rewrite already present is not appended again. Built `clips_auto100_v2` from `clips_auto100`: 499 → 997 lines, registers ~50/50 |
| `uv run python src/.../data_collection/dataset_auto_correction/build_dataset.py --clips_dir <dir> [<dir> ...] --output_dir <dataset dir> [--transplants 4] [--consistent_captions] [--templated_captions]` | Stage (b): hand-captioned clips → HumanML3D dataset; several clip sets / labeling sessions merge into one dataset (`<clip set>/session_*`). `--transplants N` replays each clip from N random frames of its own run's naive rollout so a behaviour is not tied to the arm height it was labeled at. `--hml_stats_dir` defaults to `custom1_seatedcanon`, **not** `dataset/HumanML3D` (the fine-tune swap slot). `--consistent_captions` (default off) drops caption lines whose direction words contradict the clip's own measured motion — wrist and elbow x/y/z plus elbow flexion, via `motion_facts.py` — and duplicates down lines until the up:down line ratio matches the up:down motion ratio, printing a per-run and total report; each transplant is re-filtered against its own measured motion. `--templated_captions` goes further and ignores the labeled text entirely, writing every motion the short single-axis imperatives `templated_captions.py` generates from its own facts (≤10 words, both grammatical persons, one two-clause join, two paraphrases of the dominant axis) |
| `uv run python src/.../data_collection/dataset_replay_mix/build_dataset.py --corrections <dataset dir> --output_dir <dataset dir> [--repeats 9] [--humanml <dir>] [--retimed <retimes_only dataset> --retimed_repeats N]` | Mix HumanML3D's train split into a built correction dataset (symlinks only) so a fine-tune keeps MDM's prior; corrections repeated under distinct ids; `--retimed` adds a `build_dataset.py --retimes_only` set as `R…` ids (trained like HumanML3D, no distillation, but carrying a history prefix). Fine-tune the result with `finetune_standing.sh ... --batch_size 16` to keep the deployed recipe's correction clips per step |
| `uv run python -m train.train_mdm` (in MDM subdir)    | Fine-tune MDM model                  |
| `bash src/.../mdm/finetune_standing.sh [dataset] [save_name] [lr] [extra args...]` | Fine-tune on `dataset/<dataset>` with the `customv3_fixed` recipe (lr defaults to `3e-5`; trailing args pass through to `train_leftarm.py`, e.g. `--gen_during_training --start_pose demo_pose.pt`). `opt.data_root` is hardcoded to `./dataset/HumanML3D` in `data_loaders/humanml/utils/get_opt.py` and `--data_dir` is never read, so the runner symlinks the dataset into place, sets the `t2m_{split}.npy` caches aside, and restores both via an `EXIT` trap. **`--num_steps 5000` is hardcoded in the runner** — a longer run needs an explicit `--num_steps N` in the trailing args, which argparse takes because it comes last |

---

## 12. External Dependencies / Submodules

- **motion-diffusion-model** — git submodule at `motion_generators/mdm/motion-diffusion-model/` (GuyTevet/MDM)
  - HumanML3D dataset expected at `.../dataset/HumanML3D/`
  - Pretrained weights at `.../save/humanml_enc_512_50steps/model000750000.pt`
  - SMPL neutral model at `.../body_models/smpl/SMPL_NEUTRAL.pkl`
- **Claude Code CLI** — `claude` on PATH, logged in to a Claude subscription: `llm/claude_model.py` for `claude*` models, and the `agent`/combine sandbox when `llm_cost.agent_cmd` is a `claude` command
- **OpenAI** — used for LLM cost generation (`llm/openai_model.py`); `llm/spend.py` (`SpendLedger`) meters a model's spend from the API's reported usage through `OpenAIModel.usage_hook` (or every model's, `meter_all` → `OpenAIModel.default_usage_hook`), under a hard budget
- **emprise-gen3-controller** — private lab repo driving the real Kinova Gen3 (`envs/real_mirror.py`); not a project dependency — rig hosts install it with `uv pip install -e ../../emprise-gen3-controller` after `uv sync`
- **sklearn** — KMeans + AgglomerativeClustering in `clustering/base.py`, PCA in `clustering/path_pca_clusterer.py`
- **smplx** — SMPL model loading
- **detectron2** — human pose estimation in data collection worker

---

## 13. Simulated Users (`simulated_users/`)

Simulated care recipients with **hidden** comfort costs. A user is a standard
part of every run: `build_run` resolves the `user:` config key via
`get_persona()` into `RunSetup.user`, so all entry points carry a
`SimulatedUser` with joint limits alongside the loaded pose (the default
`unrestricted` persona has no bounds). Restricted users default the MDM
instruction to their `feedback_text` (`resolve_feedback_text` in
`planners/run.py`) and, with `uq.user_cluster: true`, pick the UQ cluster.
The hidden bounds are the evaluation ground truth for method-level evaluation
(never shown to the cost generator).

- Bounds reference the five anatomical joint features
  (`simulated_users.base.feature_series`), the same ones the cost generator sees.
- `HiddenBound` — one restriction over a shared joint feature (radians):
  `upper_bound` / `lower_bound` / `avoid_band` (painful range), optionally gated
  by a `FeatureCondition` on another feature.
- `CoupledBound` — **pose-dependent limit**: the threshold on one feature moves
  linearly with another (`threshold = intercept + slope * cond_value`), e.g.
  stroke flexor synergy (required elbow bend grows with shoulder elevation).
- `JointBoxLimit` — anatomical per-axis box on one controlled slot's raw
  axis-angle (not a feature bound). `DEFAULT_ARM_JOINT_LIMITS` in `personas.py`
  is shared by **every** persona (including `unrestricted`): generous boxes on
  the upper-arm and forearm slots; the clavicle-driving `left_shoulder` slot is
  currently unrestricted. Summed into `compute_violations` and
  `HiddenCostTerm` via `SimulatedUser.limit_violation_series`; the
  feedback-gating checks still test `user.bounds` only, so `unrestricted`
  remains a no-feedback persona.
- `SpeedLimit` — **hidden cap on how fast the arm is moved**, over one speed
  feature of `arm_features.arm_motion_series` in its own units (m/s or rad/s):
  `direction` picks the capped side of a signed rate (`-1` on
  `elbow_flexion_rate` is elbow extension) and the cap is `cap` while
  `cond_feature` is at or below `cond_start`, rising by `slope` per radian
  above it. `margin(features)` is speed minus cap, positive when violated.
  `SimulatedUser.speed_limits` holds them (one persona's limits share a unit);
  `speed_margins(user, human, trajectory, dt)` is the per-step series on one
  clock. A single frame has no speed, so `noticed_speed_limit` reports the
  first frame by which a margin has averaged positive over
  `SPEED_NOTICE_WINDOW` (5 steps, 0.25 s) and which limit it was;
  `verbalizers.verbalize_speed` words it. Personas `spastic_elbow_flexors`
  (extension-rate cap rising with elbow flexion: the Tardieu picture) and
  `moved_too_fast` (hand and elbow Cartesian caps) carry only speed limits, so
  the path-bound checks (`compute_violations`, `first_violation_step`) do not
  read speed limits; `first_complaint` (`base.py`) does, and is the trigger
  everywhere a persona complains: `run_episode`'s rollouts and continuations,
  stall-proposal approvals (episode and `run.py`), the chooser, the correction
  session and demo runner triggers (`CorrectionTrigger`'s `too_fast`) and
  `generate_task_starts`. (`feedback_anchor`, which rewound to the last frame inside the hidden
  bounds, is gone: the cut after a complaint is the fixed
  `corrections.history_cut`.) The numbers are placeholders pending review (sources in the
  descriptions).
- `render_hidden_bounds()` (`viz.py`) — one panel per bound for debugging:
  pose-dependent bounds are drawn in the conditioning-vs-bounded feature plane
  with the forbidden region shaded (computed by evaluating `bound.violation` on
  a grid, so the picture cannot drift from the code) and trajectories traced
  through it; demo bounds as feature-over-time with the forbidden range shaded.
- `SimulatedUser` — persona: `name`, clinical `description`, `feedback_text`
  (what the user says when the robot violates a bound), `bounds`.
- Hidden feature bounds are soft oracle penalties. Persona descriptions distinguish
  physical/symptom-limited ranges from documented movement preferences; they are
  not enforced as hard simulator stops.
- Behaviors: `first_violation_step()` (feedback trigger), `choose_cluster()`
  (picks the most comfortable UQ cluster mean), `violation_metrics()`
  (mean/max/frac violated — evaluation metric), `HiddenCostTerm` (oracle
  planner cost adapter implementing `TrajectoryCost`; also backs
  `oracle_cluster_scores()` in `chooser.py`, which scores scaled raw UQ cluster
  options before cost generation).
- `attribute_correction()` (`attribution.py`) — deterministic feedback
  attribution for the automated episode loop: joins the trigger pose to the
  nearest oracle-path waypoint (`j ≥ min_join`), contrasts the robot's nominal
  continuation against the oracle window as signed feature deltas
  (nominal − oracle, four features) plus world-frame wrist/elbow offsets, and
  returns a frozen `CorrectionIntent`. No thresholds inside.
- Verbalizers (`verbalizers.py`, `visual.py`) — one function per specificity
  level, all phrasing the same `CorrectionIntent` and returning an
  `Utterance(text, form)`; they run only after a complaint and always speak
  (the largest feature delta is named when none clears the 0.05 rad dead band):
  `verbalize_vague` (fixed complaint), `verbalize_joint_resolved` (top
  two above-dead-band features through an 8-entry phrase table),
  `verbalize_everyday` (seeded categorical over arm/elbow/joint-resolved
  phrases, weight ∝ contrast magnitude × form prior),
  `verbalize_motion_directive` (deterministic imperative naming the dominant
  referent — elbow or arm — with egocentric direction words), and `VisualVerbalizer`
  (VLM sees rendered trigger + oracle-window-end poses, responses disk-cached
  per episode/round). `VERBALIZERS` registry maps config names to callables.
  Intent deltas are nominal − oracle, so phrases point the opposite way.
- `choose_correction()` (`chooser.py`) — episode-loop replacement for
  `choose_cluster` (which stays for legacy call sites): candidates are every
  cluster mean × magnitude (default grid 0.5–1.5, scaled via
  `scale_trajectory` in the means' native axis-angle representation),
  lexicographic — pain filter (max violation ≤ 0.02 rad, the trigger
  threshold) then score `min_j(‖end − oracle[j]‖ + remaining_arc(j))` over
  `j ≥ min_join`; candidates and the oracle path are canonicalized to 7-DOF q
  (`arm_features.canonical_arm_q`) before scoring. All-painful → lowest peak
  violation with `no_acceptable_cluster=True` (ties, as for a speed persona,
  go to the least peak step speed excess). A candidate is also refused when
  `first_complaint` notices a speed as it would play — at its magnitude, on the
  0.05 s clock, with `history=` (the executed motion) filling the window.
  Returns frozen `ChoiceResult`
  (label, magnitude, per-cluster acceptability + scores).
- Features come from the shared `arm_features.arm_feature_series()` implementation
  used by `GeneratedCostContext`, so hidden bounds, generated costs, corpus CSVs,
  and demo graphs are directly comparable. Demo Runner parses validated constant and
  pose-dependent grounded terms from `rationale.json` (falling back to the Stage 2
  artifact) and draws their exact threshold or piecewise interpolation boundary.
  It also records which feature keys each compiled generated cost reads: two-feature
  costs render as sampled penalty fields on phase plots, while costs reading exactly
  one named feature also render their sampled penalty region on that feature's time
  graph even without a declared bound.
- Personas (`personas.py`): `unrestricted` (default; no bounds),
  `adhesive_capsulitis`, `elbow_contracture`, `painful_arc` (elevation avoid band),
  `stroke_flexor_synergy` (active-effort coupled proxy),
  `out_of_synergy_reach_preference` (soft preference for more elbow extension as
  shoulder elevation increases),
  `triceps_long_head_contracture` (maximum elbow flexion falls with elevation),
  `biceps_long_head_contracture` (minimum elbow flexion rises with shoulder extension),
  `brachial_plexus_mechanosensitivity` (minimum elbow flexion rises with abduction),
  `cross_body_pain` (coupled bound:
  tolerable elevation = 2.2 + 4.5·abduction, i.e. the limit slides down the
  farther the upper arm adducts past the midline — blocks the direct route to
  across-body goals so the compliant correction is a visibly different path;
  smooth by design so escaping the painful region has a gradient, unlike a
  hard conditional zone).
  Registry: `PERSONAS` / `get_persona(name)`.

> **Canonical arm-feature layer (2026-07-20):**
> `planners/mpc/arm_features.py` is the single implementation for all five
> anatomical features. It accepts canonical q arrays ending in `(7,)` and
> decoded FK/cost-boundary arrays ending in `(3,3)`; boundary input is converted
> to q once before feature evaluation. Hand-authored MPC feature costs,
> `GeneratedCostContext`, simulated-user bounds, corpus CSV generation, demo
> trajectory graphs, and the sampled generated-cost penalty field all route
> through it. `shoulder_internal_external_rotation` is now the signed twist of
> the anatomical shoulder block `q[3:6]` about the T-pose upper-arm axis;
> clavicle `q[0:3]` does not contribute. The other four features, including
> plane-independent `shoulder_elevation`, remain available. Generated Python
> source still receives decoded `(3,3)` states for compatibility, but named
> feature helpers and all stored context/corpus trajectories are q-native.
> `arm_q_from_features(features, clavicle, human)` (`human.q_from_features`) is the inverse — `(T, 5)`
> feature rows back to `(T, 7)` states, with the clavicle held fixed — so an LLM
> (or anything else) can write a trajectory directly in anatomical space. The
> three shoulder direction features over-determine a two-DOF direction, so an
> inconsistent triple resolves to the nearest unit direction; elbow flexion is
> folded through `arccos`, so it inverts only on the flexed branch
> (`test_arm_q_from_features_inverts_arm_feature_series` pins both).

> **Anatomical left-arm reparameterization (2026-07-14):**
> The three left-arm reconstruction sites now route the elbow/wrist slots through
> `kinematics.anatomical_elbow_wrist_slots` instead of per-slot shortest-arc
> `align_vectors`. The elbow slot carries the **recovered shoulder
> internal/external rotation** (twist about the upper arm onto the observed
> flexion-plane normal `u × f`); the wrist slot is a **pure forearm hinge** with
> pronation locked to the elbow-relative neutral, moving the reconstruction's
> singularity off the T-pose antiparallel (which real clips hit) and onto the
> unreachable 180° elbow flexion. Positions are preserved exactly; direction
> features (`elbow_flexion`, shoulder flexion/abduction/elevation) are unchanged.
> On the reference clip this dropped the displayed hand-frame drift from 136°→~43°
> (matching the true 41° forearm-direction change), wrist rate-limiter caps 6→0,
> and `left_wrist` `JointBoxLimit` violations 2→0. The recovered flexion-plane
> twist is stored in the anatomical shoulder block of q. Full details in audit §3a.

> **Shoulder-elevation feature (2026-07-07):**
> `GeneratedCostContext.shoulder_elevation_angles` — upper-arm angle from
> straight down (0 = arm at the side, pi/2 = horizontal, pi = overhead),
> plane-agnostic. Added because the abduction (lateral component) and flexion
> (depth component) proxies both read ~0 for a vertical upper arm, so **no
> combination of them can bound elevation**: poses with the arm overhead
> satisfied any abd/flexion bound, letting planners satisfy "keep the arm low"
> restrictions while visibly lifting the arm. It is part of
> `build_joint_angle_series` / `_joint_feature_summary` (LLM prompts + plots)
> and of the simulated-user `FEATURE_NAMES`. `adhesive_capsulitis` now caps
> elevation (1.25 rad), `painful_arc` now avoids the 1.05-2.1 rad elevation
> band, and `stroke_flexor_synergy` couples required elbow bend to elevation;
> all previously used evadable abduction bounds.
> `HiddenCostTerm.weight` default rose 1.0 → 10.0 so the oracle condition is
> compliance-first rather than trading small violations for goal progress.

The static `motion_generators/mdm/transfer_{seated,bed}_pose.pt` assets supply the
seated and supine bodies for `configs/transfer.yaml` and `transfer_bed.yaml`.
Both use the existing normalized HML263 format, a lowered left arm and a folded
right arm. The bed pose extends the legs and rotates the body −90° about X.
The seated pose is reused by seven further care configs (bathing, pressure-sore
relief, first/second sleeve, BP/IV access, edema elevation, wheelchair armrest); `wheelchair_armrest.yaml`
overrides the start with `arm:` so the left arm begins hanging off the side.
Both are encoded through the official `positions_to_hml263` path; README's
care-task demo section records construction and run commands.

## 14. Motion Generator Backends (`motion_generators/`)

All backends implement the `MotionGenerator` ABC (`motion_generators/base.py`) and are
selected by the `motion_generator` YAML key via the `MOTION_GENERATOR_BUILDERS` registry
in `motion_generators/__init__.py` (mirrors the `COST_BUILDERS` pattern). Callers
hold a `MotionGenerator` and call its methods; the per-backend "pose" array is treated as
opaque.

**Interface** (abstract unless noted): `prefix_frames`, `build_pose_from_arm_aa`,
`build_prefix_from_arm_history`, `generate_left_arm_position_samples` (raw SMPL positions,
optional `save_path` video), and the shared concrete `start_pose(human, prefix)` /
`generate_positions(text, human, prefix=…)`, which condition on the `Human`'s
`hml_pose`. `MdmMotionGenerator.sample_text_to_motion(texts, n_frames, seed, null_text=None)` is the
unpinned exception: plain batched text-to-motion in MDM's 196-frame masked window, used
by `evaluation/run_prior.py`; `null_text` guides against that prompt instead of the empty
condition (the bare tag "sks" the recipe search's source-aware-dropout fine-tunes learned as their replay clips' null). Nothing on the generator is per-person: its `SmplLeftArmFK` is the template used
to encode poses, and callers turn samples into arm states with
`human.ik_q_from_positions`. Pose files are decoded by the `Human`, not the generator. The `prefix_frames` frames pinned to
`start_pose` are conditioning only — additive to the requested length and stripped from
the result, whose frame 0 is the current configuration (see §"How many frames to pin").

| Backend  | Class                   | Pose repr            | Generation                                  |
|----------|-------------------------|----------------------|---------------------------------------------|
| `mdm`    | `MdmMotionGenerator`    | HML263 `(263,)`      | in-process diffusion (MDM submodule)        |

`MdmMotionGenerator` builds its inference args from the checkpoint's `args.json` overlaid with
`mdm/mdm_configs/mdm_config.yaml` (the YAML wins). The YAML pins `use_ema: false`: fine-tune
checkpoints save the training flag `use_ema: true`, but their EMA (`model_avg`, beta 0.9999)
weights stay ≈95% base model after 500 steps, so loading them silently reverts generation to
base-MDM behavior. Inference must always load the raw `model` weights.

**Adding a new backend:** subclass `MotionGenerator`, implement the 5 abstract methods, and
register a builder in `MOTION_GENERATOR_BUILDERS`.

### Clean-prefix conditioning (`--clean_prefix K`)

Sampling pins the prefix by replacing the model's `x̂0` prediction there, so inside the
loop the model only ever sees a *noised* prefix and commits to a start of its own; measured
2026-09-28 on the deployed checkpoint from real training-clip prefixes, the first generated
frames move at 10-19 mm/frame against 1-4 in the clips themselves (and 20-30 from the demo
start), decaying over ~20 frames — a catch-up rush on every prompt, which also swamps any
pace the text asks for. Since 2026-11-14 the flag is this repo's: `train_leftarm.py --clean_prefix K
[--prefix_noise N]` (default 0, off; the submodule untouched). For clips that carry an
executed-history prefix (replay-mix ids `C…` / `R…`; HumanML3D clips are noised throughout, as
prefix-free text-to-motion sampling presents them) the first K frames of `x_t` are the clip's own
frames noised to step min(t, N) (clean without N), those frames are left out of every loss term
through the loss mask only (the attention mask is unchanged), and the loader's multiple-of-4 crop
starts at frame 0 for them (`clean_prefix.CropFromStart`; the random offset, 0-7 frames and non-zero
on ~70% of draws, would otherwise slide window frames — the pace to be learned — into the clean
prefix). The distillation teacher sees the same input and frames. `MdmMotionGenerator._sample_hml`
reads `clean_prefix` / `prefix_noise` from the checkpoint's `args.json` (train_leftarm writes its
flags there), asserts `K == N_PREFIX_FRAMES`, and before every model call presents the pinned
prefix in `x_t` the same way (`clean_prefix.present_prefix`, fresh noise per step). The PC sweep's
original patch (2026-09-28, uncommitted there and unreachable) was the model for this reimplementation.

### Fine-tuning the top of CLIP (`--unfreeze_clip_layers N`)

MDM's frozen CLIP ViT-B/32 hands the model one pooled vector per caption, and modifiers
barely move it: cosine distance 0.0027 between "move my arm to the left slowly" and
"… quickly", half the 0.0055 between "left" and "right" (measured 2026-09-27). With
MDM's `--unfreeze_clip_layers N` (default 0, off) the whole CLIP model runs in float32 and
its top N text transformer blocks, `ln_final` and `text_projection` train with the rest of
the model (`model/mdm.py`; the optimizer already takes every parameter and skips frozen
ones). `training_loop.save` drops only *frozen* CLIP weights, so the tuned ones ship in the
checkpoint and `load_model_wo_clip` loads them over the pretrained copy; the flag rides in
`args.json` through `get_model_args`, so inference rebuilds the same float32 model. The PC
made these edits in its MDM submodule; since 2026-11-16 the flag is this repo's instead:
`train_leftarm.py --unfreeze_clip_layers N [--clip_lr_scale S]` (`_clip_in_checkpoint`)
patches MDM's model creation, AdamW and `TrainLoop.save`, so the top N blocks, `ln_final` and
`text_projection` train in float32 in their own AdamW group at S × lr, and every checkpoint
gets the tuned `clip_model.` keys written back. A run resumed from such a checkpoint keeps
shipping them (frozen unless N says otherwise), and `MdmMotionGenerator` loads CLIP in float32
whenever a checkpoint carries `clip_model.` keys (`_ships_clip_weights`).

### Scalar speed channel (experimental, `--speed_cond`)

Both `generate_*` methods also take a keyword-only `speed: float | None` — a requested mean
left-arm speed in metres per MDM frame. It only reaches the model for checkpoints trained
with MDM's `--speed_cond` flag (`speed_v9_scalar`), which adds a zero-initialized
`nn.Linear(1, latent_dim)` (`embed_speed`) whose output is added to the timestep embedding
and is CFG-tied, so guidance amplifies it. `model/mdm.py` holds the shared normalization
constants (`SPEED_SCALE`, `SPEED_NEUTRAL`); `train/training_loop.py:speed_cond_modifier`
derives the per-clip label from the HML263 left-arm local-velocity channels. `speed=None`
resolves to `SPEED_NEUTRAL`, so existing checkpoints and callers are unaffected. **Measured
outcome: the channel does not produce usable speed control** (fast/slow wrist-speed ratio
1.22 at n_prefix=1, 0.95 at n_prefix=8, versus caption-based `speed_v7_vivid`'s 2.83/1.45).

### Cost-steered sampling (`motion_generators/steering.py`)

Both `generate_*` methods take a keyword-only `steering: SteeringSpec | None`. MDM implements
it; a backend that does not support steering raises `NotImplementedError` for a non-`None`
spec (as it may for `frozen_body`). A `SteeringSpec` bundles a `cost` (normalized `x̂0 (N,263,1,T)` → `(N,)`; built
by `MdmMotionGenerator.build_user_steering_cost` from `SteeringConfig.bounds`, §6), a
`SteeringConfig`, a `seed`, and `limits`: the learned `GeneratedPythonCost`s a
`build_learned_steering_spec` spec was compiled from (empty for a bounds spec). `mode: "cg"` is the default everywhere; `mode: "off"` opts a
config out of steering entirely. `build_steering_spec(gen, config, seed)` (same module) is the
shared guard chain both frontends and the evaluation steering modules compile a spec through:
`mode: "off"` → `None`; no `config.bounds`, a non-MDM backend, or no supported bounds →
printed skip + `None` (unsteered sampling). It takes no persona, so the simulated user's
hidden bounds can only reach steering when a caller passes them in as `config.bounds` —
which only `ClassifierGuidanceSteering`, the hidden-limit ceiling, does; `LearnedSteering`
goes through `build_learned_steering_spec` with the learner's generated limits instead, and
`run.py` / the demo runner pass the YAML's bounds.
The demo runner calls it per generation from `Session._steering_spec` with the browser's
Steering-dropdown mode substituted into the YAML config; `run.py` calls it per correction
round in `handle_correction` and threads the spec through
`ArmMPC.query_mdm_with_uncertainty(steering=...)` → `UqSelector.query`.

`MdmMotionGenerator._sample_hml` writes the denoising loop out instead of calling
`p_sample_loop`, so steering can see each step's `x̂0`. Unsteered it is byte-equivalent to
`p_sample_loop` (verified against a seed-locked fixture). Two modes:

| Mode | Mechanism | Cost | Notes |
|------|-----------|------|-------|
| `cg` | Classifier guidance: `p_sample_with_grad` from `guide_from` on, with `cond_fn = -guidance_weight · ∇ₓ cost(x̂0)` | ~2× sampling time | Default. Requires a differentiable cost and per-cost λ calibration; also covers the prompt/cost-conflict regime resampling cannot. `p_sample_loop(cond_fn_with_grad=True)` is broken in the vendored code, so the manual loop is the only working route |
| `resample` | At each `resample_steps` index, score every chain's `x̂0` and systematically resample the population with weights `softmax(-z(cost)/temperature)`; only the latent is reindexed (every per-sample `model_kwargs` entry is an identical broadcast) | ~0 s at N=500 | Alternative. Works with any cost, differentiable or not; can't push samples off-manifold, only reweight the model's own mass |

The resampler's numpy RNG is keyed off `(seed, step_idx)`, deliberately off the torch stream,
so a steered and an unsteered run at the same seed start from identical noise.

Each scoring step appends a `SteeringEvent` (`step`, `cost_mean`, `frac_violating`, `ess`,
`unique_ancestors` — `None` in cg mode) to `gen.last_steering_events`; the demo runner logs
them per event, and the sampler itself prints the conflict warning (so CLI runs see it too).
On the first event, `conflict_warning` fires when essentially every sample violates the
cost *and* the effective sample size has collapsed: that means the prompt and the cost
conflict, so reweighting the population (`mode: resample`) cannot help. It is a diagnostic
only — nothing switches mode automatically.

After sampling (either mode) `UqSelector.query` and the demo runner's `Session.generate`
prune every drawn sample before clustering: `sample_peaks(human, positions, spec, anchor)`
solves each sample's arm by IK, re-anchors it onto `human.q` as tracking will
(`anchor_correction`, threaded into `query` from `feedback.anchor_correction` by `ArmMPC` and
`MdmGrounder`), and returns its peak excess on exact features (not the facing-frame torch
approximation the guidance uses, §6): over `spec.limits` when it has any — each limit's
`pose_excess` per frame (rad) and `speed_excess` over steps 1/20 s apart, every learned limit
including rotation limits on the frames guidance gates off (`ROTATION_DEAD_ZONE`) — else over
`spec.config.bounds` (rad).
`prune_violating(samples, peaks, n_clusters)` keeps the zero-peak samples, topped up with the
least-violating ones when fewer than `n_clusters` survive. Judged at magnitude 1; a chooser
that rescales an option can still push it past a limit. Unsteered sampling (spec `None`) is
not pruned.

Validated defaults (do not re-derive): `resample_steps=(15,25,35,45)`, `temperature=0.5`,
`guide_from=10`, `guidance_weight=1e5`. `resample_steps`/`guide_from` live in loop-index space
over `diffusion.num_timesteps` (50 for the current checkpoint); indices past the end never
fire. The experiment scripts and results behind these numbers were archived on
2026-09-06 to `/share/bhattacharjee/eric_data/repo_doc_archive/steering_experiments/`.


