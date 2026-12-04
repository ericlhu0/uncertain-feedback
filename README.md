# Confidence-Aware Language Grounding

## Getting Started
Clone https://github.com/GuyTevet/motion-diffusion-model as `src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model` and download the [required weights](https://github.com/GuyTevet/motion-diffusion-model?tab=readme-ov-file#mdm-is-now-40x-faster--04-secsample), [data](https://github.com/GuyTevet/motion-diffusion-model?tab=readme-ov-file#2-get-data) and [SMPL model](https://github.com/GuyTevet/motion-diffusion-model/blob/main/prepare/download_smpl_files.sh)

`motion-diffusion-model/save` is a **symlink** to `consts.DATA_DIR / "mdm_save"`
so every checkpoint — the stock `humanml_enc_512_50steps/` and all fine-tunes —
lives outside the submodule. Every `./save/...` path below resolves through it
unchanged; a fine-tune writes ~6 GB there, so check `df` before starting one,
and never delete an existing run directory under it.

`consts.DATA_DIR` is host-specific and both it and the symlink must be repointed
when the repo moves to a new machine:

- `bhattacharjee-compute-02` (NFS): `/share/bhattacharjee/eric_data`
- current workstation: `<repo parent>/data`, i.e. `DATA_DIR = PROJECT_ROOT.parent.parent.parent / "data"`

```
ln -sfn "$(uv run python -c 'from uncertain_feedback import consts; print(consts.DATA_DIR / "mdm_save")')" \
  src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/save
```

### Kinova Gen3 URDF

`env: real` and `sim_mannequin` with `robot: kinova_gen3` load
`~/kortex_description/robots/gen3_7dof_no_vision_robotiq_2f_85.urdf`, as does the
controller server's `config_tuned.yaml`. Generate it from
[ros_kortex](https://github.com/Kinovarobotics/ros_kortex) (`noetic-devel`), then
copy the `kortex_description` package to `~/kortex_description` — the URDF's
`package://` mesh URIs resolve against the home directory:

```
xacro kortex_description/robots/gen3_robotiq_2f_85.xacro \
  dof:=7 vision:=false gripper:=robotiq_2f_85 sim:=false \
  -o gen3_7dof_no_vision_robotiq_2f_85.urdf
```

Then set the six Robotiq finger joints (`finger_joint`,
`{left,right}_inner_knuckle_joint`, `{left,right}_inner_finger_joint`,
`right_outer_knuckle_joint`) to `type="fixed"`. Stock xacro emits them as
revolute, but `envs/real.py` treats *every* non-fixed joint as an arm DOF and
raises on the 13-vs-7 mismatch; pinocchio likewise needs `nv == 7` server-side.
Sanity check: at the `kinova_gen3` home configuration `tool_frame` sits at
`(0.576, 0.002, 0.434)` in the base frame.

## Running (Custom) Motion Generation
```
uv run python src/uncertain_feedback/motion_generators/mdm/sample_leftarm.py \
--model_path src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/save/humanml_enc_512_50steps/model000750000.pt \
--text_condition "a person barely raises their left hand." \
--num_samples 1 \
--num_repetitions 1 \
--motion_length 5.0 \
--initial_pose_path src/uncertain_feedback/motion_generators/mdm/demo_pose.pt
--fix_body
```

## Get HML263 from sequence of images of human
First initialize the SAM 3D Body and MHR submodules:
```
git submodule update --init --recursive \
  src/uncertain_feedback/data_collection/sam-3d-body \
  src/uncertain_feedback/data_collection/MHR
```

Create the Conda environment used by the SAM 3D Body inference worker:
```
conda create -n sam_3d_body python=3.11 -y

conda run -n sam_3d_body python -m pip install --upgrade pip setuptools wheel

# CUDA build for the RTX 4080 / driver CUDA 12.2 setup on this machine.
conda run -n sam_3d_body python -m pip install \
  torch torchvision torchaudio \
  --index-url https://download.pytorch.org/whl/cu121

conda run -n sam_3d_body python -m pip install \
  pytorch-lightning pyrender opencv-python yacs scikit-image einops timm dill \
  pandas rich hydra-core hydra-submitit-launcher hydra-colorlog pyrootutils \
  webdataset chump networkx==3.2.1 roma joblib seaborn wandb appdirs appnope \
  ffmpeg cython jsonlines pytest xtcocotools loguru optree fvcore black \
  pycocotools tensorboard huggingface_hub ninja

# Build detectron2 for your GPU architecture. RTX 4080 uses compute capability 8.9.
TORCH_CUDA_ARCH_LIST="8.9" FORCE_CUDA=1 MAX_JOBS=8 \
  conda run -n sam_3d_body python -m pip install \
  git+https://github.com/facebookresearch/detectron2.git@a1ce2f9 \
  --no-build-isolation --no-deps

# Optional, but needed for the upstream SAM 3D Body demo's default --fov_name moge2.
conda run -n sam_3d_body python -m pip install git+https://github.com/microsoft/MoGe.git

# Match detectron2's declared dependency range.
conda run -n sam_3d_body python -m pip install iopath==0.1.9
```

Verify the environment:
```
conda run -n sam_3d_body python -m pip check
conda run -n sam_3d_body python -c "import sys; sys.path.insert(0, 'src/uncertain_feedback/data_collection/sam-3d-body'); import torch, detectron2, sam_3d_body; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(detectron2.__version__)"
```

Download the gated SAM 3D Body checkpoint after Hugging Face access is approved:
```
conda run -n sam_3d_body hf download facebook/sam-3d-body-dinov3 \
  --local-dir src/uncertain_feedback/data_collection/sam-3d-body/checkpoints/sam-3d-body-dinov3
```

Step 1 — inference (produces pose_estimation/smpl_out.npz)
``` 
uv run python src/uncertain_feedback/data_collection/pose_estimation/_inference_worker.py \
--image_folder src/uncertain_feedback/data_collection/pose_estimation/images \
--output_path src/uncertain_feedback/data_collection/pose_estimation/smpl_out.npz
```

Step 2 — HML263 conversion + visualization (produces pose_estimation/comparison.png)
```
uv run python src/uncertain_feedback/data_collection/pose_estimation/run_demo.py
```

## Label data and make dataset
0. If manually generating synthetic trajectories, use this to produce a formatted HumanML3D dataset
```
uv run python -m uncertain_feedback.data_collection.trajectory_editor.server \
--hml_stats_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/HumanML3D
```

Each method keeps its generated data under `src/uncertain_feedback/data_collection/data/`,
in a subfolder named after the method's package (`data/dataset_video/`,
`data/dataset_auto_correction/`). The whole tree is gitignored, and every entry point below
defaults into it, so the commands normally need no path flags.

1. Turn videos into images (default: `data/dataset_video/videos/` → `data/dataset_video/frames/`)
```
uv run python src/uncertain_feedback/data_collection/dataset_video/extract_all_frames.py
```

2. Label segments with text descriptions in browser
```
uv run python src/uncertain_feedback/data_collection/dataset_video/labeler.py
```
                                                                                       
3. Build MDM dataset
```
uv run python src/uncertain_feedback/data_collection/dataset_video/build_dataset.py --output_dir ./my_mdm_dataset/
```
Pass `--hml_stats_dir .../dataset/custom1` unless you are sure of what `dataset/HumanML3D`
currently points at — the default is that path, and `finetune_standing.sh` symlinks it to
whichever dataset is training. Every `custom1*` dataset carries the same stock `Mean.npy`/`Std.npy`.

Pose-estimation results are cached as `(N, 22, 3)` position arrays in `<frames_dir>/../mdm_cache/`
with a `_v<N>` version tag in the filename; bumping `_CACHE_VERSION` in `dataset_video/build_dataset.py`
(done whenever the pose-estimation/conversion changes) invalidates old entries automatically.
Untagged cache files predate the 2026-07-07 encoding switch and hold `(N, 263)` *features*
rather than positions — they are never read and can be deleted. Anything under
`data/dataset_video/mdm_cache.mirrored_bak_*` predates the 2026-06-29 chirality fix and is
mirrored.

3b. (Optional) Build a speed-variant dataset instead — retimes each cached segment into
fast / normal / slow variants plus a conditional variant that slows while the wrist is
above the shoulder, with matching speed-language captions. Reads the `mdm_cache`
positions directly, so steps 1–3 must have run (and cached) at least once:
```
uv run python src/uncertain_feedback/data_collection/dataset_video/build_speed_dataset.py --output_dir ./speed_mdm_dataset/
```
`--caption_style` picks the speed language: `adverb` (default), `vivid`, or `none`. `none`
gives every variant the same speed-free caption, for runs where speed must come from MDM's
experimental `--speed_cond` scalar channel (`MdmMotionGenerator.generate_*(speed=...)`,
metres per frame) instead of the text.

3c. (Optional) Build a **correction-clip** dataset of oracle-corrected reaches — for a
checkpoint that is multimodal about *how* an arm is moved rather than a broad motion corpus.
Each run of stage (a) samples its own scenario: a start arm configuration and a Cartesian
goal, both drawn from the anatomical feature box, with the naive MPC reach between them. It
then samples a hidden comfort bound *anchored on that rollout* (so violation is guaranteed),
replans from the induced trigger step under the oracle cost, and writes an 8-frame naive
history prefix spliced onto a slice of the corrected continuation:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/generate.py
```
The clip set lands in `data/dataset_auto_correction/clips/` unless `--out_dir` says
otherwise — the same default the labeling UI reads, so neither step needs a path flag.
The default `--n_runs 0` writes only the base artifacts — the body geometry, the base pose
and an empty manifest — and the labeling UI then plans each correction on demand as you press
Next (a naive rollout plus an oracle one, ~5–20 s, prefetched while you type). Pass
`--n_runs 32` to batch them up front instead; both paths produce identical runs, since each is seeded on
`(seed, index)` rather than on a streaming generator, and the draw order (scenario first,
then bound) is part of that contract.

The start arm and the goal are both drawn by `sample_arm_q` from `START_FEATURE_RANGES`
(uniform per anatomical feature, redrawn until the pose is inside the shared joint box), and
the goal is simply where a second such draw puts the wrist. A scenario is rejected and
redrawn when the two wrists sit closer than `--min_goal_distance`, when the naive rollout
never reaches the goal, or when the reach is too short for `--trigger_window` to contain a
trigger. `arm_q_from_features` resolves the over-determined flexion/abduction/elevation
triple rather than honouring all three, so the *realized* features differ from the drawn
ones — the draw is for coverage, not for hitting a target pose. Measured over 500 draws:
wrist 5–95% at −0.24 to +0.42 m vertically around spine3, 13% of starts above shoulder
horizontal, no self-intersection (nearest torso joint 0.17 m) and no elbow hyperextension
(the T-pose rest flexion is 0.13 rad, below the 0.5 floor).

Stage (a) **refuses to write into a directory that already holds a clip set** — it rewrites
`manifest.json` wholesale, so doing so would blank that set's captions and orphan the
labeling sessions underneath it. Pass a new `--out_dir` instead.

Nothing here loads MDM: the body is the config's pose file, decoded with the
HumanML3D normalization statistics alone (`Human(pose=…)`). Knobs:
`--seed`, `--trigger_window LOW HIGH` (the range the bound's crossing step is drawn from,
and the accepted range for the naive rollout's first violation), `--correction_frames LOW
HIGH` (corrected frames kept per clip, before the prefix), `--min_goal_distance` and
`--max_angle_delta`.

The config still supplies everything except the reach: `evaluation/conf/mpc_demo_low1.yaml`
gives the body `pose:`, the MPC settings, `cartesian.threshold`,
`corrections.trigger_threshold` and `llm_cost.model` (the labeling UI's Draft caption
button). Its `cartesian.goals` is **not** read any more, and of its `arm:` only the clavicle
rotation survives — the one slot the planner never actuates, inherited by every sampled
start. The manifest records the config path, and every later stage rebuilds the person
from it.

`--min_goal_distance` (default 0.25 m) is the floor on how far a sampled goal must sit from
the sampled start wrist. It scales with `--max_angle_delta` the way `--trigger_window` does:
0.25 m is roughly 60 naive frames at 0.00125, which keeps the `(12, 100)` window usable in
every accepted scenario. Raising it buys longer reaches at the cost of more redraws (62% of
raw draws clear 0.25 m).

`--max_angle_delta` (default `0.00125`) overrides the config's action-sampling spread and
is **the one knob for how big and how fast a clip's motion is**. It is a std dev, not a
per-step cap, so it sets distance travelled per frame; because a clip is a fixed frame
budget, halving it halves both the speed and the ground covered. Measured on the old fixed
low1 start, which is representative of a mid-length sampled reach:

| `--max_angle_delta` | reach | wrist path per clip | speed | clip frames |
|---|---|---|---|---|
| 0.01 (config's own) | 28 fr | — | — | too short to clip |
| 0.0025 | 85 fr (4.2 s) | 0.351 m | 0.0079 m/fr | 50–64 |
| **0.00125** (default) | 165 fr (8.2 s) | **0.186 m** | **0.0042 m/fr** | 50–64 |

Clip length and padding are unaffected, so lowering it buys smaller, gentler corrections
outright; the cost is generation time (~4–13 s per run instead of ~3–7 s, hidden by the
prefetch).

`clips_elbow500_s{1,2,3,4}` — 125 runs each at seeds 1–4, `--max_angle_delta 0.0025
--trigger_window 6 50`, the same `mpc_demo_low1.yaml` body and base pose as
`clips_auto500_s{1,2,3,4}` — were generated with a since-removed rejection floor that
redrew any run whose clip window moved the elbow less than 0.03 m on either the lateral or
the vertical axis, so every one of those clips has a captionable elbow direction (elbow net
travel 0.143 m and wrist net 0.242 m, 2.2× and 1.9× the default-paced clips). The
`generate.py` in this tree no longer has that flag, so the sets are not reproducible from it.

The hidden bound is placed so the naive rollout *crosses* it at a directly sampled frame:
a `crossing_step` is drawn from `--trigger_window`, and the bound value is drawn from the
gap between the feature's running extremum over the earlier frames and its value at that
step. Every frame before the crossing therefore has positive clearance, and the trigger the
bound induces lands at or shortly after the crossing as the violation builds through
`corrections.trigger_threshold`. The manifest records the value, the `crossing_step` and
the `peak_violation` the naive path reaches.

`--trigger_window` counts naive frames, so it must scale with `--max_angle_delta`:
`(12, 100)` suits the ~165-frame reaches, `(6, 50)` the ~85-frame ones. Because the crossing
step is drawn from it, the window now *places* the trigger rather than merely bracketing it.
Reaches vary per run now (74–191 frames on a 4-run sample at the defaults), and a scenario
whose reach is shorter than the window's low end is redrawn. Pushing its top end near the end of the reach starts
producing continuations too short to fill the window, which get padded by holding the last
frame (recorded as `pad_frames`).

Clips are paced more slowly than the `0.01` demo the finetuned checkpoint is queried in;
MDM output is tracked as a *path* (playback advances on proximity, not on a clock), so the
pacing costs nothing downstream, but the pinned prefix a clip carries is slower than the one
inference pins.

Then hand-label. The browser UI serves every clip next to the bound that produced it and
writes typed captions straight back into the manifest (saves on blur), so nothing needs
editing by hand:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/label.py
# then: ssh -L 6768:localhost:6768 user@host  →  http://localhost:6768
```
Clip sets generated before scenarios became per-run can no longer be labeled or forked (they
carry one set-level naive rollout); only stage (b) still reads both layouts. Label a fresh
set instead. The `geometry.npz`, `base_pose.npy` and manifest `clavicle` older sets carry
are no longer read.
**Every launch labels into its own session directory.** `--clips_dir` defaults to
`data/dataset_auto_correction/clips`, so labeling normally needs no flags at all. The UI
forks `<clips_dir>/session_<timestamp>/` off the clip set — an empty manifest, and the
timestamp as the session's seed — and writes its runs and
captions there, so it never touches the set it came from or an earlier session. Runs are
seeded on `(seed, index)`, so the fresh seed is what keeps two sessions off the same sampled
bounds. A session directory is self-contained: stage (b) reads it exactly like a clip set,
and several of them combine into one dataset. Pass `--resume` with a session directory to
carry on captioning that one instead of starting another:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/label.py \
    --clips_dir .../data/dataset_auto_correction/clips/session_20260817_2321 --resume
```

The UI shows **one run at a time**: three orthogonal projections (Front XY from the front /
Side ZY from the person's left / Top XZ from above — the last two are mirrored horizontally,
without which the camera would sit on the person's *right* and below the floor and the moving
left arm would read as the right one), a scrubber, the caption rows, and Prev / Next / Draft caption. Next saves the captions and
advances, planning that run if it does not exist yet — a sampled scenario now costs a naive
rollout *and* an oracle one, so on-demand generation is ~5–20 s — and the run after it is
prefetched in the background while you type, so Next normally lands instantly (~0.1 s)
instead of waiting on the rollouts. Generation is serialized, so a click that races the
prefetch waits for the same result rather than duplicating the work, and saving a caption
never blocks on a rollout. The goal marker is that run's own goal, so it moves as you page
through runs.

**A run takes several captions.** `+ caption` adds a row, `✕` drops one, and every row is
saved (blanks discarded) into the run's `captions` list on blur, on Next and on remove.
Stage (b) writes them as the *lines* of that clip's text file, which is how HumanML3D
carries alternative wordings: the loader samples one line per epoch, so three phrasings of
one correction train as one motion with three ways of asking for it — not as three copies
of the motion. Use it for genuine paraphrases of the same behaviour; a row that describes a
*different* behaviour is mislabeling the clip, since the loader may pick it for that motion.

**Draft caption** hands the first sentence to a VLM instead of the blank box. The server
renders the *currently selected* window (drag the bar first, then draft) as **one** image —
three orthogonal panels each carrying the **posed SMPL body** (`SmplMeshCache`, the same mesh
the demo runner draws) with the left arm in orange where the window starts, the arm alone in
blue where it ends, and the paths the wrist and the elbow sweep between them, arrow-headed so
the direction of travel is unambiguous — shows it to `llm_cost.model`, and appends the reply as
a new caption row. One image with the motion drawn into it beats a before/after pair: both
poses share axes, so the model compares them directly instead of across two separately
scaled frames, and the traces say which route each joint took rather than leaving it to be
inferred from the endpoints. The number beside the button is how many drafts one click asks for (1–5),
and they come back from **one** completion, one line each (~8 s for four, serialized): the
model sees the phrasings it has already written, so it can make them differ on purpose
instead of drifting apart by sampling noise. The instruction appended for N > 1 asks it to
vary the *expression* and the *level of abstraction* — some lines naming the body part and
direction concretely, others asking loosely for the outcome or for how it should feel —
which is the spread a caption set wants, since one motion is being described several ways.
Numbering, bullets and surrounding quotes are stripped off each line. Nothing is written to
the manifest until the captions save, so a draft is always edited or accepted by a human
first. It needs `OPENAI_API_KEY` in the environment and `llm_cost.model` in the planner
YAML; it is the only part of the tool that touches the network. Fitting the mesh to the clip
set's body is a few seconds of optimization on the first draft of a session and is reused
after that, so the first click runs ~11 s and the rest ~5 s. The image it sent stays in the
run directory as `suggest.png`.

**The prompt behind that button is editable** — open *Draft caption prompt* under the nav
row. It starts as `DRAFT_PROMPT` in `captioning.py` — which describes that single image, unlike
`simulated_users.visual.PROMPT`, whose wording is for the before/after pair the visual
verbalizer renders at evaluation time — saves on blur into the session manifest as
`caption_prompt`, and *restore default* puts the stock text back. It is per session, not per run, so a reopened session
drafts with the wording you settled on, and a session forked off a set inherits it. Editing
it here changes only the labeling drafts; the evaluation-time verbalizer still uses
`PROMPT`. The N-lines-and-vary-them instruction (`DRAFT_N_INSTRUCTION` in `captioning.py`) is
appended to whatever the panel holds whenever you ask for more than one draft, so an edited
prompt keeps the multi-draft behaviour.

**Or skip the browser entirely.** `autolabel.py` is the headless twin of that button: it
walks a clip set's manifest and writes N drafts per run straight into the run's `captions`,
through the same `captioning.py` render-and-ask path, so an auto-labeled set and a
hand-labeled one are drawn the same way:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/autolabel.py \
    --clips_dir .../data/dataset_auto_correction/clips_auto100 --n_captions 5
```
It labels **in place** in `--clips_dir` (point it at a session directory if the base set's
captions matter), skips runs that already have captions, and rewrites the manifest after
every run — so it is resumable, interruptible, and safe to re-run to top up a set. The
prompt is that set's own saved `caption_prompt`, falling back to the stock `DRAFT_PROMPT`;
`--prompt_from <clip set or session dir>` reuses the wording settled on elsewhere, and
whichever is used is recorded as the labeled set's `caption_prompt`. Needs `OPENAI_API_KEY`
and `llm_cost.model`; costs one VLM call per run (~4 s each, plus the one-off mesh fit) and
leaves each run's `suggest.png` behind, which is what to look at when checking the captions.

**Give the set a second register before building.** The stock draft prompt asks the model to speak
as the care recipient, so every line of an auto-labeled set says "my" — while a quarter of
the utterances the deployed model is asked to ground say "your", and CLIP puts "my" and
"your" versions of one sentence further apart (cosine 0.88–0.91) than it puts *raise* from
*lower* (0.92). `augment_captions.py` appends a second-person rewrite of every line, so one
motion trains both registers without generating or re-captioning a clip:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/augment_captions.py \
    --clips_dir .../data/dataset_auto_correction/clips_auto100_v2
```
It is a deterministic pronoun substitution (my/me/mine/I/myself → your/you/yours/you/
yourself), not an LLM call: the drafts contain no other first-person form, so a rewrite is
exact and free. Text-only and **in place** like `autolabel.py` — copy the set first if its
captions matter — and re-running is a no-op, since a rewrite already in the list is not
appended again. On `clips_auto100` it took 499 lines to 997, half of each register (the one
line with no pronoun is left alone).

Playback covers the **whole** story in three colour-coded phases:

| colour | phase | frames |
|---|---|---|
| gray | naive approach | frame 0 → trigger |
| **blue** | **the training clip — this is what you caption** | `correction_frames` after the clip anchor (pale head = pinned prefix) |
| orange | rest of the oracle rollout, context only | everything after the trigger outside the clip |

So the branch is visible in context rather than starting 8 frames before it, and — since
clips end mid-reach by design — you can see where the correction was still heading instead
of guessing. The whole wrist path is drawn at all times, faint ahead of the playhead and
solid behind it, and a faint ghost of the trigger pose stays on screen so the departure
point is always in view.

**The clip window is draggable.** The sampled cut anchors at the trigger, but the
interesting motion is often further along the rollout, so the blue bar under the scrubber
can be grabbed by either end to resize or in the middle to slide anywhere along the motion.
Colours and the frame counter update live while dragging; on release the clip is re-cut on
disk and `window_violation` is recomputed from that run's own recorded bound. **No replan is
needed** — the naive rollout and oracle continuation are already saved, so a clip is just a
different cut of them, which is why dragging is instant while generating a new run is not.
The bar's pale head is the `n_prefix` pinned prefix (conditioning, not the described
motion); the solid blue is what your caption covers.

Anchoring later means the pinned prefix is recent *corrected* history rather than naive
history. That is still a valid clip: inference pins whatever the arm just did, so a prefix
taken from mid-correction matches the query distribution just as well.

The clip is clamped to `MIN_WINDOW`–`MAX_WINDOW` (42–180 corrected frames, so 50–188 with
the prefix) — above the t2m loader's minimum and below MDM's 196-frame cap. Dragging to the
very end holds the anchor back rather than padding, so a dragged clip is always real frames
(`pad_frames` 0).

Stage (a) writes **no video** — rendering was 3.5 MB of a 3.9 MB 32-clip set, against 436 KB
without it. The viewer reads only `manifest.json` (and the planner config it names, for
the person) and the per-run `naive.npy` / `clip.npy` / `continuation.npy`, reconstructing
each preview through `motion_frames` at ~9–40 KB of JSON per
run, so it needs neither the MDM environment nor a GPU — including for the corrections it
plans on demand, since `clip_source_from_dir` rebuilds the rollout context from the
config's `Human`. A
bootstrapped set is 24 KB and each run adds ~25–40 KB (clip, features, and the full naive
and continuation rollouts the preview's context phase needs). Runs whose continuation never reached
the goal are marked in the header; blank runs are skipped by stage (b).

Editing the clip set's `manifest.json` directly works too. Each run records its
sampled `goal` (spine3-relative) and `naive_file`, the sampled
`feature`/`bound_type`/`bound_value`, `trigger_step`, `clip_anchor` (where the cut sits —
equal to `trigger_step` until you drag it), `window_violation` (how much of the described
window still violates the bound) and `continuation_reach`. Skip a run by leaving
its caption empty.

`continuation_reach` describes the **whole** continuation, not the clip: a clip keeps only
`correction_frames` of it — a median 46% on the 32-clip demo set — so 30 of 32 clips end
mid-reach (median clip-final wrist distance 0.11 m against a 0.05 threshold) even though
their continuations reached. That is the intended shape, not a defect: at inference MDM
emits a `feedback.frames`-length correction that the MPC tracks and then finishes the reach
under its own cost, so a clip should teach a steering nudge, not a completed reach. A bound
can also put the goal out of geometric range outright — `elbow_flexion upper_bound` did that
on every run of the old fixed demo goal — so the MPC burns its full step budget; those clips
still carry as much arm motion as the reaching ones and are good training content. (The
*naive* rollout always reaches: a scenario that misses is redrawn.) Judge a clip by its video
and `window_violation`; treat `continuation_reach: false` as a prompt to look, not as a
rejection.

Stage (b) encodes every captioned clip into HumanML3D format, one motion per clip with all
of its captions as the lines of its text file. `--clips_dir` takes **several directories**,
which is how separate labeling sessions become one training set — ids are handed out across
the whole run, so nothing collides:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir .../data/dataset_auto_correction/clips{,/session_*} \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_demo1 \
    --transplants 4
```
`--transplants N` adds N augmented copies of every captioned clip, each replaying that
clip's joint-space correction from a **randomly drawn** frame of that run's own naive
rollout (sets captioned under the old single-scenario layout fall back to their set-level
`naive.npy`, so they stay buildable): the
prefix becomes the arm's real history at that frame, and the described window is the same
deltas applied from there. This is what puts a behaviour labeled high up the reach in front
of the model with the arm low, which matters because the prefix is inpainted at inference —
the caption is the only other handle the model has. Draws are rejected and redrawn if they
leave the anatomical joint box or inflate the bounded feature's excursion past 3x (the
features are `arccos`/`arcsin` of rotated axes, so the same joint delta lands differently
from a different base pose). Measured on 31 captioned clips at `--transplants 4`: 0
rejections, and clips whose prefix sits in the top height band (+0.15 to +0.35 m) go from 2
to 57. The correction's *shape* transfers exactly; the absolute feature values it was
generated under do not, so caption a behaviour ("raise my arm a bit"), never a limit.
Transplants of one clip can land in different splits, which is one more reason not to read
anything into val loss at this dataset size.

Clips are encoded with `smpl_arm_aa_seq_to_hml263_frames` — the *same* function inference
uses to build its pinned prefix — so training clips and query-time prefixes share a body
and an encoding by construction. `--hml_stats_dir` defaults to `dataset/custom1_seatedcanon`,
**not** `dataset/HumanML3D` (that path is the fine-tune swap slot and holds whichever
dataset trained last).

**`--consistent_captions` makes the text agree with the motion** (off by default, so the
original build is byte-identical without it). The VLM captions each window from one image
and is up-biased: on `clips_auto100` the caption lines say up:down 2.27:1 while the clips'
wrists move 46 up / 40 down / 14 flat, 25 "up" lines sit on descending clips, and 42
directional lines sit on clips that barely move on the axis they name. Since the loader
samples one line per motion per epoch, that line ratio *is* the text prior the model learns —
which is why "raise" worked and "lower" did not. With the flag on, each run's window is
measured by `motion_facts.py` — and any line whose direction words disagree with it is dropped: the
wrist's and the elbow's three axes (±0.02 m dead band) and the elbow angle (±0.05 rad), so
elbow in/out, elbow up/down and bend/straighten are now checked alongside the hand's up/down
and left/right. A direction word is attributed to the part named last before it, so "move my
hand toward my right and my elbow forward" is checked as hand-inward and elbow-forward. Down
lines are then duplicated until the up:down line ratio matches the up:down motion ratio —
duplicated rather than capped, because one line per motion per epoch means a repeated line is
simply drawn more often, and no phrasing is lost. A run whose
every line contradicts its clip keeps its least-contradictory line, since a motion with no
text is not trainable. The build prints a per-run and total report of lines kept, dropped and
duplicated. Measured on the encoded motions of `correction_auto100_v2`, vertical words that
agree with the wrist's actual travel go from 80.3% to 95.5%. On `clips_auto100`'s 499
image-only lines the wrist-x/y check dropped 103 (21%); all seven quantities drop 170 (34%),
the extra ones being depth (27), elbow up/down (17), bend/straighten (15) and elbow in/out
(9) claims that were never looked at before.

**Transplants are filtered too** (since 2026-09-02; it used to be the base clip only).
`--transplants` replays a clip's *joint* deltas from another base pose, so the world-frame
facts measured on the base clip need not hold for its copies: over 400 transplants of
`clips_auto100` (4 each, seed 42), the sign of a non-zero axis changed on 6-20% of copies
(wrist depth worst at 20%, wrist height best at 6%) while elbow flexion, being a joint angle,
never changed (0/320) — which left 10% of the lines that survive the base-clip filter false
for the transplant they were copied onto. With `--consistent_captions`, `transplant_captions`
now measures each accepted transplant with `motion_facts` and re-runs `consistent_captions`
on the base clip's kept text against *that* copy's own motion, so a flipped axis drops the
line from the copy and leaves it on the original. The same fallback applies per copy — a
transplant every line of which contradicts keeps its least-contradictory one, since a motion
with no text is not trainable — and the build prints a `=== transplant consistency ===` total
of transplants re-filtered, lines dropped and fallbacks fired. The rebalance's duplicated down lines are
re-checked along with the rest, so a duplicate that is false of a copy is dropped from that
copy together with the line it duplicates. Still prefer flexion and height words when both fit: those are the ones that
survive a transplant.

`correction_auto100_v2` is `correction_auto100` with both fixes and no new clips — the same
100 clips, 500 motions and splits, only the text differs (4510 lines, 718 unique, registers
55/45, up:down 1.15 against a 46:40 motion split):
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir .../data/dataset_auto_correction/clips_auto100_v2 \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto100_v2 \
    --transplants 4 --consistent_captions
```

`correction_auto200_s5` is the same recipe on 200 fresh clips: `clips_auto200_s5` (generated
2026-09-08 at the defaults, seed 5, `mpc_demo_low1.yaml`, captioned by `autolabel.py --n_captions 5`,
then `augment_captions.py` added 629 second-person lines). 200 x (1 + 4 transplants) = 999
motions (1 transplant rejected), 799/100/100 split. `--consistent_captions` took the base
clips' 1629 lines to 1478 (123 duplicated, 10 runs down to their least-contradictory line),
up:down 396:461 lines over 79:92 motions, and re-filtered the 799 transplants: 328 lines
dropped, 49 copies (6.1%) down to one line:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir .../data/dataset_auto_correction/clips_auto200_s5 \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto200_s5 \
    --transplants 4 --consistent_captions
```

`correction_auto600_grounded` is the 600-clip grounded set — the 100 `clips_auto100` clips
re-captioned as `clips_auto100_grounded` plus 500 new clips (`clips_auto500_s{1,2,3,4}`, 125
runs at seeds 1-4 off the same `mpc_demo_low1.yaml` body and base pose), every one captioned
by `autolabel.py --grounded --n_captions 6` (the fact-grounded captioner, removed 2026-09-08;
the `--templated_captions` build path below superseded it). 3585 of the 3600 lines asked for survived the
captioner's own check (99.6%), so `--consistent_captions` had nothing left to drop on the base
clips (0 dropped, 0 duplicated, 0 fallbacks) and its work here is all per-transplant: 893 of
the 1200 copies' inherited lines dropped, 21 copies (1.8%) down to their least-contradictory
line. 1800 motions (600 x (1 + 2 transplants), 0 rejections), 50-64 frames, 1440/180/180
split, 9862 lines / 2007 unique, registers 50/50, up:down 1.08 against a 1.09 motion ratio
and left:right 0.65 against 0.79. Vertical words that agree with the **encoded** wrist travel:
99.7% (4438/4451), the 13 misses all lines on a copy whose encoded height lands inside the
dead band rather than sign flips:
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir .../data/dataset_auto_correction/clips_auto100_grounded \
        .../data/dataset_auto_correction/clips_auto500_s{1,2,3,4} \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto600_grounded \
    --transplants 2 --consistent_captions
```
Seven of the 600 clips measure inside the dead band on every axis, so the captioner had
nothing true to say and a few of their lines are meta-commentary ("No directional change can
be requested from these measurements") rather than speech — ~10 lines of 9862. Blank those
runs' `captions` in their manifests if they matter; stage (b) then skips them.

**`--templated_captions` throws the labeled text away and writes it from the facts.** Since 2026-09-09 it also encodes runs that were never captioned (a templated build needs no labels), so a freshly generated clip set can go straight into a templated build without `autolabel.py`. The
grounded captioner's lines are long and multi-axis — 10–14 words, 47% of them naming the
elbow as well as the hand — while the instructions the model is tested on are mostly short
and single-axis ("Lower my hand."). MDM conditions on a frozen CLIP text embedding, which is
close to a bag of words, so every extra direction a caption names dilutes the one being
asked for. With this flag every motion — each transplant included, measured on its own
landing — gets the lines `templated_captions.py` generates from its `motion_facts`: one
imperative per axis outside the dead band in **both** grammatical persons ("Lower my hand." /
"Lower your hand."), one two-clause line joining the two axes that move most ("Move my hand
down and straighten my elbow."), and two synonym paraphrases of the axis that moves most
("Bring my hand down.", "Drop my hand lower."), also in both persons. Axes are ranked by
travel in dead-band units so metres and radians compare; the elbow's depth axis has no
template (no short natural imperative for it) so it never contributes a line. Every line is
at most 10 words — inside MDM's 20-token caption truncation with room to spare — and is put
through the same `consistent_captions` gate the VLM lines face, so a template that stops
agreeing with `motion_facts`' word table shows up as a dropped line. It supersedes
`--consistent_captions`, whose work generated lines already do. The build prints a
`=== templated captions ===` block with lines per motion, unique lines, the register split
and the up:down / left:right line ratios against the motion ratios.

`correction_auto600_templated` is `correction_auto600_grounded`'s motions with that text —
byte-identical `new_joint_vecs` and splits (same clips, same seed, same draws), text the only
difference, so the two isolate captions from data. 1800 motions, 24058 lines / **153 unique**
(against the grounded set's 9862 / 2007 — a small vocabulary drawn many times, which is the
point), 13.4 lines per motion, max 9 words, registers 12921 first / 11137 second (the gap is
the one-per-motion two-clause line, written first-person), up:down 1.04 against a 1.09 motion
ratio and left:right 0.76 against 0.79 — closer than the grounded set's 0.65. 95 lines
dropped by the gate, all of them on the 19 motions whose every axis measures inside the dead
band, where the generator names the largest axis anyway and the gate cuts it back to one line
(the same fallback the VLM path takes when every line contradicts):
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir .../data/dataset_auto_correction/clips_auto100_grounded \
        .../data/dataset_auto_correction/clips_auto500_s{1,2,3,4} \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto600_templated \
    --transplants 2 --templated_captions
```

**The elbow-rich datasets.** Every checkpoint trained on the 600 default-paced clips has
essentially *no* text control over where the elbow goes — the up/down flip separates the two
instructions at Cohen's d ≈ 0 and the four elbow-position categories sit at 0.2–0.7, which is
the prior rather than the words — because half of those clips move the elbow less than the
2 cm dead band, so no caption in them could name an elbow direction. `clips_elbow500_s{1,2,3,4}`
fixes that at the source, and two datasets build on it (their grounded twins exist as well,
`correction_elbow500_grounded` and `correction_auto1100_grounded`, and are the same motions
with `autolabel.py --grounded` text):

```
# 500 elbow-rich clips alone
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir .../data/dataset_auto_correction/clips_elbow500_s{1,2,3,4} \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_elbow500_templated \
    --transplants 2 --templated_captions

# the 600 old clips plus the 500 elbow-rich ones
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir .../data/dataset_auto_correction/clips_auto100_grounded \
        .../data/dataset_auto_correction/clips_auto500_s{1,2,3,4} \
        .../data/dataset_auto_correction/clips_elbow500_s{1,2,3,4} \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto1100_templated \
    --transplants 2 --templated_captions
```

`correction_elbow500_templated`: 1499 motions (500 × (1 + 2 transplants), one clip's
transplants rejected), 1199/150/150 split, 23743 lines / **157 unique**.
`correction_auto1100_templated`: 3299 motions, 2639/330/330 split, 47744 lines / 167 unique —
the 600 old clips and the 500 new ones together. It is **not** a concatenation of the two
smaller builds: the 1499 elbow motions do reappear byte-identical, but merging a fourth clip
source shifts the transplant anchor stream, so the old clips' 1200 transplants land on
different naive frames (639 of `correction_auto600_templated`'s 1769 distinct arrays survive
— the base clips plus a few transplants that redrew the same anchor) and the ids are
renumbered. The elbow share of the text is what the clips bought: lines naming an elbow
direction (in / out / up / down) are 27.5% of the elbow-only set and 22.2% of the combined
one, against the old 600's dead-elbow captions. The grounded twins are 8480 lines / 1570
unique and 18364 lines / 2959 unique, with 34.6% / 29.3% elbow-direction lines — more varied
phrasing, an order of magnitude fewer draws per line.

**Paraphrase the templated text with an LLM instead of widening the vocabulary by hand.**
Templated captions are true by construction but come from ~170 lines, so the model meets
few of the ways people actually ask for a change. `paraphrase_captions.py` keeps every
templated line as the ground truth and asks a text-only LLM, once per distinct line-set,
for `--n` things a care recipient might say to request the same change — varied register,
verbs, abstraction, complaints as well as requests. Each paraphrase passes the builder's
own direction-word check (`motion_facts.asserted`: it may not claim a direction the source
lines do not state). The output is a new dataset dir whose `new_joint_vecs`, stats and
splits are the source's (motions symlinked) and whose texts are source + paraphrases, so a
fine-tune on it isolates language coverage. Completions cache in `<out>/paraphrases.json`.
```
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/paraphrase_captions.py \
    --src src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_elbow500_templated \
    --out src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_elbow500_paraphrased \
    --n 12   # --model gpt-6-luna, --workers 16 by default; ~1 min per 500 line-sets
```
`correction_elbow500_paraphrased` (2026-09-09): 554 line-sets drafted, 16214 of 17988
paraphrases kept (90%), **3250 unique lines** against the templated set's 157, on the same
1499 motions and splits.

**Speed from data: retimed copies plus tempo captions.** Every clip moves at the one pace its
`--max_angle_delta` gave the planner, and no caption says how fast anything moves (the VLM
sees still frames), so no checkpoint can read "slowly" or "quickly" (measured 2026-09-27:
both come out *slower* than the unmarked prompt), even though native pace already varies ~2x
between clip sets (auto sets ~3.2 mm/frame, elbow sets ~6.8, the 0.00375/0.005 elbow sets
~9-10.7). `build_dataset.py --retimes N` adds N copies of each clip whose described window
replays the run's own motion at another rate. The pinned prefix keeps the pace the arm really
had, so a clip no longer teaches "continue at the prefix's pace", and the clip length is
unchanged, so length cannot stand in for speed. The target *pace* — wrist speed over the
set's median clip's — is log-uniform within 3x, alternating faster and slower; a fast copy
that outruns the recorded motion holds its last frame, capped at 40% of the window. With
`--retimes` every motion's pace (originals and transplants at their clip's own) goes to
`<dataset>/paces.json`. `tempo_captions.py` then gives a text-only LLM each motion's lines and
its pace ("0.40 times the speed the caregiver usually moves your arm") and asks it to rewrite
every line so it also says how fast — briefly, as someone would say it in the moment while
their arm is being moved, wherever in the line it comes naturally, varying the wording. No
speed vocabulary is supplied, numbers/fractions/multiples and negations are ruled out, each
line keeps its source's wording, register and person, and paces close to usual come back
unchanged, so a request that says nothing about speed keeps meaning the usual pace. Every
line passes the direction-word gate of `paraphrase_captions.py`. Motions are symlinked;
completions cache in `<out>/tempo.json` per line-set and pace (a transplant shares its clip's).
```
C=src/uncertain_feedback/data_collection/data/dataset_auto_correction
DS=src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/build_dataset.py \
    --clips_dir $C/clips_auto100_vlm $C/clips_auto500_s{1,2,3,4}_vlm \
                $C/clips_elbow500_s{1,2,3,4,7,8,13,14,15,16}_vlm \
    --output_dir $DS/correction_auto1850_vlm_retime_cc --transplants 2 --retimes 2 --consistent_captions
uv run python src/uncertain_feedback/data_collection/dataset_auto_correction/tempo_captions.py \
    --src $DS/correction_auto1850_vlm_retime_cc --out $DS/correction_auto1850_vlm_tempo_cc   # --workers 32, ~80 min
```
**`--consistent_captions` is required with `--retimes`.** A slowed copy shows only the start
of its correction, which often still carries the pre-correction momentum, so the clip's own
lines stop describing it: on `clips_auto500_s1_vlm`, 22% of a clip's VLM lines contradict its
own measured motion at 1x and 45% at 0.4x. A checkpoint trained without the gate (see below)
turned "move my arm left, slowly" into a small drift the *other* way. The gate re-filters every
copy's lines against that copy's motion, dead band included, so a barely-moving slow copy is
not captioned with a direction it does not make. `motion_facts`' direction words skip tempo
idioms ("speed (it) up", "hurry up", "pick up the pace/speed", "slow (it) down"; "pick up my
arm" is still up), which assert no direction —
before, the gate read "speed up" as *up* and silently dropped every such line off an upward
motion, and CLIP alone reads it the same way (a checkpoint without these lines answered "speed
up, bring my hand in" by raising the hand).
`clips_elbow500_s{7,8,13,14,15,16}_vlm` (2026-09-28) are the faster-paced elbow sets copied
and captioned by `autolabel.py --n_captions 5` (stock prompt, `MPLBACKEND=Agg
QT_QPA_PLATFORM=offscreen` on a Wayland session), so fast motion also comes from full-length
native windows, not only from held-frame retimes. `correction_auto1850_vlm_tempo_cc`: 1850
clips -> 9249 motions, paces 34% below 0.7x / 42% 0.7-1.4x / 23% above 1.4x; the gate dropped
1708 of the copies' lines (3.1% of copies fell back to their least-contradictory line); 7550
motions carry tempo text, 0 multiples, 1.6% negations; "slow down" 22 lines, "speed up" 4,
"hurry" 60. (It was built before the "pick up <body part>" / "speed it up" / "slow it down"
refinement of the idiom guard, which touches very few lines.) Earlier builds, all dropped:
`correction_auto1850_vlm_tempo` (no direction gate), `correction_auto1100_vlm_tempo` (rates relative to each clip's own
pace, freely drafted lines — 11 words, polite "could you" openers, "twice as fast"; flagged by
an independent review), `_tempo2` (rewrites, but 14% of lines still quantified the pace),
`_tempo3` (four comparatives carried two thirds of the lines) and `_tempo4` (the 1100-clip
version of the current prompt, retimed copies only).

Fine-tune from the deployed weights with the two MDM flags described in CODEBASE_MAP §14
(`--clean_prefix 8`: the pinned history is fed un-noised in training and sampling, removing a
10-30 mm/frame opening rush every sample had; `--unfreeze_clip_layers 2`: CLIP's top two text
blocks train, since the frozen pooled embedding barely separates "slowly" from "quickly").
The deployed checkpoint's optimizer state is CUDA-`capturable`, so on CPU resume from a
directory holding only the weights:
```
SAVE=/home/eric/safe-contact/data/mdm_save   # the MDM submodule's save/ symlinks here
mkdir -p $SAVE/deployed_weights_only
ln -s $SAVE/correction_auto1100_vlm_lr1e5_26k/model000765000.pt $SAVE/deployed_weights_only/
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto1850_vlm_tempo_cc correction_auto1850_vlm_tempo_cc_cp_clip2_from_deployed 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --clean_prefix 8 --unfreeze_clip_layers 2 \
    --num_steps 5549 --save_interval 1000 \
    --resume_checkpoint $SAVE/deployed_weights_only/model000765000.pt
```
(7 epochs of 924 batches = 6468 steps, ~1.8 h on 20 CPU cores; the last checkpoint,
`model000771469.pt`, is the one evaluated — not selected on the probe prompts.)

**Outcome (2026-09-28, `mpc_demo_low1` person, 32 seed-locked samples per prompt, executed =
anchored trajectories, peak wrist m/frame, seeds 1-3).** Slow / unmarked / fast:
"move my arm left, slowly / – / quickly" 0.0017 / 0.0085 / 0.016; "raise my arm, slower /
– / faster" 0.0012 / 0.0050 / 0.026; "slow down / – / speed up, bring my hand in" 0.0020 /
0.0094 / 0.013; "move my hand forward, gently / – / hurry" 0.0066 / 0.0185 / 0.016 (hurry ≈
unmarked). The same ordering holds conditioned on a real executed history (`--history`) and on
four request families written only after training ("lift my hand, take your time / quick",
"easy / quick, move my arm out", "bring my elbow back, real slow / fast", "move my hand to my
chest, easy / quickly": slow-to-fast 2.8-11x). The deployed checkpoint answers "move my arm
left, slowly" *faster* than "…, quickly". A blind Claude judge (general-purpose agent, frames
extracted with ffmpeg, A/B order randomized, key kept apart) picked the faster of each slow/fast
video pair 12/12 (all high confidence) against 7/12 on the deployed checkpoint. Direction is
kept: cosine of mean net wrist displacement with the unmarked request, seed 1 — left slowly
+0.93 / quickly +0.94, forward gently +0.97 / hurry +1.00, bring in slow down +0.72.
**Limitations:** "speed up, bring my hand in" still also rises (cosine +0.32; +0.22 m up —
CLIP reads the "up", and only 4 training lines carry the idiom); "raise my arm, slower" moves
only ~3 cm in the 2.5 s window, and several slow outputs are smaller rather than stretched in
time; speed is relative to the dataset's median clip, not to the arm's current motion; slow
corrections cover little of a 50-frame window, after which the planner resumes its own pace,
and UQ clustering and learned costs ignore timing; one start pose was evaluated.

**Grounding regression — do not deploy this checkpoint as is.** On the first 20 cases of the
80-case grounding eval (`run_grounding.py --grounder mdm`, `clips_auto200_s5`), paired against
the deployed `correction_auto1100_vlm_lr1e5_26k@15k`:

| checkpoint | violation | arc progress | alignment | acceptable rate | diversity |
|---|---|---|---|---|---|
| deployed (guidance 2.5) | 0.018 | 0.333 | 0.389 | 0.70 | 0.764 |
| speed checkpoint, guidance 2.5 | 0.064 | 0.587 | 0.268 | 0.35 | 0.445 |
| speed checkpoint, `--guidance 1.5` | 0.041 | 0.604 | 0.407 | 0.25 | 0.551 |

The corrections go further along the oracle path and, at guidance 1.5, point the same way
(alignment paired +0.02 ± 0.12), but the 500-sample menu is less diverse (paired −0.21 ± 0.05)
and far less often holds a zero-violation option, which is the premise of the UQ layer. Endpoint
spread of 48 unmarked samples (demo start) at matched 1000 steps is 0.41x travel with CLIP
unfrozen and 0.48x frozen, against 0.65x for the deployed checkpoint and 0.71-0.75x for the
earlier `_tempo4` builds, so the loss comes mostly from the final dataset rather than from
CLIP — plausibly because once 82% of motions state their pace, an unmarked request means one
pace instead of the spread of speeds and extents it used to sample. Speed control is therefore
a trade-off against menu coverage here, not a free improvement.

`evaluation/speed_probe.py` samples prompts seed-locked from one person, prints each prompt's
peak wrist speed and frames-to-half-displacement (not the window mean, which cannot tell a
fast move that stops early from a slow one), and with `--video_dir` renders one sample per
prompt as `prompt_NN.mp4`. `--history <(T, 7) .npy>` conditions on arm states the person has
just executed, as the planner path does; without it the prefix is the configured pose held
still, as in the demo runner:
```
uv run python evaluation/speed_probe.py --model_path <checkpoint.pt> \
    --prompts "move my arm to the left" "move my arm to the left slowly" "move my arm to the left quickly" \
    --video_dir outputs/speed_probe   # --mpc_config evaluation/conf/mpc_demo_low1.yaml, 32 samples, 50 frames
```

Fine-tune on it from the **stock** checkpoint. `finetune_standing.sh` already resumes from
`./save/humanml_enc_512_50steps/model000750000.pt`, so pass no `--resume_checkpoint`
(MDM's argparse is last-flag-wins, so passing one would override it). Note the runner
hardcodes `--num_steps 5000`; a longer run needs an explicit override in the trailing args:
```
# ran 2026-08-18: matches the deployed lr/steps recipe — MODE COLLAPSED, see below
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_demo1 correction_demo1_lr1e7_10k 1e-7 \
    --num_steps 10000 --gen_during_training --start_pose mdm_sit_pose.pt --n_prefix 8

# ran 2026-08-18: the usable checkpoint
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_demo1 correction_demo1_lr1e5_5k 1e-5 \
    --gen_during_training --start_pose mdm_sit_pose.pt --n_prefix 8

# ran 2026-08-27: same recipe on the auto-labeled 100-clip set — BEST SO FAR.
# Diverse and genuinely text-steered: the first checkpoint whose "down" prompts
# actually move the wrist down. 797 s wall, 21 checkpoints, 6.1 GB.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto100 correction_auto100_lr1e5_5k 1e-5 \
    --gen_during_training --start_pose mdm_sit_pose.pt --n_prefix 8

# NOT YET RUN: same recipe on the dual-register, motion-consistent rebuild of the same
# clips. The motion count is unchanged (500), so 5000 steps is still ~80 epochs; add
# --save_interval 1000 to write 6 checkpoints (~1.8 GB) instead of 21 (~6.1 GB).
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto100_v2 correction_auto100_v2_lr1e5_5k 1e-5 \
    --gen_during_training --start_pose mdm_sit_pose.pt --n_prefix 8

# NOT YET RUN: the 600-clip grounded set. 1800 motions x 0.8 = 1440 train ids is 180 steps
# per epoch at batch 8, so 15000 steps is ~83 epochs — the same epoch budget as the runs
# above, not 3x the training. Trailing args are forwarded verbatim after the runner's own
# --num_steps 5000 --save_interval 250, and MDM's argparse is last-flag-wins, so these
# override them. NO --gen_during_training: it re-samples the test split at every save.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto600_grounded correction_auto600_grounded_lr1e5_15k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 15000 --save_interval 1000

# ran 2026-09-02: the same recipe and motions with templated short captions.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto600_templated correction_auto600_templated_lr1e5_15k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 15000 --save_interval 5000

# ran 2026-09-02: CURRICULUM — a short grounded phase on top of the templated model.
# BEST 600-clip result so far at the 2419-step checkpoint (model000767500.pt); the full
# 5000 steps overshoots and gives the grounded up-bias back, so stop early.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto600_grounded correction_auto600_templated_then_grounded_5k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 5000 --save_interval 2500 \
    --resume_checkpoint /share/bhattacharjee/eric_data/mdm_save/correction_auto600_templated_lr1e5_15k/model000765081.pt

# ran 2026-09-02: the ELBOW-RICH sets, both with templated captions. 2639 train ids is
# 329 steps per epoch, so 26500 steps is ~80 epochs — the same epoch budget again; the
# 500-clip set's 1199 train ids need only 12000 steps for it.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto1100_templated correction_auto1100_templated_lr1e5_26k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 26500 --save_interval 5000

bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_elbow500_templated correction_elbow500_templated_lr1e5_12k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 12000 --save_interval 5000

# NOT RUN: the grounded set again, but continuing the DEPLOYED weights rather than the
# stock base — the trailing --resume_checkpoint overrides the runner's.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto600_grounded correction_auto600_grounded_from_deployed_10k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 10000 --save_interval 5000 \
    --resume_checkpoint /share/bhattacharjee/eric_data/mdm_save/correction_auto100_lr1e5_5k/model000755051.pt

# ran 2026-09-08: CONTINUE THE DEPLOYED WEIGHTS on 200 new default-paced clips. 799 train
# ids is 100 steps per epoch, so 8000 steps is ~80 epochs; model + optimizer state resume
# from the deployed checkpoint, so the step counter starts at 755051.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto200_s5 correction_auto200_s5_from_deployed_8k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 8000 --save_interval 2000 \
    --resume_checkpoint /home/eric/safe-contact/data/mdm_save/correction_auto100_lr1e5_5k/model000755051.pt
# launched 2026-09-09 02:17 as one chain (outputs/mdm_overnight_20260909/run_chain.sh, logs
# and `grounding_*` results there, chain.log for timing): the paraphrase-augmented twins of
# the templated sets, a local retrain of the templated E500 control, and a 1000-clip set with
# pacing diversity (clips_elbow500_s5-8: seeds 5-6 at max_angle_delta 0.0025, s7 at 0.00375
# with --trigger_window 4 33, s8 at 0.005 with --trigger_window 3 25, all with the
# since-removed 0.03 m elbow-travel floor), built templated then paraphrased. Each checkpoint is scored with run_grounding.py
# (mdm grounder, clips_auto200_s5, 20 cases) next to the deployed checkpoint.
# CAVEAT: the chain's first elbow1000/elbow2000 builds silently held only the 500 captioned
# clips (templated builds skipped uncaptioned runs until the 2026-09-09 fix), so those two
# checkpoints are E500-paraphrased trained 2x/4x longer and were renamed
# `correction_elbow500_paraphrased_lr1e5_24k` / `_48k`. run_chain2.sh (11:38) rebuilt the
# real 1000- and 2000-clip sets, trained `correction_elbow1000_paraphrased_lr1e5_24000` and
# `correction_elbow2000_paraphrased_lr1e5_48000`, and extended every score to 80 cases.
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_elbow500_paraphrased correction_elbow500_paraphrased_lr1e5_12k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 12000 --save_interval 4000
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_elbow500_templated correction_elbow500_templated_lr1e5_12k_local 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 12000 --save_interval 4000
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto1100_paraphrased correction_auto1100_paraphrased_lr1e5_26k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 26500 --save_interval 5000
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_elbow1000_paraphrased correction_elbow1000_paraphrased_lr1e5_24k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --num_steps 24000 --save_interval 6000
```

**Results (2026-09-09, `run_grounding.py --grounder mdm`, `clips_auto200_s5`, 80 cases, final
checkpoint of each run; mean ± SE; paired deltas are against `elbow500_templated_local` on the
same 80 cases, so the `elbow500_*` rows differ from it in TEXT ONLY).** Higher is better for
arc progress, alignment and acceptable rate; lower for violation. Analysis script:
`outputs/mdm_overnight_20260909/analyze_grounding.py`.

| checkpoint | motions | unique lines | arc progress | Δ paired | alignment | Δ paired | violation | acceptable | diversity |
|---|---|---|---|---|---|---|---|---|---|
| `deployed` (`correction_auto100_lr1e5_5k`) | 500 | ~700 | 0.488 ± 0.062 | +0.17 ± 0.11 | 0.138 ± 0.053 | −0.08 ± 0.06 | 0.009 | 0.74 | 0.710 |
| `elbow500_templated_lr1e5_12k_local` (control) | 1499 | 157 | 0.322 ± 0.111 | — | 0.220 ± 0.048 | — | 0.009 | 0.83 | 0.737 |
| `elbow500_paraphrased_lr1e5_12k` | 1499 | 3250 | 0.455 ± 0.090 | +0.13 ± 0.09 | 0.280 ± 0.051 | +0.06 ± 0.06 | 0.009 | 0.76 | 0.723 |
| `elbow500_paraphrased_lr1e5_48k` (4x steps) | 1499 | 3310 | 0.434 ± 0.104 | +0.11 ± 0.15 | 0.333 ± 0.052 | +0.11 ± 0.07 | 0.011 | 0.76 | 0.716 |
| `auto1100_paraphrased_lr1e5_26k` (deployed 2026-09-09 to 2026-09-16) | 3299 | 5257 | 0.511 ± 0.068 | +0.19 ± 0.12 | 0.390 ± 0.047 | +0.17 ± 0.06 | **0.007** | **0.84** | **0.765** |
| **`auto1100_vlm_lr1e5_26k/model000765000.pt` (15k steps; DEPLOYED 2026-09-16)** | 3300 | 2729 | 0.609 ± 0.066 | +0.10 ± 0.09 | **0.432 ± 0.041** | +0.04 ± 0.06 | 0.011 | 0.74 | 0.737 |
| `elbow1000_paraphrased_lr1e5_24000` | 2995 | 4241 | **0.619 ± 0.072** | **+0.30 ± 0.10** | 0.285 ± 0.041 | +0.06 ± 0.06 | 0.012 | 0.78 | 0.702 |
| `elbow2000_paraphrased_lr1e5_48000` | 5994 | 5374 | 0.589 ± 0.085 | +0.27 ± 0.10 | 0.320 ± 0.048 | +0.10 ± 0.07 | 0.022 | 0.63 | 0.657 |

**Pure-VLM control (2026-09-15).** The same 1100 clips recaptioned by `autolabel.py --n_captions 5`
(stock prompt, no fact filter, no augmentation; clip-set copies `clips_*_vlm`, dataset
`correction_auto1100_vlm`, same fine-tune recipe, checkpoints every 5000 steps evaluated on the same
80 cases in `outputs/vlm_dataset_20260915/grounding_auto1100_vlm*`). Alignment peaks at 15k steps
(0.43) and then oscillates (0.28 / 0.33 / 0.35 at 20k / 25k / 26.5k); "hand down" utterances and
upper bounds on abduction, elevation and elbow flexion are where it trails the paraphrased text, and
acceptable rate never reaches the paraphrased run's 0.84. The 15k checkpoint was deployed 2026-09-16 as the
first checkpoint to match the paraphrased run on alignment; the paraphrased-vs-VLM caption question is
one seed each and not settled.

Reading: (1) **paraphrasing the templated text helps on identical motions** — every
`*_paraphrased` row beats the templated control on arc progress and alignment, and the 1100-set
paraphrase is the only one whose alignment gain (+0.17 ± 0.06) is clearly significant; (2)
**more clips help arc progress** (elbow1000 +0.30 ± 0.10 over the control and above the
deployed checkpoint), (3) but the 2000-clip run (seeds 9–16 add faster pacings) buys arc
progress with more violation and a 0.63 acceptable rate, i.e. it overshoots the hidden bound
more often — pacing diversity or 320 epochs at lr 1e-5 is the suspect, not clip count per se;
(4) 4x longer training on the 500-clip set changes nothing significant. Best single
checkpoint for the simulated user's chooser: `elbow1000_paraphrased` on progress,
`auto1100_paraphrased` on alignment/violation/acceptability.

**Keep MDM's prior: fine-tune with HumanML3D replay (2026-10-17).** Every correction-only
fine-tune above stops being a human-motion prior: on HumanML3D's own test prompts the
deployed checkpoint sits down and moves only its left arm for every caption (100% seated,
1 cm of root travel on walking prompts, R@3 0.18 against base MDM's 0.72; `evaluation/run_prior.py`,
below). On the earlier `correction_auto100` fine-tune the collapse was already complete at its
first checkpoint, 250 steps at lr 1e-5 (scored against base-MDM samples; not re-measured for
the deployed recipe). Replay
fixes the data instead of the schedule: HumanML3D, rebuilt from AMASS with the official
scripts on `DATA_DIR` (`consts.HUMANML3D_DIR`; AMASS's license forbids redistributing it, so it
is not downloadable — `DATA_DIR/humanml3d_build/` holds the build), is mixed into the
correction set so every batch rehearses the original distribution, and seated left-arm
motion stays tied to correction captions. The mix is symlinks only; corrections are repeated
under distinct ids, since a repeated id in `train.txt` would push the humanml loader's
longest motions out of reach. `--repeats 9` makes the 1100-clip set ~1:1 with HumanML3D's
23384 train motions, and `--batch_size 16` keeps the deployed recipe's ~8 correction clips
per step:
```
uv run python src/uncertain_feedback/data_collection/dataset_replay_mix/build_dataset.py \
    --corrections src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto1100_vlm \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto1100_vlm_hml50 \
    --repeats 9
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto1100_vlm_hml50 correction_auto1100_vlm_hml50_lr1e5_20k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --batch_size 16 --num_steps 20000 --save_interval 5000
```
Score each checkpoint on both sides: `run_prior.py` for HumanML3D and the 80-case
`run_grounding.py --grounder mdm` on `clips_auto200_s5` for corrections.

Each id's first letter is its clip's source (`C…` correction, `H…` HumanML3D), which
`train_leftarm.py` reads for the distillation of the recipe below and for `--correction_fraction`;
the captions are the sources' own. (The recipe search marked the source with a "sks " prefix on every
HumanML3D caption instead — `--tag`, read by `train_leftarm.py --uncond_tag` — until commit e0fc8d1.)

Other correction shares: build the mix with `--repeats 1` and pass
`--correction_fraction F` (a `train_leftarm.py` flag, forwarded by `finetune_standing.sh`), which
draws F of every batch from the correction clips by weighted sampling. Do not reach a higher
share by repeating clips: the humanml loader keeps every entry in RAM and its 8 workers
copy-on-write it, so `--repeats 27` (94,664 entries, 3:1) is OOM-killed at a 32 GB job limit,
and the killed run's workers stay alive as orphans holding the memory.
```
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto1100_vlm_hmlmix correction_auto1100_vlm_mix75_lr1e5_20k 1e-5 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --batch_size 16 --correction_fraction 0.75 \
    --num_steps 20000 --save_interval 5000
```

**Result (2026-10-17, re-checked 2026-10-20): the prior is kept, and the corrections change
little once direction is measured robustly.** HumanML3D side (4198 test motions, FID against
the real motions, `seated` = pelvis below 0.75 m, which in real data also covers crawling,
kneeling and squatting):

| checkpoint | R@3 | FID | diversity | seated | walk travel |
|---|---|---|---|---|---|
| ground truth | 0.773 | 0 | 9.34 | 0.08 | 3.31 m |
| base MDM | 0.728 | 0.38 | 9.60 | 0.11 | 3.72 m |
| deployed `auto1100_vlm` 15k | 0.178 | 76.4 | 1.69 | 1.00 | 0.01 m |
| replay 5k / 10k / 15k / 20k | 0.729 / 0.743 / 0.740 / 0.746 | 0.63 / 0.44 / 0.53 / 0.51 | ~10.0 | 0.08–0.09 | ~3.9 m |

Corrections side (80 cases; Δ is paired against the deployed checkpoint re-run in the same tree):

| checkpoint | arc progress (Δ) | alignment (Δ) | violation | acceptable |
|---|---|---|---|---|
| deployed | 0.536 | 0.401 | 0.012 | 0.72 |
| replay 5k | 0.443 (−0.09 ± 0.07) | −0.117 (−0.52 ± 0.07) | 0.011 | 0.85 |
| replay 10k | 0.477 (−0.06 ± 0.07) | −0.140 (−0.54 ± 0.07) | 0.010 | 0.74 |
| replay 15k | 0.340 (−0.20 ± 0.10) | −0.108 (−0.51 ± 0.07) | 0.008 | 0.79 |
| replay 20k | 0.437 (−0.10 ± 0.08) | 0.104 (−0.30 ± 0.07) | 0.009 | 0.85 |
| replay 20k, `--guidance 5` / `7.5` | 0.462 / 0.506 | 0.115 / 0.024 | 0.010 / 0.024 | 0.71 / 0.64 |

The body still stays seated through a correction with the body unpinned (pelvis travel 4–9 mm
against base MDM's 0.43 m), and HumanML3D prompts naming the left arm or hand do not leak
into the seated mode (6.5–9.5% seated, real data 7.7%). On HumanML3D, replay's R@3 is at or
slightly above base (Δ +0.000…+0.018) and its FID slightly above (Δ +0.06…+0.25; paired
bootstrap 95% CIs over test motions exclude 0 except R@3 at 5k), against deployed's +76.

The alignment column does not show a direction regression. `alignment` is the cosine of the
correction's last frame-step against one oracle segment, and replay's clips settle back as they
stop: 60–94% of its menu candidates end on a reversed step (deployed 7%), and dropping one final
frame flips replay 20k's score in 34% of cases. Scored as the cosine between the correction's
net change and the oracle's (in the five features, or in wrist position), replay at the default
guidance trails deployed by 0.10–0.16 (p 0.01–0.18 per checkpoint); guidance 5 and 7.5 are within
noise of deployed (7.5 doubles violation), and replay 5k/20k accept more cases (0.85 vs 0.72,
exact McNemar p 0.03). Absolute agreement is low for every model (deployed: 0.25 in features,
0.17 in wrist position). The per-feature
medians reported earlier (abduction −0.33, elevation −0.43) are not significant in paired tests
and do not repeat across checkpoints. Deployed's 15k checkpoint was chosen as the best of six on
these same 80 cases, so compare recipes on `clips_auto200_s5` runs 80–199 (`--first-case 80
--n-cases 120`), which nothing was ever chosen on. There, deployed's stored alignment is 0.27, not
0.40. Pooling two MDM seeds per case (`--seed 0` and `--seed 1`), on `direction` (the net-change
cosine `run_grounding.py` now reports; 112 of the 120 cases have an oracle that moves past the
dead band) deployed scores 0.236 and replay 20k 0.165 (paired p 0.11), with mean arc progress
0.33 vs 0.50 (p 0.007). Replay 20k at `--guidance 5` scores 0.225 (p 0.71) with arc progress 0.50
(p 0.94); violation and acceptable rate are unchanged, menus slightly less diverse (−0.03).
At guidance 5 replay 20k is also a slightly better HumanML3D prior than base MDM at its standard
2.5 (R@3 0.749 vs 0.728, FID 0.30 vs 0.38; paired bootstrap CIs exclude 0). These are two-seed
comparisons, and the recipe search below found deployed's seeds 0/1 at the low end of its 8-seed
range (direction 0.31, arc progress 0.60 over 8 seeds), so the guidance-5 match is unconfirmed.
Re-scoring scripts and the full audit: `outputs/hml50_eval/audit/` in the
`mdm-prior-preservation` worktree.

**Matching the deployed model with replay (recipe search 2026-10-20/21; fresh-case tests 2026-10-26/11-01).**
Goal: a replay fine-tune that grounds corrections as well as the deployed correction-only
checkpoint at its own inference settings (guidance 2.5, same sampler, menu and chooser) while
keeping the HumanML3D prior, with nothing a paper would have to defend beyond standard practice.
Pre-registered in `outputs/recipe_search/PROTOCOL.md` (same worktree; 23 rounds, every entry
timestamped against the results it had seen, adaptive rounds and deviations disclosed). From round
2 on, no grounding result picks a checkpoint: each run is stopped at the EARLIEST checkpoint whose
HumanML3D prior passes (R@3 ≥ base − 0.02, FID < 1, seated within 0.03 of real; from round 12
confirmed on the mean of three sampling seeds).

**Outcome (round 22, equivalence on 400 fresh cases): matched, with the data sources fully
mixed.** K-ndsh = K-nd (round 21, below) with MDM's own caption dropout in place of the source-aware
one (`--shared_dropout` instead of `--tag_null`): a dropped caption of either source becomes the empty
condition, so the unconditional model learns from corrections and HumanML3D alike and no input is
reserved for one source. Tested once on new cases (`clips_auto400_s11`: the test set's generator at
seed 11, templated instructions; nothing selected on them), three parent/K-ndsh pairs × 8 MDM seeds,
all on RTX 3090s, preempted runs re-run uninterrupted, TOST with round 19's margins:

| 400 fresh cases (templated instructions), 3 pairs × 8 MDM seeds | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| correction-only parents | 0.252 | 0.548 | 0.013 | 0.78 | 0.721 |
| K-ndsh (mixed dropout, distilled replay), Δ [90% CI] | **+0.003 [−0.005, +0.011]** | **−0.001 [−0.012, +0.011]** | +0.000 [−0.001, +0.001] | −0.005 [−0.011, +0.001] | **−0.000 [−0.002, +0.002]** |
| margin (equivalent iff the CI lies inside) | ±0.036 | ±0.053 | | | ±0.014 |
| per pair: vs deployed / seed 11 / seed 12 | +0.003 / +0.007 / +0.000 | −0.003 / +0.008 / −0.007 | +0.000 / −0.001 / +0.000 | −0.014 / +0.000 / −0.000 | −0.005 / +0.000 / +0.004 |
| parent − parent: deployed − D11 / deployed − D12 / D11 − D12 | +0.014 / −0.008 / −0.022 | +0.034 / +0.003 / −0.031 | −0.006 / +0.002 / +0.008 | +0.059 / −0.008 / −0.068 | +0.085 / −0.002 / −0.087 |

Equivalent on all three, each inside the strict margins too, every CI covering 0. The prior holds:
three-seed-mean R@3 / FID / seated K10-ndsh (6500 steps) 0.713 / 0.41 / 0.109, K11-ndsh (5500) 0.708 /
0.46 / 0.105, K12-ndsh (7500) 0.715 / 0.34 / 0.093. This is the recommended recipe (below).

**Round 23: the same under the VLM's instructions.** The benchmark's instructions come from the VLM
captioner, so the same six checkpoints were tested once more on 400 new cases captioned by it
(`clips_auto400_s12`: generator seed 12, gpt-5.6-luna with s5's caption prompt, $0.35 of API), same
design and margins:

| 400 fresh cases (VLM instructions), 3 pairs × 8 MDM seeds | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| correction-only parents | 0.282 | 0.536 | 0.015 | 0.72 | 0.699 |
| K-ndsh, Δ [90% CI] | **+0.001 [−0.007, +0.009]** | **+0.007 [−0.003, +0.017]** | −0.001 [−0.001, −0.000] | +0.002 [−0.004, +0.009] | **+0.001 [−0.002, +0.003]** |
| per pair: vs deployed / seed 11 / seed 12 | +0.013 / −0.009 / −0.000 | +0.009 / −0.009 / +0.021 | −0.001 / +0.001 / −0.002 | −0.002 / −0.003 / +0.013 | −0.004 / +0.001 / +0.005 |

Equivalent on all three, inside the strict margins too: the recipe holds under both instruction
styles. The narrower VLM menus seen in development (round 18's cases, K10-ndsh vs deployed, one pair:
diversity −0.011) do not recur (−0.004 for that pair here).

**Outcome (round 21, equivalence on 400 fresh cases): matched, menus included.** K-nd = K (round
20, below) with the trained model's dropout layers off while it is distilled
(`--distill_without_dropout`), so the student and the frozen copy are the same network function and
the distillation term has no dropout floor to pull against. Tested once on new cases
(`clips_auto400_s10`: the test set's generator at seed 10, templated instructions; nothing selected on
them), three parent/K-nd pairs × 8 MDM seeds, all on RTX 3090s, preempted runs re-run uninterrupted,
TOST with round 19's margins:

| 400 fresh cases (templated instructions), 3 pairs × 8 MDM seeds | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| correction-only parents | 0.257 | 0.525 | 0.012 | 0.78 | 0.732 |
| K-nd (distilled replay, no dropout floor), Δ [90% CI] | **−0.013 [−0.021, −0.006]** | **−0.008 [−0.017, +0.002]** | −0.000 [−0.001, +0.000] | +0.003 [−0.003, +0.009] | **+0.004 [+0.003, +0.006]** |
| margin (equivalent iff the CI lies inside) | ±0.036 | ±0.053 | | | ±0.014 |
| per pair: vs deployed / seed 11 / seed 12 | −0.003 / −0.018 / −0.019 | −0.002 / −0.011 / −0.010 | +0.001 / −0.001 / +0.000 | +0.001 / +0.002 / +0.006 | −0.002 / +0.018 / −0.002 |
| parent − parent: deployed − D11 / deployed − D12 / D11 − D12 | −0.013 / −0.026 / −0.013 | +0.019 / −0.007 / −0.026 | −0.003 / +0.003 / +0.005 | +0.044 / −0.011 / −0.054 | +0.071 / −0.003 / −0.074 |

Equivalent on all three, each also inside the strict margins (0.024 / 0.035 / 0.009). Direction is
0.013 lower and its CI excludes 0, a third of the margin and inside the parents' own spread
(0.013–0.026). Unlike round 20's K the menus are not narrower. The prior holds, and it returns
sooner: three-seed-mean R@3 / FID / seated K10-nd (7000 steps) 0.712 / 0.55 / 0.094, K11-nd (6500)
0.710 / 0.53 / 0.090, K12-nd (6500) 0.711 / 0.41 / 0.096. Development on round 18's VLM-captioned
cases (K10-nd vs deployed, one pair, selects nothing) also kept the menu: direction −0.012, arc
+0.009, diversity +0.002, where K10 had lost 0.044 diversity.

**Outcome (round 20, equivalence on 400 fresh cases): matched; under VLM instructions the menus
are slightly narrower.** K = the correction-only model
continued on the 1:1 HumanML3D replay mix with source-aware text dropout at lr 3e-6 (V, below)
plus knowledge distillation: on every correction clip the loss also pulls the denoiser's output
toward a frozen copy of the model it continues (`train_leftarm.py --distill_weight 10`), so the
parent's correction behaviour is held while the replay clips restore the prior; stopped by the
prior rule (10000–10500 steps). Tested once on new cases (`clips_auto400_s8`: the test set's
generator at seed 8, templated instructions as in round 19; nothing selected on them), three
parent/K pairs — deployed and its recipe retrained at seeds 11 and 12 — × 8 MDM seeds, all on RTX
3090s, preempted runs re-run uninterrupted; TOST against margins fixed in round 19 as the largest
parent − parent difference on round 18's cases:

| 400 fresh cases (templated instructions), 3 pairs × 8 MDM seeds | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| correction-only parents | 0.251 | 0.506 | 0.014 | 0.78 | 0.728 |
| K (distilled replay), Δ [90% CI] | **+0.006 [−0.004, +0.015]** | **+0.005 [−0.009, +0.019]** | −0.001 [−0.002, −0.000] | +0.006 [−0.002, +0.014] | **−0.007 [−0.011, −0.004]** |
| margin (equivalent iff the CI lies inside) | ±0.036 | ±0.053 | | | ±0.014 |
| per pair: vs deployed / seed 11 / seed 12 | +0.021 / −0.009 / +0.004 | +0.023 / −0.014 / +0.005 | −0.000 / −0.002 / −0.001 | −0.003 / +0.014 / +0.007 | −0.021 / +0.010 / −0.010 |
| parent − parent: deployed − D11 / deployed − D12 / D11 − D12 | −0.027 / −0.009 / +0.017 | −0.025 / −0.000 / +0.025 | −0.004 / +0.003 / +0.006 | +0.030 / −0.021 / −0.051 | +0.073 / −0.004 / −0.078 |

Equivalent on all three, direction and arc progress also inside the stricter mean-pairwise margins
(0.024 / 0.035); diversity is 0.007 lower (inside its margin, not the strict 0.009). The prior
holds: three-seed-mean R@3 / FID / seated K10 0.715 / 0.62 / 0.092, K11 0.710 / 0.61 / 0.088, K12
0.715 / 0.63 / 0.087 (base MDM 0.728 / 0.38 / 0.106; deployed 0.178 / 76.4 / 1.00). Costs: about
twice V's continuation (10000–10500 steps, ~37% more time per step for the frozen copy's two
extra forward passes). These instructions are templated (single-axis, true of the clip by
construction). Under the VLM's instructions (round 18's 200 cases, a secondary check registered
before it ran) grounding accuracy holds — direction +0.004 [−0.010, +0.018], arc progress −0.000
[−0.023, +0.022] — but the menu is narrower, diversity −0.022 [−0.026, −0.017] (outside its 0.014
margin), and the acceptable rate lower, −0.030 [−0.043, −0.017]; mostly K10 (−0.044 diversity, −0.046
acceptable vs deployed; K11 −0.014 / −0.024, K12 −0.008 / −0.019), a cost V did not have (V10 −0.008
diversity there).

Why V fell short and distillation fixes it (round 20's development, on round 19's cases): the
same continuation on the corrections alone, with no replay (C2), loses exactly V's direction
against deployed (−0.032 vs V's −0.032) — the cost is continuing the correction-only model at
all, not the replay, whose own cost is ~0.03 arc progress; raising V's guidance to 3.5 recovers
direction and arc but narrows the menu (diversity −0.021); distillation at weight 1 barely moves
V, at weight 10 it removes the loss (direction +0.008, arc +0.007 vs deployed) while the prior
still returns, if more slowly.

**Outcome (round 18, confirmatory, on fresh cases).** Continuing a correction-only model with
HumanML3D replay under source-aware text dropout at lr 3e-6 (V: the recipe below without distillation), stopped by that
prior rule (4500–5000 steps), restores the prior — three-seed-mean R@3 0.709–0.713 vs base MDM's
0.728, FID 0.58–0.72, seated 0.090–0.095, where deployed scores 0.178 / 76.4 / 1.00 — and is
non-inferior to the model it continues. The test ran once, on 200 new cases (`clips_auto200_s6`:
the test set's generator at seed 6, captioned with the same model and prompt; nothing selected on
it), over three parent/continuation pairs — deployed, and deployed's recipe retrained at seeds 11
and 12 — × 8 MDM seeds, all on RTX 3090s, against a margin fixed beforehand (0.05; non-inferior iff
the 90% case-bootstrap CI's lower bound clears −0.05):

| 200 fresh cases, 3 pairs × 8 MDM seeds | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| correction-only parents | 0.263 | 0.541 | 0.011 | 0.77 | 0.728 |
| replay continuations (lr 3e-6), Δ [90% CI] | **−0.019 [−0.037, −0.001]** | **−0.006 [−0.033, +0.021]** | +0.000 | −0.002 | **+0.003 [−0.004, +0.009]** |
| per pair: vs deployed / seed 11 / seed 12 | −0.023 / −0.016 / −0.018 | +0.008 / −0.025 / −0.000 | +0.001 / +0.001 / −0.001 | −0.026 / +0.003 / +0.018 | −0.008 / +0.003 / +0.013 |

Non-inferior on all three: direction drops by ~0.02 — consistently in every pair, its CI excludes 0
— inside the margin; arc progress and diversity are unchanged. Before round 18 the search judged
single runs against the deployed checkpoint on `clips_auto200_s5` runs 80–199, which every round
consulted (8 MDM seeds each, per-case means, paired Wilcoxon, [95% case-bootstrap CI]; a "match"
needed direction, arc progress and diversity within 0.05 and not significantly lower). There the
lr-1e-5 version of the recipe matched the deployed checkpoint in one run of three, but the deployed
checkpoint is itself a favourable draw (its recipe at seeds 11 and 12 trails it too), and pooled
over three seeds per recipe the lr-1e-5 version met that rule only at its margin (direction −0.022,
arc −0.038, p 0.06–0.07) — which is why round 18 compared each continuation with its own parent.

**Outcome (round 19, equivalence, on 400 more fresh cases): not equivalent.** Round 18's margin was
the search's own rule, so round 19 asked whether the continuation's effect is smaller than what
retraining the correction-only recipe with another seed changes anyway — margins fixed beforehand
as the largest parent − parent difference on round 18's cases (direction 0.036, arc progress
0.053, position diversity 0.014; equivalent iff the 90% CI lies inside ±margin). The same six
models × 8 MDM seeds on `clips_auto400_s7` (the test set's generator at seed 7), captioned by the
repo's templated captioner rather than the VLM, to spend nothing on the API — so these utterances
are single-axis and true of the clip by construction, and absolute scores are not comparable with
round 18's:

| 400 fresh cases (templated instructions), 3 pairs × 8 MDM seeds | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| correction-only parents | 0.263 | 0.533 | 0.012 | 0.78 | 0.733 |
| replay continuations (lr 3e-6), Δ [90% CI] | **−0.030 [−0.042, −0.017]** | **−0.038 [−0.054, −0.022]** | −0.001 | −0.002 | **+0.001 [−0.002, +0.005]** |
| per pair: vs deployed / seed 11 / seed 12 | −0.032 / −0.017 / −0.039 | −0.061 / −0.008 / −0.046 | −0.001 / −0.001 / −0.001 | −0.020 / +0.008 / +0.006 | −0.003 / +0.013 / −0.007 |
| parent − parent: deployed − D11 / deployed − D12 / D11 − D12 | −0.006 / −0.001 / +0.004 | +0.038 / +0.019 / −0.019 | −0.004 / +0.001 / +0.005 | +0.054 / +0.012 / −0.043 | +0.061 / −0.000 / −0.061 |

Diversity is equivalent; direction and arc progress are not — under templated instructions the
three correction-only parents agree on direction to within 0.006, and every continuation trails
its parent by 0.017–0.039. So V keeps the HumanML3D prior, menu diversity,
violation and acceptable rate, at a small, consistent grounding cost against the model it
continues: direction −0.019 (VLM instructions) to −0.030 (templated), arc progress −0.006 to
−0.038.

| earlier rounds, runs 80–199 of `clips_auto200_s5` (8 MDM seeds each; Δ vs the deployed checkpoint) | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| deployed (`correction_auto1100_vlm_lr1e5_26k` 15k, seed 10, best of six on runs 0–79) | 0.308 | 0.604 | 0.012 | 0.79 | 0.738 |
| D11 / D12: deployed's recipe, training seeds 11 / 12, 15k | −0.044 / −0.031 | −0.051 / −0.076 (p 0.01) | −0.000 / −0.002 | −0.019 / −0.002 | −0.025 (p 0.007) / +0.008 |
| **U1z: replay recipe (below), seed 10, 2000 steps** | **+0.002 [−0.05, +0.06]** | **−0.035 [−0.09, +0.02]** | −0.000 | −0.019 | **−0.008 [−0.024, +0.010]** |
| U1r / U12: the same recipe, seeds 11 / 12 (2000 / 3000 steps) | −0.078 (p 0.004) / −0.065 (p 0.003) | −0.130 (p 5e-6) / −0.075 (p 0.005) | −0.004 / −0.002 | +0.001 / +0.004 | +0.012 / +0.002 |
| U1: seed 10, picked at 6000 by its replay-null prior | −0.066 (p 0.015) | −0.067 (p 0.011) | −0.002 | −0.005 | +0.016 |
| T2: tagged replay, correction-only null, 21000 | −0.042 | −0.059 | −0.001 | −0.030 | −0.037 (p 6e-5) |
| R7: deployed + 4750 steps 1:1 replay, lr 3e-6 | +0.015 | −0.010 | +0.000 | −0.021 | −0.023 (p 0.0004) |
| R5: deployed + 1750 steps 1:1 replay, lr 1e-5 | +0.002 | −0.028 | −0.001 | −0.024 | −0.016 (p 0.03) |
| R6: as R5 with 3:1 replay | −0.014 | −0.058 | +0.000 | −0.025 | −0.016 (p 0.03) |
| R3: deployed + 2.5k / 5k / 10k steps 1:1 | +0.008 / −0.061 / −0.026 | −0.042 / −0.074 / −0.050 | −0.000 / −0.003 / −0.003 | −0.019 / +0.004 / +0.015 | −0.050 / −0.010 / −0.031 |
| R2: 1:1 replay from base, 30k steps | −0.071 (p 0.01) | −0.081 (p 0.004) | −0.002 | +0.006 | −0.020 (p 0.06) |
| C1 control: deployed + 1750 steps, corrections only | −0.016 | −0.035 | −0.002 | +0.019 | +0.017 |

Recipes pooled over their three training runs (24 seed-runs each, per-case means): 

| recipe (3 training runs × 8 MDM seeds) | direction | arc progress | violation | acceptable | position diversity |
|---|---|---|---|---|---|
| deployed's recipe (corrections only, seeds 10 / 11 / 12) | 0.282 | 0.561 | 0.011 | 0.78 | 0.732 |
| replay recipe (seeds 10 / 11 / 12), Δ | −0.022 [−0.056, +0.014], p 0.06 | −0.038 [−0.076, −0.000], p 0.07 | −0.001 | +0.002 | +0.008 [−0.004, +0.020] |

As units, the six training runs give direction −0.022 (Welch p 0.49) and arc progress −0.038 (p 0.34).

HumanML3D prior (R@3 / FID / seated; plain captions, MDM's standard sampling; three-seed means
where given): base 0.728 / 0.38 / 0.106, deployed 0.178 / 76.4 / 1.00, V10 5000 0.713 / 0.61 /
0.090, V11 5000 0.709 / 0.72 / 0.095, V12 4500 0.710 / 0.58 / 0.091, U1z 2000 0.719 / 0.57 /
0.092, U1r 2000 0.715 / 0.77 / 0.093, U12 3000 0.712 / 0.71 / 0.073, R7 4750 0.710 / 0.51 / 0.11,
R5 1750 0.717 / 0.55 / 0.10, R3 2.5k 0.721 / 0.58 / 0.10, R2 30k 0.751 / 0.42 / 0.09; T2 21000
with its tag ("sks " + caption) 0.716 / 0.52 / 0.072.

**The replay recipe (K-ndsh): replay with distillation without dropout, lr 3e-6.** Continue the
correction-only model (deployed) on the 1:1 replay mix at lr 3e-6 with a fresh optimizer and MDM's
usual 10% caption dropout for classifier-free guidance, the same for both sources. On every
correction clip the loss also adds 10 × the masked L2 to a frozen copy
of the starting checkpoint (`--distill_weight 10`; the copy sees the same noised input and timestep,
unconditioned exactly where the clip's text was dropped), with the trained model's dropout layers
off throughout (`--distill_without_dropout`; the caption dropout stays). Which clips are
corrections comes from their ids in the mix (`C…`); the captions are the sources' own, so the model
reads every caption as written, and inference is unchanged — corrections with their utterances,
HumanML3D prompts as for base MDM. Stop at the first
checkpoint (every 500 steps) whose prior passes the screen and is confirmed on three sampling seeds
(`run_prior.py --seed 1/2/3`; 6500, 5500 and 7500 steps for the three parents; with the source-aware
dropout of rounds 18–21 — K-nd, `--tag_null` — 7000, 6500, 6500; with the student's dropout on — K —
10500, 10000, 10000; without `--distill_weight` — V — 5000, 5000, 4500):
```
uv run python src/uncertain_feedback/data_collection/dataset_replay_mix/build_dataset.py \
    --corrections src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto1100_vlm \
    --output_dir src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/correction_auto1100_vlm_hml50 \
    --repeats 9
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    correction_auto1100_vlm_hml50 correction_auto1100_vlm_hml50_lr3e6_kd10ndsh_k10 3e-6 \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --batch_size 16 --seed 10 \
    --distill_weight 10 --distill_without_dropout \
    --num_steps 10000 --save_interval 500 \
    --resume_checkpoint <DATA_DIR>/mdm_save/correction_auto1100_vlm_lr1e5_26k/model000765000.pt
uv run python evaluation/run_prior.py --out-dir <dir> --model k10ndsh_6500=<save run>/model000771500.pt  # screen
```
(`--num_steps 10000` trains whole epochs, 12077 steps.) The checkpoints below were trained before
the ids replaced the tag, on `correction_auto1100_vlm_hml50_tagged` (this mix with "sks " before every
HumanML3D caption) with `--uncond_tag "sks " --shared_dropout --strip_tag`, which strips the tag
before encoding. The two set-ups train identically: 200 steps of this recipe from deployed (seed
10, one RTX 3090) give the same loss at every step and bitwise-equal weights (`flagcheck/` beside
PROTOCOL.md). Their run names keep the search's `tagged_srcnull` prefix. Use K10-ndsh =
`DATA_DIR/mdm_save/correction_auto1100_vlm_hml50_tagged_srcnull_lr3e6_kd10ndsh_k10/model000771500.pt`
(deployed + 6500 steps); its seed-11/12 twins continue D11/D12 (`…_kd10ndsh_k11/model000770500.pt`,
`…_kd10ndsh_k12/model000772500.pt`). Round 21's K10-nd is `…_kd10nd_k10/model000772000.pt` (twins
`…_kd10nd_k11`, `…_kd10nd_k12`, `model000771500.pt`); round 20's K10 is `…_kd10_k10/model000775500.pt`
(twins `…_kd10_k11w10`, `…_kd10_k12w10`, `model000775000.pt`). A parent with its optimizer saved beside it must be resumed from a copy
without that `opt` file (`mdm_save/parent_d1{1,2}_noopt`), since deployed's continuation starts
fresh. V10 (`…_srcnull_lr3e6_v10/model000770000.pt`, the recipe without distillation)'s raw samples
are not deployed's (`diag_t2.sh`, rest pose, validation utterances): at
guidance 2.5 its arm motions are larger (wrist travel 0.410 vs 0.363 m, end spread 0.168 vs 0.138)
and 12% of them move the body more than 10 cm (deployed 0%). The grounding pipeline replays only
the arm, spine3-relative, on the person's fixed torso, so none of this reaches the menus — the
fresh-case test above measures exactly that pipeline — but a caller that executed MDM's whole body
would see it. The lr-1e-5 version (U1z = `…_srcnull_from_deployed/model000767000.pt`, 2000 steps)
moves further from its parent: wrist travel 0.444 m, 17% body movers, and its three seeds spread by
0.08 in direction.

What the search found:
- **The cost of a replay continuation is continuing at all; distillation holds the parent.** On
  round 19's cases, continuing deployed for 5000 steps at lr 3e-6 on its own corrections, with no
  replay (C2), loses exactly as much direction as V (−0.032 each) — the correction-only checkpoint
  sits at a good point and any further training drifts off it — while replay's own cost is ~0.03 arc
  progress. Pulling the continuation's outputs on the corrections toward the frozen parent
  (distillation weight 10) removes both and still lets the prior return (round 20), though under
  the VLM's instructions it narrows the menu (diversity −0.022, mostly the deployed continuation);
  weight 1 barely helps, and raising V's guidance to 3.5 trades the loss for a narrower menu
  (diversity −0.021).
- **Distil without dropout.** That narrowing came from the distillation itself (K10 against V10
  at matched steps on the VLM cases: −0.034 vs −0.008 diversity at 5000 steps), and the likely
  mechanism is a floor: the student trains with dropout, the frozen copy runs without it, so the
  term starts at 5e-4 from dropout alone, and weight 10 trains it down (4e-4 by the end) by making
  the denoiser insensitive to dropout, i.e. sharper. With the student's dropout off the term is
  3e-5–8e-5 throughout; the menus stay as wide as the parents' (round 21: +0.004), direction and
  arc progress stay equivalent, and the prior returns in 6500–7000 steps instead of 10000–10500.
- **Training seed matters as much as the recipe.** The deployed checkpoint is a favourable draw
  of its own recipe: retrained with seeds 11 and 12, the same 15k checkpoint trails it by
  0.031–0.044 in direction and 0.051–0.076 in arc progress. One lr-1e-5 replay run (U1z) equals
  the deployed checkpoint; its replications do not. Comparisons of single fine-tunes on this
  benchmark need several training seeds, and a continuation is fairly judged against the model it
  continues (round 18), not against another training run.
- **A lower learning rate makes the continuation reliable.** At lr 1e-5, 2000–3000 steps of
  continuation from deployed scatter arc progress by 0.10 between continuation seeds and lose 0.05
  in direction and 0.08 in arc progress against deployed on average (runs 80–199), and on the
  fresh cases the same three runs range from +0.045 to −0.049 in arc progress and lose 0.013–0.041
  in direction (mean −0.030 / −0.017); at lr 3e-6 the prior takes 4500–5000 steps to return, and
  each of the three continuations sits within 0.026 of its own parent on every metric on round
  18's cases (V10 vs deployed −0.023 / +0.008), but on round 19's templated instructions all
  three trail in direction (−0.017 to −0.039) and two in arc progress (−0.046, −0.061).
- **Without distillation, menu diversity is lost through the unconditional model.** With MDM's
  shared dropout the empty
  condition also learns HumanML3D's whole-body motion, and guidance 2.5 extrapolates every
  correction away from it: larger, narrower arm motions than deployed's (rest-pose wrist travel /
  end spread at guidance 2.5: 0.416 / 0.156 m for a tagged run with shared dropout vs deployed's
  0.363 / 0.138, though at guidance 1.0 its motions are as large as deployed's, 0.327 vs 0.320 m),
  which the size-normalised position diversity reads as less diverse (−0.010…−0.050 for R2–R7). A
  correction-only empty condition removes it (all three replay-recipe runs: −0.008…+0.012).
  Leak-free checkpoints without rare whole-body samples (R3 5k, 10k: −0.010, −0.031) and
  generating only the left arm (`--frozen-body`: no change for deployed, R7 still −0.032 at 4
  seeds) did not. Distillation makes that partition unnecessary: it holds the conditional
  correction outputs to the parent's, and with shared dropout the menus stay as wide as the
  parents' under both instruction styles (round 22, templated: −0.000; round 23, VLM: +0.001).
- **Direction and arc progress drift with training length** when replay captions share CLIP space
  with the utterances (their nearest HumanML3D caption sits at cosine 0.92): R5 1750 keeps them, R3
  5k and U1 6000 lose 0.06–0.08. Tagging the replay captions ("sks ", as DreamBooth marks a
  concept) protects the corrections (T2 at 12k matched on validation) but makes the captions look
  alike to CLIP (mean pairwise cosine 0.802 → 0.839, `tag_clip_check.py`), so the tagged prior
  needs 17–21k steps and sits at the threshold (its seed-11 replication never passes through 21k),
  by when the corrections have grown (wrist travel 0.494 m at 21k vs 0.376 at 12k) and fail (T2
  21000). Sampled against the replay-only "sks" null, U1's prior kept too many seated motions until
  6000 steps; MDM's standard sampling passes at 2000–3000.
- The prior's own noise matters at the threshold: R@3 spans up to 0.006 across three sampling
  seeds of one checkpoint (T2 17000 passed one seed and missed the three-seed mean by 0.00002).
- Evaluation noise is large. One 120-case held-out run of deployed scores 0.25–0.35 in direction
  and 0.51–0.66 in arc progress depending on the MDM seed, and the 80-case validation score of one
  checkpoint moves 0.17 between seeds (case-bootstrap SE 0.12), so per-run checkpoint picks are
  mostly noise. Two MDM seeds are not enough to call a match: with seeds 0+1 R2 30k "matched"; 8
  seeds show it does not. Deployed's 8-seed held-out direction is 0.31, not the audit's 2-seed 0.24.
- Runs are bit-reproducible on one GPU type; another type draws different samples for the same
  seed, with no level shift (each model's RTX 3090 and RTX PRO 6000 seeds agree within 0.02).
  Candidates' seeds 4–7 normally run on RTX 3090s; when that queue was congested they ran on the
  RTX PRO 6000 (U1z, U1r, D11), disclosed in PROTOCOL.md. A preempted seed run that resumes draws
  the cases after the resume point from a different noise stream; D12's seed 7 was re-run whole.

**Speed with the prior kept (2026-11-14/17) — the default checkpoint since 2026-11-17.**
`consts.MDM_MODEL_WEIGHTS_PATH` is `replay_kd10ndsh_hml50_on_pcspeed/model000778000.pt`: the PC's
speed recipe (2026-09-30, above) followed by 6500 steps of the replay recipe. Both stages run on
`train_leftarm.py` directly (`--humanml_root` trains on a built dataset without the
`dataset/HumanML3D` swap; `--humanml_cache` puts its loader cache on a filesystem with room).
The first stage needs the deployed weights in a directory without their CUDA-capturable `opt`
file (see above); the second keeps the clean prefix of its parent, and the parent's tuned CLIP
blocks ride along frozen:
```
MDM=src/uncertain_feedback/motion_generators/mdm
COMMON="--dataset humanml --diffusion_steps 50 --weight_decay 0.0 --mask_frames --use_ema \
    --start_pose mdm_sit_pose.pt --n_prefix 8 --seed 10 --clean_prefix 8 --prefix_noise 25"
uv run python $MDM/train_leftarm.py $COMMON --save_dir <DATA_DIR>/mdm_save/speed_rg_cp_pn25_clip2lr01_dep \
    --lr 1e-5 --batch_size 8 --num_steps 5549 --save_interval 500 \
    --unfreeze_clip_layers 2 --clip_lr_scale 0.1 \
    --humanml_root dataset/correction_auto1850_vlm_tempo_rg_tagged \
    --resume_checkpoint <DATA_DIR>/mdm_save/deployed_weights_only/model000765000.pt
uv run python $MDM/train_leftarm.py $COMMON --save_dir <DATA_DIR>/mdm_save/replay_kd10ndsh_hml50_on_pcspeed \
    --lr 3e-6 --batch_size 16 --num_steps 10000 --save_interval 500 \
    --distill_weight 10 --distill_without_dropout \
    --humanml_root dataset/correction_auto1100_vlm_hml50 \
    --resume_checkpoint <DATA_DIR>/mdm_save/pc_speed_rg_cp_pn25_clip2lr01/model000771469.pt
```
`--unfreeze_clip_layers N --clip_lr_scale S` trains CLIP's top N text blocks at S × lr and writes
them into every checkpoint (CODEBASE_MAP §14). `--clean_prefix 8 --prefix_noise 25` is the regime
the model must be sampled in; `mdm_api` reads it from the run's `args.json`, so nothing changes for
callers. `correction_auto1850_vlm_tempo_rg_tagged` is the PC's `_tempo_rg` set (path-only lines
plus tempo rewrites) with `C`-prefixed ids, which the clean-prefix patch keys on. The default
continues the PC's own stage-1 checkpoint (copied to `pc_speed_rg_cp_pn25_clip2lr01/`); the first
command replicates it (`_dep`, 2026-11-16: the same speed-test numbers). Pick 6500 is the first
checkpoint whose prior passes the screen (`run_prior.py`, seed 1: R@3 0.725 / FID 0.37 / seated
0.083, against 0.151 / 76 / 1.000 for the stage-1 model and 0.716 / 0.40 for K10-ndsh; 8000 and
10000 also pass).

What it does, measured on the cluster (`outputs/speed_replay/PROTOCOL.md` in the
`mdm-speed-replay` worktree):
- **"Slowly" gives a smaller, gentler motion, not a slower one.** `evaluation/speed_test.py`
  (the pre-registered test; `metrics/tempo.py` holds the measures and criteria S1–S4) samples 32
  seed-locked motions per prompt for 40 cases of a templated clip set, with each case's
  utterance unmarked, with four slow phrases and with four fast ones, conditioned on the
  executed history:
  ```
  uv run python evaluation/speed_test.py --model-path <checkpoint.pt> \
      --clips-dir <templated clip set> --out-dir <dir> --n-cases 40 \
      --phrases development --case-cache <dir>/cases.npz   # heldout = the confirmation phrases
  ```
  Neither the stage-1 model nor the default moves t90 (the frame by which the wrist has covered
  90% of its largest displacement) by more than a frame between slow and fast (S1 needs 8; the
  training data's own gap is 7.7). "Slowly" makes the motion smaller (travel 0.87x, peak speed
  0.84x for the default); "quickly" does nothing. The PC's peak-wrist-speed measure and its
  blind pair judgements could not tell smaller from slower. A round that retimed only paces
  clear of the usual band and added them as replay sources (`build_dataset.py --retimes_only
  --retime_clear_of 0.7 1.4`, `tempo_captions.py --keep_plain --usual_band 0.7 1.4 --budget 1.00`,
  `dataset_replay_mix/build_dataset.py --retimed <set> --retimed_repeats 6`) learned no tempo
  either, at any of 24 checkpoints.
- **Better instruction following, narrower menus.** Against K10-ndsh (8 MDM seeds, 400
  templated cases of `clips_auto400_s11`, history prefix): direction +0.128 [+0.096, +0.160]
  (0.389 vs 0.262), arc progress +0.102 [+0.061, +0.144], position diversity −0.140 [−0.157,
  −0.124] (0.601 vs 0.741), acceptable −0.144 (0.626 vs 0.770), violation +0.007. This is the
  clean prefix's trade-off, as the PC found: samples leave from rest at a realistic pace instead
  of on the 10–30 mm/frame opening rush, and part of the parent's acceptable rate was escapes on
  that rush.
- **It is what a user who finds the arm too fast can accept.** Same 400 cases, the chooser with
  the `speed-eval` worktree's speed caps added to its violation test (`outputs/speed_replay/
  speed_persona/`). With the magnitude ladder it fixes 97.8% of K10-ndsh's menus that held no
  acceptable option for plain utterances (45 of 3200 → 1) and all of them for "<utterance>,
  slowly" (28 of 1600 → 0), breaking none; K10-ndsh's failures are the opening rush, over the cap
  within 10 frames even at half size. At full size only, plain utterances fail more often (17.7%
  vs 10.4%) and "slowly" ones less (7.8% vs 9.8%). For the spastic-elbow persona K10-ndsh never
  fails and the default fails 3% of menus at full size, none with the ladder.

So the default trades menu coverage for direction, gentler starts and a working "slowly";
`correction_auto1100_vlm_lr1e5_26k/model000765000.pt` (deployed until 2026-11-17) and K10-ndsh
are commented in `consts.py` for comparisons.


**What the three caption sources are worth** (8 poses x 100 samples, pronoun twins,
seed 0, 704 (pose, instruction) cells; the `g` rows are guidance at 4 poses, 352 cells).
Measured with the since-removed checkpoint-adherence benchmark; the numbers are kept as a
record and are not reproducible from the current tree. All three 600-clip runs train the *same 1800
motions*, so the differences are text alone:

| checkpoint | check_rate ± SE (g 2.5) | adh "Lift my hand up." | adh "Lower my hand." | spread | g 7.5 | g 10 |
|---|---|---|---|---|---|---|
| `correction_auto100_lr1e5_5k` (deployed) | 0.541 ± 0.010 | 0.955 | 0.318 | 0.084 | 0.560 | 0.551 |
| `correction_auto600_grounded_lr1e5_15k` | 0.510 ± 0.011 | 0.990 | **0.144** | 0.081 | 0.582 | 0.595 |
| `correction_auto600_templated_lr1e5_15k` | 0.516 ± 0.010 | 0.824 | **0.460** | **0.100** | **0.589** | **0.601** |
| `…templated_then_grounded_5k/model000767500.pt` (+2419) | **0.529 ± 0.012** | 0.954 | 0.273 | 0.082 | — | **0.602** |
| `…templated_then_grounded_5k/model000770122.pt` (+5041) | 0.494 ± 0.010 | 0.853 | 0.334 | 0.088 | — | 0.570 |
| `correction_auto1100_templated_lr1e5_26k` (E1100) | 0.545 ± 0.012 | 0.986 | 0.310 | 0.090 | 0.588 | 0.597 |
| `correction_elbow500_templated_lr1e5_12k` (E500) | **0.550 ± 0.010** | 0.918 | **0.540** | **0.116** | **0.612** | **0.605** |

**Short templated captions fix the up-bias.**
The grounded run raises the arm for almost anything ("Lower my hand." adherence 0.144 against
"Lift my hand up." 0.990); templating the text alone takes "Lower my hand." to 0.460 (and its
per-check rate from 0.25 to 0.78 at guidance 7.5-10) at the cost of 0.17 on "Lift my hand
up.", and it is the only checkpoint whose sample spread *survives* strong guidance (0.070 at
g 10 against 0.048 for the grounded run), so the direction gain is not bought by mode
collapse. It is also the best of all three at the guidance these models actually work best at.
A **curriculum** — templated first, then a *short* grounded phase — is the only thing that
has beaten both: 2419 more steps on the grounded text lifts check_rate to 0.529 ± 0.012 (paired
vs templated +0.013 ± 0.006, p = 0.02) and is statistically indistinguishable from the deployed
checkpoint (−0.011 ± 0.008, p = 0.18, sign test 339/682), while topping every checkpoint on the
16 real verbalizer utterances (`evaluation` style 0.600 at g 2.5 and 0.695 at g 10). The gain is
confined to those real utterances — the synthetic `vlm`/`compositional` styles do not move
(0.484/0.489 against templated's 0.481/0.494) — and it costs most of the down-fix (0.273 against
0.460) and all of the extra diversity (spread 0.082 against 0.100), so the grounded phase is
buying phrasing at the price of the direction prior. **Stop it early:** running the full 5000
steps hands the up-bias straight back (check_rate 0.494, up−down d 0.61 from 1.46 at 2419 steps).
Prefer one caption style per dataset, and pick it by which failure you care
about (direction fidelity → templated, phrasing coverage → grounded). The deployed 100-clip
checkpoint still wins at the default guidance 2.5; nothing at 600 clips has beaten it there.

**Elbow-rich clips are what finally gave the model text control of the elbow, and they beat
every 600-clip recipe.** Both runs are the same fine-tune shape (stock base, lr 1e-5,
`--start_pose mdm_sit_pose.pt --n_prefix 8`, ~80 epochs: 26500 steps on 2639 train ids /
12000 on 1199), scored the same way. The direction-flip Cohen's d on the shared quantity —
how far apart a checkpoint puts two *opposite* instructions — is where the new data shows up:

| flip (d, guidance 2.5 / 7.5 / 10) | deployed | grounded600 | templated600 | curriculum | E1100 | E500 |
|---|---|---|---|---|---|---|
| hand up − down (`wrist_dy`) | 1.27 / 0.74 / 0.60 | 1.35 / 2.05 / 2.21 | 0.87 / 1.74 / 1.90 | 1.25 / — / 2.18 | **1.68 / 2.82 / 3.07** | 1.21 / 2.02 / 2.04 |
| hand left − right (`wrist_dx`) | 0.27 / 0.18 / 0.13 | 0.22 / 0.17 / 0.12 | 0.39 / 0.86 / 0.94 | 0.47 / — / 1.16 | 0.43 / **1.03 / 1.16** | 0.36 / 0.74 / 0.74 |
| **elbow up − down** (`elbow_dy`) | 0.16 / 0.32 / 0.33 | 0.13 / 0.56 / 0.65 | 0.14 / 0.39 / 0.49 | 0.19 / — / 0.65 | **0.86 / 1.30 / 1.42** | 0.28 / 0.49 / 0.58 |
| **elbow out − in** (`elbow_dx`) | 0.58 / 0.80 / 0.67 | 0.07 / 0.22 / 0.26 | 0.17 / 0.48 / 0.55 | 0.20 / — / 0.59 | 0.41 / **0.84 / 0.89** | 0.15 / 0.43 / 0.50 |
| bend − straighten (`elbow_flexion_delta`) | 0.61 / 0.72 / 0.68 | 0.29 / 0.53 / 0.51 | 0.25 / 0.59 / 0.64 | −0.01 / — / −0.90 | −0.11 / −0.46 / −0.57 | 0.34 / **0.83 / 0.83** |

Elbow *position* was previously unlearnable from this data — every 600-clip checkpoint
separates "Lift my elbow up." from "Lower my elbow." at d ≈ 0.13–0.19 at guidance 2.5, which
is the pose prior and not the sentence, because half those clips move the elbow less than the
dead band. `correction_auto1100_templated` takes that to **0.86 (5×)** and to 1.42 at
guidance 10, and it is the best hand-axis separator too (up−down 3.07, left−right 1.16 at
g 10). Per-category at g 2.5, "Lift my elbow up." goes 0.38 → 0.83 (deployed → E1100); at
g 10 "Move my elbow out." goes 0.30 → 0.71 while every 600-clip run sits at 0.10–0.21. The
cost is flexion: E1100's bend−straighten d is *negative* (−0.11 to −0.57), i.e. it now moves
the forearm the wrong way for "Bend my elbow." (per-check 0.34 at g 2.5 against the deployed 0.61) — the elbow-rich clips are
dominated by bounds that swing the upper arm (64% rotation + flexion/extension), so
"bend"/"straighten" got *less* signal than before while the position axes got more.

**The old 600 clips no longer help.** `correction_elbow500_templated` — the 500 new clips
alone, less than half the data and half the steps — matches or beats E1100 at every guidance
and is never significantly worse: paired over the cells, E1100 − E500 = −0.005 ± 0.006
(p = 0.46) at g 2.5, −0.025 ± 0.015 (p = 0.10) at g 7.5, −0.009 ± 0.017 (p = 0.61) at g 10.
E500 holds the **best overall adherence rate at all three guidances**: 0.550 ± 0.010 at 2.5
(paired vs templated600 +0.034 ± 0.005, p < 1e-4; vs the deployed checkpoint +0.009 ± 0.006,
p = 0.15), 0.612 ± 0.018 at 7.5 and 0.605 ± 0.019 at 10 (vs deployed +0.052, p = 0.002 and
+0.054, p = 0.002) — the **first checkpoint to beat the deployed one at the default guidance
as well as at 7.5–10**. It also keeps the down-fix ("Lower my hand." 0.540, against
templated600's 0.460 and the deployed 0.318) *and* the most diverse clouds of any run
(spread 0.116 at g 2.5, 0.075 at g 10 against the deployed 0.084 / 0.052), so none of it is
mode collapse, and unlike E1100 it keeps flexion pointing the right way (bend−straighten
0.83 at g 7.5–10, the best of any checkpoint). What it gives up is the 16 real verbalizer
utterances, where the curriculum still leads (0.600 at g 2.5 / 0.695 at g 10 against E500's
0.584 / 0.629 and E1100's 0.594 / 0.655) — long landmark-bearing phrasings still want the
grounded text.

**Use `correction_elbow500_templated_lr1e5_12k/model000762070.pt`, at guidance 7.5–10 where
the instruction set is varied.** Both elbow runs share the templated captions' one
pathology: "Move my hand forward." collapses under strong guidance (per-check 0.11 at g 7.5
and 0.06 at g 10, against the deployed checkpoint's 0.72 / 0.70), the same hole `correction_auto600_templated`
already had, because the depth axis has the fewest template lines.

**Resuming from something other than the stock base needs no change to the runner.** It
passes `--resume_checkpoint ./save/humanml_enc_512_50steps/model000750000.pt` *before* the
trailing args, and MDM's argparse is last-flag-wins, so appending your own
`--resume_checkpoint` wins. Two places record which one was actually used: the log line
`loading model from checkpoint: <path>` and the run's `args.json`. Step numbering continues
from the checkpoint's own step (`parse_resume_step_from_filename`), so a 10000-step run off
`model000755051.pt` writes `model000760051.pt`, `model000765051.pt` and a final checkpoint at
the end of the epoch that crosses the budget — not `model000760000.pt`. The `opt<step>.pt`
next to a fine-tuned checkpoint exists, so its Adam state *is* restored and would carry that
run's lr; `train_leftarm.py` resets the param groups afterwards and prints
`[train_leftarm] optimizer state loaded; lr reset to 1e-05`, which is the line to check.

**Pick the recipe by diversity, not by loss** (val splits contain transplants of training
clips, so val loss is meaningless here). Measured on left-wrist trajectories across the 6
`--gen_during_training` samples at every saved checkpoint:

| recipe | dataset | wrist path / frame | cross-sample spread | verdict |
|---|---|---|---|---|
| training clips (target) | `correction_demo1` | 0.0039 m | — | — |
| `lr 1e-5 / 5k` | `correction_demo1` | 0.0045 m | 0.205 m, no trend over the run | usable |
| `lr 1e-7 / 10k` | `correction_demo1` | 0.0021 m | 0.316 → 0.023 m, monotone | collapsed — all samples identical |
| training clips (target) | `correction_auto100` | 0.0036 m | 0.287 m cross-clip | — |
| **`lr 1e-5 / 5k`** | **`correction_auto100`** | **0.0045 m** | **0.318 m, no trend over the run** | **best — diverse *and* steered** |

10k steps x batch 8 over 123 examples is ~650 epochs on a set where every clip carries the
same caption, so even lr 1e-7 accumulates into drift toward the dataset mean. The
deployed-checkpoint recipe does **not** transfer to this dataset. The same lr 1e-5 / 5k
recipe on `correction_auto100` is only ~80 epochs (500 motions), and it neither collapses
nor drifts: spread rises from 0.22 to a 0.28–0.37 band by step 1000 and stays there.

**Diversity is necessary but not sufficient — also check text steering.** `correction_demo1`
carries one caption, so its checkpoints raise the arm for *every* prompt. Probe it through
the production path (`MdmMotionGenerator.generate_left_arm_position_samples`, 8 samples per
prompt, 48 frames) with four up/down prompt pairs, from two start poses: `mdm_sit_pose.pt`
(left wrist 0.523 m, resting *below* the pelvis, so "down" has nowhere to go) and a
mid-reach training frame with the wrist at 1.000 m. Mean left-wrist `dy` gap
(up-prompt minus down-prompt; positive = correctly steered):

| checkpoint | gap from sit pose | gap from mid pose | "down" prompts that actually descend (mid) |
|---|---|---|---|
| `correction_demo1_lr1e5_5k/model000755000.pt` | +0.061 m | +0.038 m | **0 / 4** — every prompt raises the arm |
| `correction_auto100_lr1e5_5k/model000751500.pt` | +0.070 m | +0.090 m | — |
| `correction_auto100_lr1e5_5k/model000753250.pt` | +0.175 m | +0.193 m | — |
| `correction_auto100_lr1e5_5k/model000754250.pt` | +0.173 m | +0.175 m | — |
| **`correction_auto100_lr1e5_5k/model000755051.pt`** | **+0.207 m** | **+0.218 m** | **4 / 4** |

Every checkpoint from step ~3250 on sits in the same +0.12–0.22 band (8 samples per prompt is
noisy between adjacent checkpoints — `model000755000.pt` scores +0.123/+0.178, 51 steps from
the final one's +0.207/+0.218), and all of them beat `correction_demo1` by 3–5x. **Sign, not
just magnitude, is what changed**: from the mid pose the final checkpoint gives "Lower my
arm" −0.049 m, "Move my hand down" −0.094 m, "Bring my elbow down and in" −0.293 m and
"Move my arm down and closer to my body" −0.156 m, where `correction_demo1` gives +0.112,
+0.144, +0.042 and +0.102. Within-prompt sample spread is unchanged (0.149 m vs 0.156 m), so
the steering is not bought with diversity. From the *sit* pose the absolute `dy` stays
positive even for "down" prompts — that is the start pose bottoming out, not the checkpoint.

After training, pass `--raw_weights` to `sample_leftarm.py`, or flip `use_ema` to false in
`save/<run>/args.json` (`mdm_api` is safe either way — `mdm_configs/mdm_config.yaml` overlays
it). Then point `consts.MDM_MODEL_WEIGHTS_PATH` at the checkpoint.

**Try it in the demo runner, on the scenario the clips were trained on.** Launch the demo
runner (see *Demo runner web tool*) and in the Scenario panel pick start pose
**`low1 (clip training start)`** and goal **`hits limit 1`** — that pair is exactly
`evaluation/conf/mpc_demo_low1.yaml`'s `arm:` and `cartesian.goals[0]` `[0.25, 0.3, 0.18]`,
verified against `data/dataset_auto_correction/low1_20260817/naive.npy` frame 0. Type the correction
**`raise my arm a bit`** verbatim: every clip in the set carries that one caption, so it is
the only prompt the checkpoint knows. Two expected mismatches: the demo runs at
`max_angle_delta 0.01` while the clips were generated at `0.00125`, so the pinned prefix is
paced ~8x faster than any the model trained on; and the checkpoint's training body sits
0.060 m from `mdm_sit_pose.pt` (vs 0.190 m for `custom1_seatedcanon`, so this part is
*better* matched than the deployed checkpoint).

That one-prompt restriction is specific to `correction_demo1`. `correction_auto100_lr1e5_5k`
saw 464 distinct captions over 100 scenarios, so it takes arbitrary correction phrasings —
including ones asking the arm *down*, which no `correction_demo1` checkpoint can honour. It
shares the identical training body, so the body-match note above carries over unchanged.

4. Fine-tune motion-diffusion-model
First rename the original `src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/HumanML3D` to something else, and rename your new generated `.../HumanML3Dnew` (or whatever was created with the trajectory editor web ui) to `.../HumanML3D`

**Always clear the dataset cache before retraining** (stale cache silently uses the old dataset):
```
rm -f src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/t2m_train.npy \
src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/t2m_val.npy \
src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/dataset/t2m_test.npy
```

Then run from the MDM submodule directory:
```
cd src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/

uv run python -m train.train_mdm \
    --save_dir ./save/my_finetuned_v1 \       # output dir; must not already exist (add --overwrite to reuse)
    --dataset humanml \
    --resume_checkpoint ./save/humanml_enc_512_50steps/model000750000.pt \
    --diffusion_steps 50 \                    # must match the checkpoint (50 for humanml_enc_512_50steps)
    --mask_frames \                           # mask non-target frames during training
    --use_ema \                               # EMA model averaging (see note below — inference loads the raw weights)
    --batch_size 1 \                          # use 1 for small datasets; increase if GPU memory allows
    --num_steps 1000 \                        # total gradient steps; 500–2000 is typical for fine-tuning
    --save_interval 100 \                     # checkpoint every N steps; ~10% of num_steps gives ~10 checkpoints
    --lr 1e-4 \                               # learning rate; try 5e-5 for more conservative fine-tuning
    --gen_during_training                     # generate sample motions at each save_interval for sanity checks
```

To generate sanity-check samples from a fixed starting pose, use `train_leftarm.py` instead. It accepts the same flags plus three extras:
(run from repo root. argument paths should be relative to `MDM_ROOT`)
```
uv run python src/uncertain_feedback/motion_generators/mdm/train_leftarm.py \
    --save_dir ./save/customv3 \
    --start_pose demo_pose.pt \
    --n_prefix 8 \
    --body_mode both \
    --dataset humanml \
    --resume_checkpoint ./save/humanml_enc_512_50steps/model000750000.pt \
    --diffusion_steps 50 \
    --mask_frames \
    --use_ema \
    --batch_size 8 \
    --num_steps 5000 \
    --save_interval 250 \
    --lr 3e-5 \
    --gen_during_training \
    --gen_num_samples 3 \
    --gen_num_repetitions 3
```
`--body_mode` controls body freezing in the generated samples:
- `freeze` (default): non-left-arm body features fixed every frame; produces `num_samples × num_reps` trajectorie0s
- `free`: only prefix frames constrained, body moves freely; produces `num_samples × num_reps` trajectories
- `both`: runs both modes, saves to `frozen/` and `free/` subdirs; produces `num_samples × 2×num_reps` trajectories total

Key hyperparameter guidance:
- `--num_steps`: 500–2000 for small datasets; watch the loss curve for overfitting
- `--lr`: default 1e-4; lower to 5e-5 for more stable fine-tuning on small datasets
- `--save_interval`: set to ~10% of `--num_steps` to get ~10 checkpoints to pick from
- `--diffusion_steps`: must match the pre-trained checkpoint (50 for `humanml_enc_512_50steps`)
- `--overwrite`: add this flag to continue training into an already-existing `--save_dir`
- `--use_ema`: keeps an extra `model_avg` (EMA, beta 0.9999) copy in each checkpoint. **The EMA
  weights are ~95% the base model after 500 fine-tune steps** (still ~60% after 5000), so they must
  never be used for inference on short fine-tunes — the fine-tuned behavior is drowned out and
  generations revert to base-MDM whole-body motions. Inference always loads the raw `model` weights:
  `mdm_configs/mdm_config.yaml` sets `use_ema: false`, overriding the training flag saved in the
  checkpoint's `args.json`. Do not remove that override.

**Building the standing dataset.** Every clip in `dataset/custom1` has a seated body, so
fine-tuning on it teaches the checkpoint to snap standing bodies into sitting.
`graft_standing_dataset.py` rebuilds the same 44 clips on one static standing body sampled
from the base checkpoint, writing `dataset/custom1_standing` (49 frames per clip; `texts/`,
the splits and the stock `Mean.npy`/`Std.npy` are copied from `custom1` unchanged):
```
uv run python src/uncertain_feedback/motion_generators/mdm/graft_standing_dataset.py \
    --verify-dir /tmp/graft_verify
```
`--verify-dir` is optional; when given it writes a skeleton contact sheet plus
seated-vs-grafted comparison strips there. The script always prints the round-trip
deviations (left-arm joint positions, root height, foot contacts).

**Official-encoding dataset (use this one).** `custom1` was built 2026-06-29 with the old
homegrown HML263 encoding, so `custom1_standing` changes both the posture *and* the skeleton
(`uniform_skeleton` retargets onto the canonical t2m bone lengths).
`canonicalize_seated_dataset.py` writes `dataset/custom1_seatedcanon`: the same seated
motions, unchanged, pushed through the current `process_file` encoding so only the skeleton
differs. It doubles as the drop-in **official-encoding** training set — query-time pinned
frames are always official-encoding, so a checkpoint fine-tuned on `custom1_seatedcanon`
reads the arm rotations it is conditioned on (rot6d round-trip 0.018 normalized RMS) while
one fine-tuned on `custom1` does not (1.45 RMS). See `CODEBASE_MAP.md` §9 "Dataset encoding
provenance".
```
uv run python src/uncertain_feedback/motion_generators/mdm/canonicalize_seated_dataset.py \
    --verify-dir /tmp/graft_verify
```
It prints the spine3-relative left-wrist deviation and the pelvis heights before/after, and
with `--verify-dir` writes `04_seatedcanon_*.png` original-vs-re-encoded skeleton strips.

**Automated swap-and-train runner.** `finetune_standing.sh` does the whole dance above
(dataset swap, cache handling, training, restore) for one dataset with the `customv3_fixed`
recipe — batch 8, lr 3e-5, 5000 steps, save_interval 250, `--mask_frames --use_ema`, seed 10,
resumed from `humanml_enc_512_50steps/model000750000.pt`:
```
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    [dataset_name] [save_name] [lr] [extra train_leftarm.py args...]
```
Defaults are `custom1_standing`, `custom_standing_v1` and lr `3e-5`; anything after the 3rd
argument is forwarded verbatim to `train_leftarm.py`. To save a sample video at every
checkpoint (one `model*.pt.samples/samples_00_to_02.mp4` per save interval, generated from the
deployed query pose so the samples reflect inference conditions):
```
bash src/uncertain_feedback/motion_generators/mdm/finetune_standing.sh \
    custom1_seatedcanon custom_seatedcanon_lowlr_v1 1e-5 \
    --gen_during_training --gen_num_samples 3 --gen_num_repetitions 2 \
    --start_pose demo_pose.pt --body_mode freeze
```
Generation adds ~15 s per checkpoint (50 diffusion steps) and reads the *test* split of the
swapped dataset for its prompts; it loads the raw (non-EMA) weights, matching inference. It
symlinks
`dataset/HumanML3D -> dataset/<dataset_name>`, sets the `t2m_{train,val,test}.npy` caches aside,
and restores everything via an `EXIT` trap (discarding any cache written during the swap so the
next run cannot inherit it). Preflight refuses to run if the dataset is missing, if its
`Mean.npy`/`Std.npy` differ from the live `HumanML3D` stats, if the backup name is taken, or if
`--save_dir` already exists (`train_leftarm.py` would otherwise silently train into `<name>_2`).
Expect ~10–15 min: ~7 min compute plus ~6 GB of checkpoint I/O.

5. Run motion generation with the new model

From the repo root:
```
uv run python src/uncertain_feedback/motion_generators/mdm/sample_leftarm.py \
    --model_path src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/save/my_finetuned_v1/model000001000.pt \
    --text_condition "raise my left arm" \
    --num_samples 3 \
    --num_repetitions 5 \
    --motion_length 5.0
```
All paths are relative to wherever you invoke the script. Output videos are saved under `save/my_finetuned_v1/edit_*/` inside `motion-diffusion-model/`. (1s = 20 frames)


## Running a Single MPC Run

`run.py` performs one end-to-end run: plan with sampling MPC, inject the first
language/LLM-generated correction at `text_time` (or earlier when a configured
simulated user becomes uncomfortable), and finish the trajectory with MPC. A
restricted simulated user can interrupt again whenever the executed motion
crosses its discomfort threshold after first returning to the comfortable side.
Each interruption replaces the unfinished MDM playback suffix and starts a new
correction from the arm's actual current pose.

Add the repeated-feedback threshold to an MDM config with:

```yaml
corrections:
  trigger_threshold: 0.02
```

`transfer.trigger_threshold` is still accepted as a legacy fallback. The global
`steps` value bounds the run; there is no separate correction-count limit. When
LLM costs are enabled, one cost is generated and stacked per correction. At the
end of the trajectory, the saved feedback rounds are passed through the same
multi-round combinator used across goals, and a successful unified cost replaces
the stacked generated terms. Configured hand-authored costs are always preserved.
Artifacts are grouped under
`<llm_cost.artifact_dir>/<timestamp>/trajectory_00/`, with `round_<N>/`,
`history.json`, `executed_trajectory.npy`, and the optional
`combine_after_trajectory_00/` directory.
Planner-state artifacts use the explicit 7-DOF layout
`[clavicle_rotvec(3), shoulder_rotvec(3), elbow_flexion(1)]`:
`executed_trajectory.npy`, `correction.npy`, and `interrupted_reference.npy`
therefore have shape `(T, 7)`.

The MPC executes the lowest-cost sample by default, which makes the arm jitter
from step to step. For smoother motion, execute the MPPI cost-weighted mean of the
samples instead; averaging also slows the arm, so raise the sampling spread with it:

```yaml
mppi_temperature: 0.3   # fraction of the best-to-median sample-cost gap; null = argmin
max_angle_delta: 0.005  # 0.3 with 0.005 keeps the care tasks' pace
```

All anatomical arm features use this same representation through
`planners/mpc/arm_features.py`. This is the single implementation used by MPC
feature costs, generated-cost helpers and summaries, simulated-user bounds,
trajectory-corpus CSVs, and the demo runner graphs/penalty field. In particular,
`shoulder_internal_external_rotation` is the signed twist of the anatomical
shoulder block `q[3:6]`; clavicle rotation `q[0:3]` does not contribute.
`shoulder_elevation` remains one of the five shared features.

Use the runner from the repo root:
```
uv run python src/uncertain_feedback/planners/run.py --mpc-config path/to/mpc.yaml
```

Controller settings live in the required YAML file passed with `--mpc-config`.
The initial whole-body HML pose defaults to `consts.MDM_START_POSE_PATH`
(`mdm_sit_pose.pt`) for every config; override it per-config with `pose:` in
the YAML only to deviate from that shared default, and the
initial left arm can be overridden with an inline 3×3 `arm:` list of
`[shoulder, elbow, wrist]` axis-angles. Runtime inputs still stay on the
command line: `--model-path`, `--arm`, `--text`, `--save`, `--live`,
`--frozen-body`, and `--interactive` (take each correction from the operator
mid-run instead of `--text` at `text_time` — see
[Interactive corrections with a live person](#interactive-corrections-with-a-live-person---interactive)).
`--pose` and `--arm` are still accepted as overrides for the YAML values.

A config may start with `base:`, a path or list of paths (relative to the repo
root) whose sections are merged underneath its own: later bases replace earlier
ones section by section, and the file's own sections replace every base's.
`evaluation/conf/care_tasks/*.yaml` use it to add the evaluation's learning stack to
a care-task preset.

There is one planner class (`ArmMPC`); its capabilities are selected by the
presence of top-level YAML sections, one per module slot:

| Section | Module | Absent means |
|---|---|---|
| `cartesian:` | goal space: a queue of goal regions (`goals`, `threshold`, optional `stall`; see *Goal stalls* below). Each entry is a spine3-relative wrist point `[x, y, z]` or a region mapping — `{box: {low, high}}`, `{forearm_box: {low, high, elbow: {low, high}, wrist: {low, high}}}` (both endpoints in the outer box; endpoint boxes optional), `{sphere: {center, radius}}`, `{features: {<feature>: [low, high]}}` over the five anatomical features (radians, `null` for one-sided), or `{displacement: {joint: elbow|wrist, min_distance}}` — move that joint at least `min_distance` metres from where the goal started (anchored once per goal: by `run.py` at the run's start, by `run_episode` at each goal's start pose). The goal cost is the squared distance to the region, zero inside, so inside a region only the comfort costs decide where the arm settles. `threshold` pads the region boundary in its own units (metres, or radians for `features`; default 0.01 — the region itself carries the tolerance, so the pad is only numerical slack) | no goal phase (hold after feedback) |
| `feedback:` | MDM correction playback (`max_playback_delta`, `trajectory_fraction`, `frames`, `text_time`, `anchor_correction`), with an optional nested `uq:` layer (`diffusion_samples`, `n_clusters`, `clusterer`, `auto_cluster`, `scale`, `user_cluster`, `steering`). `clusterer` defaults to `agglo_end_pose` and is resolved by `run.py`, the demo runner, and the evaluation approaches alike — runs from before that wiring used `XyzPositionClusterer` (KMeans) regardless of the key | no correction phase |
| `constraints:` | named feasibility constraints; `robot_ik:` (`max_residual`, `grasp_residual_frames`, `playback_stall_steps`) discards rollouts and playback frames the robot cannot track by continuation IK | unconstrained |
| `robot_actions:` | sample robot joint deltas instead of human-arm deltas (`max_joint_delta`, `joint_delta_std`, `infeasibility_weight`, `max_grasp_residual`, `grasp_residual_frames`) | human-arm sampling |

So the full method is `cartesian:` + `feedback:` (with `uq:`); the plain
goal-seeking baseline is `cartesian:` alone. `constraints:` and
`robot_actions:` are mutually exclusive (robot rollouts are feasible by
construction). The old `planner:` names are retired and rejected by the
loader.

Set the optional top-level `seed` key to control MPC action sampling. It defaults
to `0`; use another nonnegative integer to reproduce a different sampling
sequence.

### Goal stalls (`cartesian.stall`)

An LLM-generated cost can outweigh the goal term and park the arm short of the
goal. Every scenario is assumed reachable within the person's limits, so a cost
that does this is miscalibrated, but the person, not the planner, decides what to
do about it. Add `stall:` under `cartesian:` to detect it (`stall: {}` takes the
defaults):

```yaml
cartesian:
  goals: [[0.25, 0.3, 0.18]]
  threshold: 0.05
  stall:
    window: 40       # goal steps compared
    min_gain: 0.01   # minimum drop in best goal distance over the window (goal units)
    max_travel: 0.15 # net joint change (rad) below which the arm counts as still
```

The goal phase is stalled when the arm is still outside the goal, the best
distance to the front goal improved by less than `min_gain` over the last
`window` steps, and the arm's net joint change over those steps is under
`max_travel` (a detour away from the goal still moves, so it does not count).
The window restarts on a new goal region, a cost change, and a pushed correction.

On a stall the planner proposes a way on (`propose_unblocked_path`): it leaves
out the smallest set of LLM-generated costs whose removal lets the arm reach the
goal, trying each cost alone first, then pairs, then all of them, so every
preference that does not block the goal is kept (comfort costs always apply;
each attempt stops at its own stall). The search tries first the costs that
charge the arm's next 5 steps without them (the cost at its edge, pushing back),
newer first on ties: in the replayed stalls that found the blocker on the first
rollout in 24 of 27 cases. With n learned costs it is at most n + n(n−1)/2 + 1
rollouts; sets of three or more blocking costs are rare and get the all-out
attempt. The person approves the
proposal, and the arm follows it once while every learned cost stays installed,
or rejects it and gives a correction:

- **`planners/run.py`** prints which learned costs the proposal leaves out, draws
  its end pose as the correction goal in the live window and asks
  `follow the proposed path? [y/N]` on the operator's stdin (`--interactive`).
  A no, or any line typed as a pause request, pauses with trigger reason
  `stalled` and asks for feedback as usual. Scripted runs let the simulated
  persona decide: it approves a proposal that stays under
  `corrections.trigger_threshold`.
- **The demo runner** pauses with reason `stalled`, draws the proposal as the
  *proposed path* layer, names the costs it leaves out in the status line, and
  enables **Accept proposed path** next to **Enter a correction**. A stalled
  pause cannot be resumed with Ignore + continue.
- **The `evaluation/` episode loop** stops a stalled rollout
  (`rollout_to_goal(..., stop_on_stall=True)`) and lets the persona judge the
  proposal the same way. It offers one only if leaving the costs out brings
  the arm closer to the goal (by `cartesian.stall.min_gain`); otherwise no
  learned cost is what holds it back and the goal ends `goal_not_reached`.
  Approved, the arm follows it and then replans to the goal under every
  learned cost, so the goal goes on: it can reach the goal, trigger the next
  round, or stall again (at most `max_rounds` approvals per goal). Rejected,
  the next round starts from the stall pose with the proposal as its nominal
  plan, so the correction is attributed against it. The round records
  `proposal_rejected` (and so is not `resolved`) and its `approvals`; its
  `continuation` runs through any approved proposals and the replans after
  them. The goal records `approvals` and `approved_spans`, the `executed`
  frames spent following them. Without `cartesian.stall` the loop behaves as
  before. `evaluation/run_experiment.py` (and, since 2026-11-20,
  `run_bound_transfer.py` for its learning goals) adds `cartesian.stall`
  (defaults) to every `mpc_config` unless it sets its own; pass
  `goal_stall=false` to reproduce runs from before 2026-10-06.

**A rejected proposal retires the costs it left out.** Once the correction that
follows has been turned into a cost, the costs the proposal left out stop being
planned with for the rest of the run: as written they kept a reachable goal out
of reach. Their rounds are not discarded. Each keeps a `retired` note on its
`CostRound` (`stall_retired_note`: why it was deleted and the correction that
followed), and the consolidation step, `CombineCostGenerator`, still receives
every round and shows the note as "Deleted during the run" in the combine
prompt. The unified cost is therefore re-derived from the original correction
behind each deleted cost, now known to be too strict. Where this happens:

- `planners/run.py` drops them from the live planner and passes the notes to
  the end-of-trajectory combine (`history.json` records them too);
- the demo runner marks the rounds retired when a correction is applied at a
  stalled pause (persisted in `session.json`, shown as *deleted during the run*
  in the round list); **Combine rounds** still folds them in;
- the `evaluation/` episode loop hands them to the next round's learning step
  (`RoundContext.retire`); once that round's cost is accepted, `CostGen.retire`
  marks their rounds before the new round is added. `ImmediateCostGen` stops
  stacking those costs; `ConsolidateCostGen` does the same for the round costs it
  stacks and, when the consolidated cost is among them, drops it; the
  consolidation at the end of the episode re-derives it from every round, the
  retired notes and the new correction included.

If the correction produces no cost, nothing is retired and the arm may stall
and propose again.

### Motion-generation backend (`motion_generator`)

The text-to-motion backend is selected by the optional YAML key `motion_generator`:
- `mdm` (default, currently the only backend): the in-process Motion Diffusion
  Model (see Getting Started).

Backends expose the shared `MotionGenerator` interface, so any config with a
`feedback:` section works with any backend registered in
`MOTION_GENERATOR_BUILDERS`.

### Execution environment (`env`)

The execution environment realizing each commanded MPC step is selected by the
optional YAML key `env`:
- `kinematic` (default): the commanded arm configuration is achieved exactly
  (open-loop kinematic rollout, the original behavior).
- `sim_robot_visual`: same kinematic pass-through for the human arm, plus a
  visualization-only PyBullet scene (no physics) in which a Franka Panda is
  posed via IK each step so its end-effector holds a grasp point on the human
  forearm just distal of the elbow. The human renders as a posed SMPL body
  mesh fitted to the run's decoded initial body pose (the same fit the demo
  runner displays — sitting for the demo poses), with the left arm re-posed
  per step. The robot model is vendored from
  [limb-manipulation](https://github.com/empriselab/limb-manipulation) under
  `src/uncertain_feedback/envs/assets/panda/`.
- `sim_mannequin`: physics-based real-world proxy. The robot (a Franka Panda
  by default, or a Kinova Gen3 7-DOF with a Robotiq 2F-85 gripper via
  `env_params: {robot: kinova_gen3}`, loaded from
  `~/kortex_description`) starts grasping
  the forearm of the passive 4-DOF articulated mannequin left arm from
  [limb-manipulation](https://github.com/empriselab/limb-manipulation)
  (vendored under `src/uncertain_feedback/envs/assets/human/`, along with the
  torso/head and remaining limbs rendered as static visual context) via a
  fixed PyBullet constraint, and tracks the same forearm grasp-pose trajectory as
  `sim_robot_visual` under rate-limited position control with
  `stepSimulation` and gravity. The achieved arm configuration is measured
  back from the mannequin's link positions (direction-based retargeting onto
  the SMPL skeleton), so commanded and achieved configs diverge; the rendered
  frames overlay the commanded arm pose as a green ghost skeleton
  (capsules along shoulder→elbow→wrist plus elbow/wrist markers) so the
  tracking error is visible. The
  mannequin keeps the real hardware's link lengths, and its shoulder is
  fixed, so clavicle commands are not realized — runs converge slower than
  the kinematic envs (use more `steps`, see
  `plain_mannequin.yaml`). Tunable via the YAML
  `env_params:` mapping (forwarded to the env constructor):
  `robot` (`panda` or `kinova_gen3`),
  `robot_max_joint_delta` (per-step cap on each robot joint's travel, rad),
  `robot_base_offset` (robot base position relative to spine3, pybullet
  frame), `robot_joint_limit_padding` (rad, default 0; shrinks the robot's
  joint limits so commanded targets stay clear of them — set it slightly
  above the real controller's `joint_limit_padding_deg` when mirroring),
  and — with `robot: kinova_gen3` only — `real_mirror_host` /
  `real_mirror_confirm_start` (see below).

  **Real-arm mirroring** (`real_mirror_host`): when set, the sim robot's
  achieved joint configuration is forwarded each MPC step to a real Kinova
  Gen3 through an [emprise-gen3-controller](https://github.com/empriselab)
  ZMQ server, which shadows the sim in 1 kHz joint position mode (the
  server-side OTG interpolates between the sparse targets). The sim remains
  the source of truth — physics, mannequin read-back, and planning all stay
  simulated. With mirroring on, the sim robot plans against the controller's
  enforced joint-limit table (narrower than the kortex URDF's) so every
  mirrored command passes the controller's safety checks. The controller's
  client library is not a project dependency (the private repo only exists on
  rig hosts): check it out beside this repo and install it into the venv with
  `uv pip install -e ../../emprise-gen3-controller` after `uv sync`. Start the
  server first from the controller repo on the machine that reaches the robot:

  ```
  cd ~/emprise-gen3-controller
  .venv/bin/python scripts/launch_server.py --config config_tuned.yaml
  ```

  then run any `sim_mannequin` config with
  `env_params: {robot: kinova_gen3, real_mirror_host: "127.0.0.1"}` (see
  `plain_mannequin_kinova_mirror.yaml`). At the first
  MPC step the real arm closes its gripper, zeros its joints (upright
  reference pose), moves to the sim's grasp configuration, and opens the
  gripper there; the two moves are streamed slowly through position mode
  (0.15 rad/s peak joint speed, `_MOVE_SPEED_RAD_S` in
  `envs/real_mirror.py`) — with `real_mirror_confirm_start: true` (default)
  the operator must confirm each move and the gripper opening at the
  terminal; set it to `false` for headless/mock runs. On exit — including Ctrl+C, which is caught to halt the arm before
  the process dies — the arm is returned to high-level mode, holding its
  last position. The arm can also be zeroed on its own:

  ```
  uv run python src/uncertain_feedback/envs/zero_kinova.py [--host HOST] [--yes]
  ```

- `real`: the real world. The human arm state is *measured* rather than
  simulated: OptiTrack rigid bodies on the shoulder, elbow, and wrist are
  streamed in over NatNet (multicast) and converted to the planner's `(7,)`
  configuration each step, so the MPC closes the loop on the actual person.
  Three more rigid bodies supply the registration: one on the **robot base**,
  whose position fixes where the robot stands (replacing `sim_mannequin`'s
  hardcoded `robot_base_offset`); one on the **collar**, which fixes where the
  person is; and one on the **right collar** (read at calibration only), which
  closes the last degree of freedom — the person's facing (see below).
  IK is analytical, from `ssik`'s prebuilt Kinova Gen3 solver
  (`ssik.prebuilt.gen3_ik`); PyBullet runs in `DIRECT` for scene geometry only
  (no physics, no cameras). Each step continues the branch the arm is already
  on, and enumerates every analytical branch only when that continuation leaves
  the controller's joint limits — see **Inverse kinematics** below. The robot is
  commanded through the same `real_mirror_host` ZMQ path as above. Unlike the
  `sim_mannequin` mirror, the first MPC step moves nothing and touches no
  gripper: **the grasp must already be established** before the run, and it is
  *measured* rather than assumed (see below). `env_params:`
  `mocap_host` (the OptiTrack PC),
  `mocap_rigid_bodies` (Motive streaming ids for `robot_base`, `collar`,
  `collar_right`, `shoulder`, `elbow`, `wrist`),
  `mocap_hold_timeout` (s, default 0.5 — how long a tracking dropout is
  covered by holding the last valid pose before the run raises and halts),
  `recording` (replay a saved snapshot instead of the live streams — see
  **Recording the real environment** below; set this *or* `mocap_host`, not
  both),
  `live_view` / `live_view_fps` (live mesh window — see below),
  plus `robot`, `robot_max_joint_delta`, `robot_joint_limit_padding`, and
  `real_mirror_host` as above; `real_mirror_confirm_start` here only prompts
  once before the arm starts tracking (there is no move to confirm);
  `control_mode` (default `position_joint` — the emprise controller mode the
  arm tracks targets in. Set `compliant_joint` for joint-space impedance: the
  arm yields to the person instead of tracking stiffly, taking the same
  sparse joint targets. Stiffness gains are the server's, from its
  `config_tuned.yaml`). See `plain_real.yaml`.

  **The grasp is measured, not assumed — and re-measured every step.** Put the
  gripper on the person's forearm and close it *before* starting the run — jog the
  arm there however you normally would. At each MPC step the env reads the real
  arm's joint configuration, computes the gripper pose from it, and stores the
  rigid transform between that pose and the measured forearm frame
  (`MeasuredGrasp` in `envs/grasp.py`); the commanded arm configuration is then
  mapped through *that* transform. So the MPC tracks where the gripper actually is
  on the limb, instead of the nominal 15%-along-the-forearm, top-down grasp the
  simulated envs place their robot at. The reference frame is the FK's forearm
  bone rotation, which carries its own roll and cannot flip when the forearm
  passes through vertical — so the gripper takes the forearm's full rotation each
  step rather than only its direction change.

  Re-measuring rather than capturing once matters because the physical grasp is
  not rigid over a trajectory: the forearm turns and slides a little inside the
  fingers, and sleeve and skin move over the bone. The transform is the lever arm
  the gripper is swung on, so a stale one converts the commanded forearm motion
  into the wrong gripper motion. Two consequences:

  - The command can be an **absolute** gripper pose. A transform captured once
    could not afford that — SMPL FK and the tracked limb disagree on segment
    lengths, so an absolute target re-anchors on that read-back bias every step
    and integrates it into drift, which is why `sim_mannequin` (and this env,
    before) commands a target relative to the read-back. Re-measuring absorbs the
    bias into the transform instead, which makes the pose implied by the measured
    configuration *exactly* the current end-effector pose — the relative form
    reduces to the absolute one identically.
  - The **on-forearm check below runs every step**, so it doubles as a slip
    guard: a grasp that creeps along the forearm or off it walks the offset out of
    tolerance and halts the run.

  With `real_mirror_host: null` there is no real gripper to read, so the dry run
  puts the IK robot on the nominal grasp and calibrates from that; the plumbing
  is otherwise identical.

  The preview reports the **grasp error** over the plan before prompting —
  position and attitude between the gripper pose each commanded configuration
  asks for and the one the robot actually reached, as mean, max, and the step
  the max falls on:

  ```
  [real] grasp error over the plan: position mean 35.1 mm, max 68.6 mm at step 39; attitude mean 5.1 deg, max 8.4 deg at step 38
  ```

  Zeros mean the arm tracks the plan exactly. Non-zero has two causes, both
  worth knowing before approving: a stretch of the plan outside the padded joint
  box, where the IK deliberately spends attitude to hold position (so the
  gripper stays on the forearm), and a plan that moves faster than
  `robot_max_joint_delta` permits, which shows up as the arm lagging.

  **Inverse kinematics.** Solved analytically by `ssik`'s prebuilt Gen3 artifact
  rather than numerically. It works in `end_effector_link` relative to
  `base_link`, so a target leaves both frames it arrives in — the PyBullet world
  the scene is built in (the robot stands at its *measured* base pose) and the
  `tool_frame` between the gripper's fingers where the grasp is measured, 12 cm
  further along. Two layers:

  - **Continuation** (the normal case, ~0.3 ms). `ssik` Newton-continues from
    the arm's current configuration and rejects its own step if it would land on
    a different branch. This comes first because the Gen3 is redundant: a pose
    has a whole self-motion manifold of exact solutions, so *which* one a solver
    returns is not pinned down by the pose, and taking whichever scores best
    walks the gripper across the person for nothing — measured over one plan it
    moved the solution up to 1.5 rad in a step against a
    `robot_max_joint_delta` of 0.01.
  - **Enumeration**, when continuation leaves the controller's padded joint box.
    `ssik` returns *every* analytical branch ranked against the current
    configuration, so the nearest reachable one is known outright instead of
    searched for.

  Only when no branch fits the box does anything numerical run: a bounded
  least-squares that keeps position and spends orientation
  (`_IK_ORIENTATION_WEIGHT_M_PER_RAD`), matching what the physical grasp does —
  the gripper stays clamped on the forearm and the wrist carries the miss. Its
  residual uses `gen3_ik.fk`, not PyBullet's: PyBullet holds link state in
  single precision, so differencing it over the optimiser's ~1e-8 step returns a
  Jacobian that is mostly rounding error.

  `ssik` has no released wheel for Python 3.10 (every published release is
  cp311+), so `pyproject.toml` pins the tested commit from `main`, where the
  3.10 floor landed. It asks for `numpy>=1.26`, overridden to the MDM pin
  (`numpy<1.24`) — its extensions are built against the numpy 2 headers, whose
  ABI runs back to 1.19.

  **Live view** (`live_view: true`, the default in the real config). Opens a
  PyBullet GUI window showing the scene the MPC is solving in: the measured
  person as a posed SMPL **mesh** (same fit the demo runner shows) and the
  **robot's own URDF meshes**, both in the registered frame. It comes up right
  after registration — before any command is sent — so a bad registration (person
  or robot in the wrong place, arm on the wrong side) is visible while nothing is
  moving. Requires a display; set `live_view: false` when running headless over
  ssh. Closing the window mid-run does not end the process: the env reconnects
  its pybullet backend headless, restores the robot's joint state, and the run
  continues on the real robot without the drawing.

  **The planner's skeleton** is drawn inside the person in orange: the five joints
  its FK returns and its costs read — spine3, collar, shoulder, elbow, wrist — as
  bones and joint balls (`ArmSkeletonBody`). The body around it is a shaped,
  skinned surface *posed from* that chain; this is the chain, so the two agreeing
  is the check that the mesh is not telling you a story. It is real geometry, not
  debug lines, so it also survives into `getCameraImage` screenshots and videos,
  and it is cheap enough to refresh every step while the mesh is rate-limited —
  during a run the skeleton is live even when the body around it lags. The person
  is therefore drawn translucent (`BODY_XRAY_COLOR`); an opaque body would simply
  hide the thing being checked. Lower that alpha for a fainter body, or raise it to
  1.0 to go back to a solid person and give up seeing the chain.

  **Goal ghost.** The configuration the run drives toward is drawn in the same
  window as a **translucent green arm** (`env.show_goal`, wired up in
  `build_run`), so the gap between the person's own mesh and the ghost *is* the
  remaining error. Only the arm is drawn: it is all the MPC controls, so a
  whole-body ghost would coincide with the person's mesh everywhere else and
  z-fight into speckle. A Cartesian goal fixes the wrist alone, so the posture
  shown is the nearest configuration reaching it (`q_reaching_wrist` in
  `kinematics.py`, a wrist-position least-squares fit pulled toward the arm's
  current configuration); joint-space configs pass their goal `q` straight
  through. It is set once, from the first goal, and does not follow later queued
  goals or MDM corrections. Transparency only renders in the GUI window — the
  offscreen TinyRenderer used by `getCameraImage` ignores alpha.

  PyBullet cannot update a mesh's vertices, so each human pose replaces the whole
  6890-vertex body — ~140 ms in the GUI, during which the MPC step is blocked and
  the mocap receive thread is delayed toward `mocap_hold_timeout`. The mesh is
  therefore rate-limited by `live_view_fps` (default 5); the robot is re-posed
  every step regardless, since `resetJointState` costs nothing. Raising
  `live_view_fps` buys smoother human motion at the cost of a slower control loop
  — and above ~10 it starts tripping `MocapStaleError`.

  **Why the right-collar body matters.** The person's orientation relative to
  the robot is one unmeasured degree of freedom, and getting it wrong rotates
  every measured bone direction (with `sim_mannequin`'s `166 deg` base yaw
  carried over, the *left* arm landed on the person's right). The left→right
  collar line is the torso's mediolateral axis — requiring its measured
  direction to match the start pose's *solves* the registration yaw instead of
  assuming it, with no assumption about the arm. The robot is then loaded into
  the scene at that solved yaw, so the scene and the measured directions share
  one frame. Only the yaw is fitted: mocap, the Kinova base, and PyBullet are
  all Z-up, and any leftover angle is measurement noise in the collar bodies'
  heights, which must not tilt the world. `mocap/monitor.py` prints the solved
  yaw, and a near-vertical collar axis (which would leave the yaw undetermined)
  is rejected outright. Mount the two collar bodies so their pivots straddle
  the sternum symmetrically: the line between them *is* the measured facing,
  so a right body sitting forward or back of the left biases the yaw by that
  offset angle.

  **Where the person is, is measured too.** The registered PyBullet frame *is*
  the mocap world turned by the solved yaw, so the person's torso is anchored on
  their **measured collar** and the robot on its measured base. Neither is a
  constant of the config: sit somewhere else next run and the whole body moves
  there, while the bolted-down robot stays put. The config's start pose supplies
  the torso's shape and orientation only — its position is discarded. Cartesian
  goals are spine3-relative, so they follow the person, and the anchor is frozen
  for the run, which is what the planner's `Human` requires. A run must therefore
  plan on the `Human` that `env.measure(human)` returns (`planners/run.py` does);
  planning against the config's `spine3_pos` would put the goals on a torso that
  is not where the person is.

  Within a run, only bone *directions* come from mocap: they are re-anchored at
  the frozen collar and rescaled to SMPL bone lengths, so mid-run torso
  translation is deliberately not tracked — the registration yaw is likewise
  solved once, so a person who rotates in their seat drifts out of registration
  silently.

  **The run starts from the measured arm configuration.** `RealEnv.measure`
  registers against the person before planning and hands the planner the pose
  they are actually in — it prints
  `[real] waiting for mocap rigid bodies [...]` first, so a run stalled on
  untracked markers is visible instead of looking like a hang. The arm they
  start with need not match the config's
  `arm:` — every slot, clavicle included, is overwritten by mocap.
  Registration moves nothing; the robot still takes its grasp on the first MPC
  step, at the forearm's measured position.

  **Motive setup.** In Motive's Streaming pane set **Local Interface** to the
  OptiTrack PC's LAN address (on loopback the stream never leaves that
  machine), transmission `Multicast` on `239.255.42.99`, command port `1510`,
  data port `1511`, **Z-up**, and enable **Rigid Bodies**. Keep the up axis Z:
  mocap, the Kinova base, and PyBullet then share one vertical, which is what
  lets the registration be a single yaw; a Y-up stream would only add a fixed
  conversion and another place for a sign to be wrong.

  The **robot base body's orientation must be aligned to the Kinova base frame**
  (`+x` forward, `+z` up — `+x` is the Gen3's reach direction: at the repo's
  home configuration the gripper sits at `(0.576, 0.002, 0.434)` in the base
  frame). It is used *only* for the robot's facing in the scene, never for the
  measured bone directions, so a misaligned plate leaves the person correctly
  placed while the robot is loaded rotated away from reality — IK then solves
  against the wrong pose, with nothing catching it, so check it in the dry run.
  Create the six rigid
  bodies and put their streaming ids in `mocap_rigid_bodies`. NatNet 3 or
  newer is required (verified against Motive 3.0.3.1 / NatNet 4.0).

  **Verify before anything moves**, in this order:

  ```
  # 1. mocap only, no robot: validity, frame rate, derived q, rendered arm
  uv run python src/uncertain_feedback/mocap/monitor.py --host 192.168.2.243 \
      --base-id 1 --collar-id 2 --collar-right-id 6 --shoulder-id 3 \
      --elbow-id 4 --wrist-id 5 --video mocap_check.mp4

  # 2. full loop on the live person with real_mirror_host: null — IK is solved
  #    but no command reaches the arm
  uv run python src/uncertain_feedback/planners/run.py \
      --mpc-config src/uncertain_feedback/planners/mpc/configs/plain_real.yaml \
      --env-video real_rollout.mp4

  # 3. the same with real_mirror_host set, after taking the grasp by hand and
  #    launching the controller server
  ```

  `--env-video` renders the *measured* arm trajectory through
  `ArmVisualizer.render_rollout_video()`.

  **Recording the real environment.** `env: real` senses the world through
  exactly two channels — the OptiTrack stream and the Gen3's measured joint
  state — so both can be captured to a file and replayed later without the lab.
  Reading the arm is passive: nothing is commanded, no mode switched, the
  gripper untouched.

  ```
  uv run python src/uncertain_feedback/envs/record_real.py \
      --host 192.168.2.243 --controller-host 127.0.0.1 \
      --require-bodies 1 2 3 4 5 6 --seconds 30 \
      --out real_recordings/lab.npz
  ```

  It stores every streamed rigid body (not only the configured six) plus the
  full robot state per frame, and blocks until `--require-bodies` are all
  tracked so the window does not open on a dropout. Point `env_params.recording`
  at the file to replay it — see
  `ik_gated_replay.yaml`, which needs no hardware, no
  display, and no network:

  ```
  uv run python src/uncertain_feedback/planners/run.py \
      --mpc-config src/uncertain_feedback/planners/mpc/configs/ik_gated_replay.yaml
  ```

  Everything measured is the real thing: the registration and its yaw, the
  person's segment lengths, the robot's base pose, the grasp read off the
  recorded joint configuration, and therefore the analytical IK and the
  feasibility gate. A relative `recording` path is resolved from the repo root,
  because loading MDM chdirs the process into its submodule.

  **What replay does not reproduce is the loop closing on the person.** The
  mocap side is playback: `execute` returns the *recorded* configuration, so the
  person does not respond to the robot and the human arm does not advance no
  matter what is commanded (the robot side does move — `ReplayMirror` is an
  ideal tracker seeded at the recorded joints). A full `run.py` replay therefore
  exercises every solve but runs out its step budget in place. For a rollout
  that actually progresses, use the planner's offline stand-in — the same
  `RobotPlanPreviewEnv` rollout the plan preview runs
  (`_rollout_gated_reference_trajectory` in `planners/run.py`), which drives the
  arm kinematically from the measured snapshot and reaches the Cartesian goal.

  **Rendering that rollout with meshes.** `RealEnv.save_scene_video(human_q,
  robot_q, path)` renders the live view's scene offscreen — the person as an
  SMPL mesh shaped to their *measured* arm lengths, the Gen3 at its measured
  base, the green goal ghost — so a headless replay still shows whether the
  robot is where the person is, which a stick figure of the joint angles cannot.
  Pass the planner's own robot joints where it has them (the gated and
  robot-action rollouts report them per step); pass `None` for a human-space
  rollout and the robot is chased through the same IK `execute` uses. Needs no
  display: pybullet renders it in `DIRECT`. The arm chain is in the scene but
  the offscreen renderer draws the body opaque, so use `save_video` to see the
  chain itself.

  **The plan is previewed before anything moves** (`preview_plan: true`, the
  default; needs `live_view`). After registration the run rolls the same planner
  — same action space, same feasibility gate, against the same robot IK and
  padded joint box — with the same goals and costs, kinematically from the
  *measured* start configuration, drawing each step in the live view the moment
  its MPC solve finishes — the
  person's mesh at the registered anchor, posed by the same FK the planner costs
  against, the Gen3 at its measured base, the gripper carried by the grasp
  measured off the real arm — then asks:

  ```
  [real] planning the preview — each step is drawn in the live view as it is solved (robot + arm chain every step, mesh at live_view_fps)
  [real] preview done. Enter = run on the robot, n = abort:
  ```

  Answering `n` ends the run before the first command. Drawing goes through the
  same rate limit as the run's live view — the robot and the planner's arm chain
  move every step, the person's mesh (~140 ms per re-pose) refreshes at
  `live_view_fps` — so the preview runs at roughly planning speed, and the
  animation *is* the planning progress: a plan going somewhere unacceptable is
  visible without waiting for the rest of the rollout. The preview is a
  kinematic rollout, so it assumes the arm tracks each command exactly; the real
  loop closes on mocap and will drift from it.

  The drawn arm is the planner's arm: `_start_live_view` hands the calibrated
  segment lengths to `SmplMeshCache`, which fits `betas` to them, and every mesh
  pose is shifted so its shoulder lands on the FK's — measured at under a
  millimetre from collar through wrist on subjects 5–12% off SMPL neutral (it was
  ~4 cm at the wrist before the shape fit, against a 0.05 m
  `cartesian.threshold`). Its *torso*, legs, and head are still the config
  `pose:`: nothing measures them, the MPC does not use them, and the shape fit
  leaves them about a centimetre off the anchor the goals hang from.

  Which rollout previews the run is `_select_preview_rollout` in
  `planners/run.py`: configs with `constraints:` preview constrained, configs
  with `robot_actions:` preview the robot-action solve, plain Cartesian
  configs preview the human-action rollout — the preview always carries the
  same feasibility constraints and action space as the run. The robot-action
  and constrained rollouts run against `RobotPlanPreviewEnv`, an offline
  double of the env frozen at the measured state that delegates exact IK back
  to the env itself; they report their own robot joints per step, so the
  window shows the planned robot rather than a second IK chasing the arm. A
  feedback correction does not exist before the run — the user has not spoken
  yet — so only the goal-seeking phase is previewed, and configs without a
  `cartesian:` section skip the preview.

  The grasp is re-measured every step from the real ee pose and the measured
  forearm frame, and the gripper pose it implies rides the forearm rigidly —
  rotation included. The IK tracks that rigid pose exactly while it is
  reachable (the joint limits planned against are the emprise controller's
  table, which now carries the kortex URDF hard stops minus
  `robot_joint_limit_padding`); if a stretch of the plan leaves the reachable
  set, position wins — the gripper stays on the forearm and the wrist attitude
  carries the miss, rather than the robot drifting off the arm. The
  measured grasp itself is used as given — nothing checks that it landed on the
  forearm. A wrong registration yaw, a base plate misaligned in Motive, or a
  mirror arm that was never actually placed on the person (e.g. a fresh sim
  controller) bakes that offset into a long lever arm the commands then swing
  through, so verify the registration in the dry run (`real_mirror_host: null`)
  — which stages the robot at the nominal grasp — before commanding the arm.

Every planner takes the env at construction (defaulting to `kinematic`), and
`step` returns the configuration the env actually achieved. Envs also expose
`visualize()` (image of the current state) and `save_video()` (video of the
whole executed trajectory); `sim_robot_visual` frames stack a front view over
a top-down view. Pass `--env-video out.mp4` to `run.py` to write the env's
video at the end of a run:

```
uv run python src/uncertain_feedback/planners/run.py \
    --mpc-config src/uncertain_feedback/planners/mpc/configs/plain_sim.yaml \
    --env-video env_rollout.mp4
```

(`plain_sim.yaml` is the Cartesian no-MDM config with
`env: sim_robot_visual`; `plain_mannequin.yaml` is the
same run with `env: sim_mannequin`;
`plain_mannequin_kinova.yaml` is the mannequin run
with the Kinova Gen3;
`plain_mannequin_kinova_mirror.yaml` additionally
mirrors the sim robot onto the real Gen3;
`plain_real.yaml` is the mocap-closed-loop real run;
`mdm_llm_real.yaml` is the *full method* on that rig (see
below); the `--env-video` flag works with any env).

### The `robot_ik` feasibility constraint

A `constraints: robot_ik:` section keeps sampling human-arm deltas, but gates
each rollout's first `grasp_residual_frames` frames with the robot environment's
own IK. On `env: real`, this is the same analytical Gen3 branch continuation
used for execution — one vectorized Newton batch over every sample, seeded
sequentially through each rollout and filtered against the controller's padded
joint-limit box. A rollout is discarded when its remaining gripper pose error
exceeds `constraints.robot_ik.max_residual` (metres + radians). Each sample set
includes a zero-motion hold, so an all-infeasible draw holds instead of
selecting the least-infeasible motion.

**The gate continues; it does not enumerate.** Execution's
`solve_robot_ik_exact_batch` falls back to enumerating every analytical branch
for candidates continuation cannot place, because execution has to command
something and the nearest reachable branch is the best available. The gate uses
`track_robot_ik_batch` instead, which stops at continuation, for two reasons. A
branch change is an *exact* solution, so the residual check cannot fault it, yet
it sits far enough away that the arm spends tens of steps at
`robot_max_joint_delta` reaching it with the grasp wrong the whole way — a
measured case needed 0.78 rad, or 78 steps at the default cap. And enumeration
is serial: one call costs about as much as the entire vectorized continuation
over all 1000 samples, and it is paid on exactly the candidates about to be
discarded. Gating on the enumerating solve made the cost scale with
*infeasibility*, so a plan pressed against a limit went from 16 ms to tens of
seconds per frame and stayed there, since the resulting hold keeps the arm in
the region that caused it:

| samples continuation rejects | gate cost (continuation) | gate cost (with enumeration) |
| --- | --- | --- |
| 0 / 1000 | 16 ms | 16 ms |
| 62 / 1000 | 21 ms | 1.6 s |
| 814 / 1000 | 32 ms | 26 s |
| 983 / 1000 | 78 ms | 41 s |

The gate does not apply `robot_max_joint_delta`; that remains an execution-rate
cap rather than an IK joint limit. The preview *does* apply it when carrying its
robot along, as execution will, so a joint-limit-feasible plan can still show
transient robot lag there if it asks for faster motion than that cap permits.

The preview runs this constrained planner (`preview_plan`, below). It has to:
previewed unconstrained it drew the run walking into exactly the poses the
constraint discards, ending with the gripper visibly off the forearm — a
trajectory the run would never take.

```
uv run python src/uncertain_feedback/planners/run.py \
    --mpc-config src/uncertain_feedback/planners/mpc/configs/ik_gated_real.yaml
```

This config sets `control_mode: compliant_joint`, so the arm tracks the plan
with joint-space impedance — it yields when the person resists rather than
wrestling the grasp. Expect the measured joints to lag the commanded targets
more than under `position_joint`; `_drive` re-solves from the measured state
each step, so the loop self-corrects, but the per-step grasp-error report reads
slightly optimistic.

### Full method with the IK screens

Adding a `feedback:` section (with `uq:`) to a constrained config gives the
full method with MDM/UQ/LLM corrections on top of the constraint. The goal
phase is the constrained sampling above, unchanged. MDM playback stays
direct — rate-limited frames, no sampling — but MDM knows nothing about the
robot, so an unreachable frame would otherwise land in execution's IK
fallbacks: the branch enumeration (an exact solution up to ~1.5 rad away that
the arm then chases for tens of steps with the grasp wrong throughout) or the
position-priority miss (attitude twisted against the forearm). Playback is
therefore screened with the same continuation IK at three points, all against
the live measured grasp and robot state:

- **Push**: when a correction is queued, its frames are walked sequentially
  through continuation IK from the current robot joints; unreachable frames
  are dropped with a `[push] dropped n/m ...` report, and playback follows the
  reachable ones. (The walk advances only through kept frames — the ones
  playback will actually visit.)
- **Step**: each rate-limited playback step is checked before it is commanded
  (~0.3 ms) and held when continuation cannot place it, so `_drive`'s own solve
  is guaranteed to succeed by continuation — neither fallback ever fires
  during playback.
- **Stall**: the cursor normally advances only once the measured arm reaches
  the frame, so a frame the arm cannot reach — or settle on, under compliant
  control — would hold the run forever. Closest approach to the frame is
  tracked instead (monotone, so mocap jitter cannot reset the counter), and
  after `playback_stall_steps` steps without progress the frame is skipped
  with a `[playback] frame i stalled ...` log. A person actively resisting
  reads as a stall too — the arm yields and moves on rather than pressing.

The executed motion is the trajectory's *reachable shadow*: exact tracking
wherever the correction is feasible, decelerate-hold-skip across the stretches
it is not. `mdm_ik_gated_real.yaml` is
`mdm_llm_real.yaml` with the `constraints: robot_ik:` keys and
`control_mode: compliant_joint` (any residual model mismatch becomes a bounded
gentle pull, not a wrench — verify the server-side gains in
`emprise-gen3-controller`'s `config_tuned.yaml` with the mannequin held before
a live run):

```
uv run python src/uncertain_feedback/planners/run.py \
    --mpc-config src/uncertain_feedback/planners/mpc/configs/mdm_ik_gated_real.yaml \
    --interactive --env-video real_gated_full_method.mp4
```

Stage it like every real run: mocap monitor, then the whole loop with
`real_mirror_host: null` (type a correction and check the `[push]` and
`[playback]` reports with nothing commanding the arm), then live — a
trivially-reachable correction first, then a deliberately over-extended one to
watch drop → hold → skip. Two rig-tuning notes: under `compliant_joint` the
measured arm settles short of commands, so if steady-state deflection under
load exceeds `max_playback_delta` (0.002) every frame finishes by stall-skip —
loosen it if the skip logs say so; and a fully-unreachable correction costs at
worst `feedback.frames × playback_stall_steps` steps of the session's `steps`
budget.

### The robot action space (`robot_actions:`)

A `robot_actions:` section switches the same Cartesian planner to sampling
**robot joint deltas** instead of human-arm deltas:
every rollout is robot-feasible by construction, each rolled-out ee pose is
mapped through the rigid measured grasp back to a human arm configuration for
the (unchanged) human-arm costs, and the best joint target is sent to the robot
directly — no grasp FK, no IK, no per-joint delta clipping. It requires
`env: sim_mannequin` or `env: real`, and takes five keys:
`max_joint_delta` (per-step inf-norm cap on sampled joint deltas, rad),
`joint_delta_std` (sampling-noise std around the warm-started previous
plan, rad; keep it well below the cap or the uniform rescale drowns the warm
start in noise — `null` defaults to a third of the cap),
`infeasibility_weight` (soft penalty on motions the grasp cannot
transmit), and `max_grasp_residual` / `grasp_residual_frames` — a hard gate
that discards any rollout whose first `grasp_residual_frames` frames exceed
`max_grasp_residual` (metres of elbow displacement + radians of untransmitted
roll per frame). Only the leading frames are gated — they are what actually
gets executed; the tail is re-solved every step and stays soft-penalized. The
residual floor scales with `robot_actions.max_joint_delta`, so tighten or loosen the
gate together with the sampling scale; a tighter gate preserves the grasp more
strictly at the cost of slower goal progress (a very large value disables it).

```
# sim rehearsal (Kinova mannequin, physics)
uv run python src/uncertain_feedback/planners/run.py \
    --mpc-config src/uncertain_feedback/planners/mpc/configs/robot_mannequin_kinova.yaml \
    --env-video robot_action_sim.mp4

# real rig, same dry-run-first protocol as plain_real.yaml
uv run python src/uncertain_feedback/planners/run.py \
    --mpc-config src/uncertain_feedback/planners/mpc/configs/robot_real.yaml \
    --env-video robot_action_real.mp4

# full method (MDM/UQ/LLM corrections) with the robot-action sampler
uv run python src/uncertain_feedback/planners/run.py \
    --mpc-config src/uncertain_feedback/planners/mpc/configs/mdm_robot_real.yaml \
    --interactive --env-video robot_action_full_method.mp4
```

MDM playback with `robot_actions:` keeps its rate-limited cursor, but
each playback frame is tracked with the robot-action solve rather than commanded
through IK, so its `feedback.max_playback_delta` is looser (0.02) than the
human-action config's 0.002 — the robot-space tracking has a noise floor the
cursor must be able to cross.

The plan preview on `env: real` rolls out the *actual* robot-action solve
against a kinematic stand-in of the measured rig (robot chain, measured grasp,
joint state — see `envs/robot_preview.py`), so the animation poses the robot at
its planned joints and the robot and arm stay consistent by construction. The
human-action configs keep the previous preview, whose robot chases the
human-space plan through IK and can visibly lag it.

### Interactive corrections with a live person (`--interactive`)

`env` is orthogonal to the planner modules, so the full method — MDM
correction, UQ clustering, one LLM cost per round — runs on the real rig by
config alone: `mdm_llm_real.yaml` is
`plain_real.yaml`'s env with a `feedback:` section (uq
nested) and the LLM-cost keys.
Prefer `mdm_ik_gated_real.yaml` (previous section) when the
robot is in the loop — same method, but every robot-facing step is IK-screened
so unreachable MDM frames are dropped, held, or skipped instead of handed to
execution's IK fallbacks.

What a config cannot supply is *when* a real person wants a correction and *what
they say*: a scripted run injects one preset `--text` at `text_time`. Pass
`--interactive` and both come from the operator instead:

```
uv run python src/uncertain_feedback/planners/run.py \
    --mpc-config src/uncertain_feedback/planners/mpc/configs/mdm_llm_real.yaml \
    --interactive --env-video real_full_method.mp4
```

Press **enter** at any point to pause at the next MPC step, then type what the
person asked for (typing the correction directly and pressing enter does both at
once). The run then does exactly what it does in a scripted round — MDM samples
from the arm's *current* pose, the cluster picker opens, an LLM cost is generated
and stacked — and resumes tracking the chosen correction. Repeat as often as the
person speaks; `steps` bounds the whole session. `text_time` is ignored, and
`--text` with it.

While paused nothing is commanded, so the arm stays where the controller last put
it — the person is held, not released. Enter pressed during the pause queues the
*next* pause rather than being swallowed, so an accidental double-press costs one
extra round. `--interactive` requires an MDM-backed planner and is rejected
before the env is built, i.e. before anything touches the hardware.

Two knobs matter more here than in sim:

- **`feedback.uq.auto_cluster` must stay unset** for the person to choose among the
  clusters — that is the point of sampling several. With it set, the round takes
  that cluster silently.
- **`max_playback_delta`** (0.002 in the real config, against `max_angle_delta`
  0.001) bounds how far the commanded configuration may lead the *measured* arm
  while the correction plays back. Playback advances a frame only once the arm
  reaches it, and the env's `robot_max_joint_delta` clips every robot joint
  besides, so raising it makes corrections finish sooner rather than making the
  robot lunge — but it is the first thing to re-tune on the rig, together with
  `steps` (3000, since every correction is traversed at those caps).

Stage it exactly like the no-MDM real run: mocap monitor first, then the whole
loop with `real_mirror_host: null` so MDM, the picker, and cost generation all
run against the live person while no command reaches the arm, then set the host.
The generation stalls are worth knowing before someone is in the gripper: 500
diffusion samples plus an LLM round pause the loop for tens of seconds with the
arm held. Lower `feedback.uq.diffusion_samples` or set `llm_cost.enabled: false` to
shorten them.

### Simulated user (`user:`)

Every run loads a simulated care recipient alongside the pose, selected by the
optional YAML key `user:` (default `unrestricted` — no movement restrictions).
Restricted personas (`adhesive_capsulitis`, `elbow_contracture`, `painful_arc`,
`stroke_flexor_synergy`, `triceps_long_head_contracture`,
`biceps_long_head_contracture`, `brachial_plexus_mechanosensitivity`,
`out_of_synergy_reach_preference`, `cross_body_pain`;
see `src/uncertain_feedback/simulated_users/personas.py`)
carry hidden joint-limit bounds and a fixed feedback line. When the configured
user has bounds:

Hidden feature bounds are soft comfort/evaluation penalties, not simulator hard
stops. They may encode either a physical or symptom-limited range or a documented
movement preference; each persona description states which interpretation applies.
`out_of_synergy_reach_preference` models the rehabilitation goal of combining
shoulder flexion/elevation with elbow extension during outward reaching, a movement
outside the post-stroke flexor synergy ([Hadjiosif et al., 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11403926/);
[Ellis et al., 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5825888/)).

- `--text` defaults to the user's feedback line (an explicit `--text` still wins;
  with the unrestricted user the default stays `"move my arm up"`).
- `feedback.uq.user_cluster: true` delegates UQ cluster selection to the user (it picks
  the most comfortable cluster mean), taking precedence over `feedback.uq.auto_cluster`
  and the interactive picker.

The same hidden bounds are the evaluation ground truth for the method-level
experiments that will live in the repo-root `evaluation/` directory.

Two personas limit how fast the arm is moved instead of where it goes
(`SimulatedUser.speed_limits`, a tuple of `SpeedLimit`; they have no `bounds`, so
the path benchmarks above skip them and only the speed evaluation below uses them):

- `spastic_elbow_flexors` caps the signed elbow *extension* rate, with a cap that
  depends on the elbow angle: 0.14 rad/s (8°/s) at or below 0.79 rad (45°) of
  flexion, rising by 2.5 rad/s per radian of flexion above that. It is the Tardieu
  picture (the catch comes earlier the faster the stretch) written as the fastest
  stretch that reaches each angle without a catch, from the stretch-reflex
  threshold line λ* = λ − μv with λ at 45° of flexion and μ = 0.4 s.
- `moved_too_fast` caps the hand at 0.25 m/s and the elbow at 0.125 m/s, wherever
  the arm goes.

The numbers and their sources are in each persona's `description`; they are
placeholders pending review. A single frame has no speed, so a speed persona
notices over a window (`noticed_speed_limit`: the limit's margin, speed minus
cap, averaged over `SPEED_NOTICE_WINDOW` = 5 steps = 0.25 s, is positive) and says
which limit it was (`verbalize_speed`, e.g. "slow down, you're straightening my
elbow too fast"). `run_episode`, `CorrectionSession` and the demo runner still
trigger on the path bounds only.

### MDM + UQ Config
Save as `src/uncertain_feedback/planners/mpc/configs/mpc_mdm_uq.yaml`:
```yaml
steps: 750
horizon: 10
n_mpc_samples: 512
seed: 0  # reproducible MPC action sampling
max_angle_delta: 0.0025
pose: "src/uncertain_feedback/motion_generators/mdm/demo_pose.pt"

feedback:
  trajectory_fraction: 1.0
  frames: 50
  uq:
    diffusion_samples: 128
    n_clusters: 3
    clusterer: agglo_end_pose  # kmeans_end_pose | agglo_end_pose | agglo_path_pca | agglo_t2m
    auto_cluster: null
    scale: 1.0  # default motion-magnitude scale for the chosen cluster
    steering:
      mode: "cg"            # cg (default) | resample | off
      resample_steps: [15, 25, 35, 45]
      temperature: 0.5        # resample only
      guide_from: 10          # cg only
      guidance_weight: 1.0e5  # cg only

cartesian:
  goals:
    - [0.3, 0.5, 0.0]                                   # a wrist point
    - box: {low: [0.2, 0.4, -0.1], high: [0.4, 0.6, 0.1]}
    - sphere: {center: [0.3, 0.5, 0.0], radius: 0.08}
    - features: {elbow_flexion: [1.0, 1.6], shoulder_abduction_adduction: [null, 0.5]}
  threshold: 0.01
```

Goals are worked through in order; a region counts as reached as soon as the
terminal state is inside it (plus `threshold`). `configs/plain_box.yaml` is the
plain goal-seeking baseline with a box goal:
```
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/plain_box.yaml --save box.mp4
```

### Care-task goal-region demos

These left-arm simulation presets start with the arm lowered and bent (the
armrest preset starts it hanging). Every preset uses the seated body except the
supine bed transfer; keep evaluation tasks seated, since MDM's direction words
were trained for sitting. Loading these poses requires the configured MDM assets, but none
of these presets samples language corrections or calls an LLM:

```bash
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/bathing.yaml --save outputs/bathing.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/transfer.yaml --save outputs/transfer.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/transfer_bed.yaml --save outputs/transfer_bed.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/pressure_sore_relief.yaml --save outputs/pressure_sore_relief.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/dressing_first_sleeve.yaml --save outputs/dressing_first_sleeve.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/dressing_second_sleeve.yaml --save outputs/dressing_second_sleeve.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/bp_access.yaml --save outputs/bp_access.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/edema_elevation.yaml --save outputs/edema_elevation.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/wheelchair_armrest.yaml --save outputs/wheelchair_armrest.mp4
uv run python src/uncertain_feedback/planners/run.py --mpc-config src/uncertain_feedback/planners/mpc/configs/elbow_extension.yaml --save outputs/elbow_extension.mp4
```

- **Bathing:** seated body (e.g. a shower chair); upper-arm elevation ≥75° from
  straight down and lateral abduction ≥45°, opening access under the arm. Both
  bounds must hold together.
- **Assisted chair-to-chair preparation** (`transfer.yaml`): seated body, with
  the forearm gathered over the abdomen or chest. A broad outer box keeps the
  forearm near the torso, and a central wrist box excludes an arm left out to
  the side. The wrist may remain on the near side of the midline. There is no
  elbow-specific box or required elbow angle, leaving room for different
  shoulder mobility and elbow flexion limits. Depth is kept shallow: the
  forearm must lie 0.06–0.18 m in front of spine3, with the wrist at
  0.08–0.18 m. These are world-Z bounds in the seated preset.
- **Assisted bed-to-chair preparation** (`transfer_bed.yaml`): the same broad
  arm-gathering region rotated for a supine body with extended legs; the
  corresponding shallow depth bounds are along world Y. This
  represents preparing the arm before an assisted/hoist transfer.

These transfer goals describe a set of useful arm placements, rather than one
folded pose. Persona comfort costs can choose a placement within that set.
The goals do not override a persona's limits or guarantee feasibility for every
possible limitation. The bathing preset retains its task-specific access bounds;
it is not expected to accommodate limits below its required elevation.

These demonstrate **left-arm preparation**, not completion of a whole-body
transfer: the right arm starts folded and remains fixed, as does the body.
Support surfaces, caregiver, and hoist are not simulated. The chair scenario assumes assistance rather than
an independent transfer that uses the arm to push off.

Six further presets reuse the seated body. Each goal names where the arm must
be for a caregiver to perform one step, and leaves the rest of the posture to
the persona's comfort costs:

- **Pressure-sore relief** (`pressure_sore_relief.yaml`): move the left elbow at
  least 0.10 m from where it started, in any direction, to take the load off that
  spot (e.g. an elbow resting on a wheelchair armrest). The goal is start-relative
  (`displacement`), so a limitation that blocks the most direct move leaves others
  open.
- **First sleeve** (`dressing_first_sleeve.yaml`): the wrist reaches out to the
  left, 0.38–0.70 m from spine3 and between waist and chest height, where a
  caregiver holds the sleeve opening. Only the wrist is constrained.
- **Second sleeve** (`dressing_second_sleeve.yaml`): the wrist goes back and
  down, at least 0.15 m behind spine3 and between hip and lower-chest height,
  into an armhole draped behind the hip. This one requires shoulder extension.
- **Blood pressure / IV access** (`bp_access.yaml`): both elbow and wrist sit in
  a heart-height band (−0.08 to 0.06 m in Y), lateral of the shoulder, so the
  forearm rests on a table in front or an arm board to the side.
- **Edema elevation** (`edema_elevation.yaml`): the wrist is raised 0.10–0.40 m
  above spine3, in front or to the side (above heart height, below overhead).
  Elbow height is free.
- **Wheelchair armrest** (`wheelchair_armrest.yaml`): both elbow and wrist in
  the armrest's height band (−0.22 to −0.08 m in Y) beside the thigh. The YAML
  `arm:` starts the arm hanging off the side of the chair, with ~34° of elbow
  flexion so the start already respects the elbow-contracture personas.

- **Elbow extension** (`elbow_extension.yaml`): passive range of motion, the elbow
  straightened to within 20° of full extension (a `features` goal on
  `elbow_flexion` alone; where the arm is held meanwhile is free). The task the
  speed evaluation uses for the spasticity persona, since nothing but elbow
  extension reaches it.

These are positioning proxies: tables, armrests, pillows and garments are
neither simulated nor drawn.

`forearm_box` contains both elbow and wrist. Optional `elbow: {low, high}` and
`wrist: {low, high}` boxes add simultaneous endpoint requirements, drawn as
smaller boxes. These are not sequential waypoints. The cost sums squared
distances to every required box; the star marks the wrist target box center.
Bounds are in metres relative to spine3, along world axes. For the seated body,
+x is left, +y is up, and +z is forward; for the supine body, +y is above the bed
and +z is toward the feet. Exact bounds live in the YAML files. All presets use
`threshold: 0.001` as numerical slack (radians for bathing, metres for transfer).

The static `transfer_seated_pose.pt` and `transfer_bed_pose.pt` assets use the
existing normalized HML263 representation. They derive from `mdm_sit_pose.pt`:
place the left arm in the lowered start used by the original demo, and place the
right elbow/wrist at spine3-relative [−0.16, −0.10, 0.08] and [0.04, −0.13, 0.21]
metres, respectively, so that arm is already folded. For the bed pose, replace
the eight leg joints with SMPL T-pose offsets about the pelvis and rotate the
whole skeleton −90° about world X. Each pose is encoded from two identical
frames with `data_collection.common.hml263.positions_to_hml263`, using the
loaded MDM dataset's normalization statistics; the first frame is stored.

The browser Demo Runner's saved-goal editor currently supports point goals only;
run these region presets through `planners/run.py` or `evaluation/run_experiment.py`
(see *On task configs (goal regions)*).

`feedback.uq.clusterer` selects the clustering method (used by the demo runner;
the MPC planner keeps its injected clusterer):

- `kmeans_end_pose` — KMeans on spine3-relative arm-chain positions at a
  single late frame.
- `agglo_end_pose` — same end-pose features, average-linkage agglomerative
  (default).
- `agglo_path_pca` — full-trajectory features (arm-chain path resampled to 15
  equidistant-arclength waypoints, PCA to 95% variance), agglomerative.
- `agglo_t2m` — 512-dim T2M motion-encoder embeddings (the FID/R-precision
  evaluator), agglomerative. Requires a one-time weights download:

  ```bash
  cd src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model
  bash prepare/download_t2m_evaluators.sh  # needs gdown
  ```

#### Steering diffusion sampling toward the user's cost (`feedback.uq.steering`)

`mode: "cg"` (the default, and what every checked-in config ships) biases
sampling toward the bounds given in `steering.bounds` (see below), so the
candidates that reach clustering already respect that cost; `mode: "off"`
samples MDM unsteered. Steering never reads the simulated user's hidden bounds —
they are the evaluation ground truth — so a config without `steering.bounds`
samples unsteered whatever its `user:`. The cost is compiled from the bounds on
the five pose features and read off each denoising step's `x̂0` prediction; a
bound reading shoulder rotation steers only on frames whose elbow is bent at
least 0.3 rad (`ROTATION_DEAD_ZONE`), and `JointBoxLimit`s are skipped (named in a
log line). Steering is implemented by the MDM backend; with any other backend
the run logs a skip and samples unsteered, as it does when no bounds are given. In the `evaluation/` harness the method's `full` arm steers from its
learned bounds (`steering: learned`); steering from the hidden bounds is the
labelled ceiling (`full_hidden_limit_steering`, `no_learning_cg`).

The key applies to both frontends: `run.py` steers every UQ correction round
with the YAML mode, and the demo runner's stage-2 **Steering** dropdown starts
at the YAML mode and can override it per generation (the other knobs stay
YAML-only).

- **`cg`** (classifier guidance, the default): from `guide_from` on, nudge the
  reverse diffusion mean by `-guidance_weight · ∇ₓ cost(x̂0)`. Roughly doubles
  sampling time (≈5 s → ≈9.5 s at N=500 × 50 frames), needs a differentiable
  cost, and `guidance_weight` needs per-cost calibration — the useful band is
  1e4–1e5 — but it also handles the case `resample` cannot: a prompt that
  genuinely contradicts the cost.
- **`resample`** (alternative): at each `resample_steps` index, score every
  chain and resample the population with weights
  `softmax(-z(cost)/temperature)`. Cost-agnostic (the cost need not be
  differentiable), effectively free at N=500, and it can only reweight motions
  MDM was already willing to produce — so samples stay on-manifold. In the
  triceps stress scenario this took oracle violations from 28% of samples to 0%
  with cluster diversity preserved (endpoint spread slightly *up*).

Each scoring step is logged (`cost`, fraction violating, ESS, surviving
ancestors in `resample`). When the first event shows ~every sample violating
*and* an ESS collapse, the log carries an explicit conflict warning: the prompt
and the cost disagree, so mere reweighting (`mode: resample`) cannot help — the
remaining levers are guidance (`mode: cg`, the default) and rewording the
correction. The warning is a diagnostic only; nothing switches mode
automatically.

Either mode then prunes: once sampling ends, every sample's arm is solved by IK,
re-anchored onto the live configuration as it would be tracked (when
`feedback.anchor_correction` is on, the default), and dropped before clustering
if it crosses, at any frame, what the sampling was steered toward: the learned
limits (path and speed margins, all of them, rotation limits included on the
frames where guidance switches them off) for learned steering, otherwise the steering
bounds. The check uses the exact anatomical features the planner and the
evaluation score with, not the steering cost's approximation, and the log
reports how many samples stayed inside. If fewer than `n_clusters` do (e.g. the
arm already starts past a limit), the `n_clusters` least-violating samples are
kept so the menu keeps its size. Samples are judged at magnitude 1. Unsteered
sampling is never pruned.

In the interactive picker, each cluster panel has a **magnitude** slider
(range 0.0–2.0) that scales that trajectory's motion up or down while
preserving the direction of motion at every timestep (`scale` in joint-angle
space about the start pose: `1.0` = unchanged, `0.0` = hold start). `feedback.uq.scale`
sets the slider's initial value and is used directly as the scale in headless
runs. Select a panel and click **Refine selected** to cluster only that
panel's raw trajectories into `feedback.uq.n_clusters` child options; refinement can be
repeated recursively. When a selected option has fewer trajectories than
`feedback.uq.n_clusters`, each trajectory becomes its own child option. **Back** restores
the parent options and selection, and **Confirm** accepts the selected mean at
the current depth.

Run with an interactive cluster picker:
```bash
uv run python src/uncertain_feedback/planners/run.py \
  --mpc-config src/uncertain_feedback/planners/mpc/configs/mpc_mdm_uq.yaml \
  --model-path "src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/save/my_finetuned_final/model000750500.pt" \
  --text "raise my left arm" \
  --save out.mp4 \
  --live
```

For headless runs, set `feedback.uq.auto_cluster` in the YAML (and optionally
`feedback.uq.scale` to apply a fixed magnitude without the GUI):
```yaml
feedback:
  uq:
    diffusion_samples: 128
    n_clusters: 3
    auto_cluster: 0
    scale: 1.0
```

### Cartesian MPC With MDM/UQ
With both `feedback:` and `cartesian:` sections the planner first follows the
selected/generated MDM arm trajectory, then switches to Cartesian wrist goals.

Save as `src/uncertain_feedback/planners/mpc/configs/mdm.yaml`:
```yaml
steps: 750
horizon: 10
n_mpc_samples: 512
max_angle_delta: 0.0025
pose: "src/uncertain_feedback/motion_generators/mdm/demo_pose.pt"

feedback:
  trajectory_fraction: 1.0
  uq:
    diffusion_samples: 200
    n_clusters: 5
    auto_cluster: null

cartesian:
  goals:
    - [0.3, 0.5, 0.0]
  threshold: 0.05
```

Run:
```bash
uv run python src/uncertain_feedback/planners/run.py \
  --mpc-config src/uncertain_feedback/planners/mpc/configs/mdm.yaml \
  --model-path "src/uncertain_feedback/motion_generators/mdm/motion-diffusion-model/save/my_finetuned_final/model000750500.pt" \
  --text "raise my left arm" \
  --mdm-frames 100 \
  --save out.mp4 \
  --live
```

### Steering the sampler from the config (`feedback.uq.steering.bounds`)

Steering compiles only the bounds stated under `steering:`; the persona's
hidden bounds are never used, so without them sampling is unsteered. The
sampler is pulled toward the configured cost while the person being moved is
still whoever `user:` says:

```yaml
feedback:
  uq:
    steering:
      mode: "cg"
      guidance_weight: 1.0e5
      bounds:
        - feature: shoulder_elevation
          bound_type: lower_bound
          low: 1.05
```

Each entry is a `HiddenBound` (`feature`, `bound_type`, `low`/`high`), compiled
by the same `torch_features.build_user_bound_cost` path as learned bounds, so
the same feature support applies (`shoulder_elevation`, `elbow_flexion`; joint boxes
are structurally unscorable from positions and are dropped). The compiled cost
is the squared hinge `clip(low - feature, 0, None) ** 2` averaged over the
unpinned frames — for a single bound that is a summed hinge up to the frame
count, which `cg` absorbs into `guidance_weight`.

`evaluation/conf/mpc_demo_low2_across_steered.yaml` is a worked example: the
same scenario as `mpc_demo_low2_across.yaml` with a ~60 deg shoulder-elevation
floor. It lifts the mean end elevation across the six candidates from 42.0 to
56.7 deg and cuts the mean steering cost from 11.5 to 4.6.

### Rendering an executed trajectory as an SMPL mesh

Every feedback-configured run writes `executed_trajectory.npy` (shape `(T, 7)`)
to `<llm_cost.artifact_dir>/<timestamp>/trajectory_00/`. Turn one into a mesh
video — the same fitted SMPL body the demo runner draws, front and side view
side by side:

```bash
uv run python src/uncertain_feedback/utils/mesh_video.py \
  outputs/<run>/<timestamp>/trajectory_00/executed_trajectory.npy \
  outputs/<run>/mesh.mp4 \
  --fps 20 --resolution 720
```

`--views front side` selects the panels, `--pose` overrides the HML263 body pose
supplying the torso (default `consts.MDM_START_POSE_PATH`, matching the runner).
Rendering is offscreen through EGL, so it needs no display but does need a GPU.

To show the correction itself — the sentence on screen, every cluster the user
was offered fanning out from the arm's pose at the trigger, then the run
continuing in the chosen cluster's colour — add the round's candidate means:

```bash
uv run python src/uncertain_feedback/utils/mesh_video.py \
  outputs/<run>/<timestamp>/trajectory_00/executed_trajectory.npy \
  outputs/<run>/correction.mp4 \
  --cluster-means outputs/<run>/<timestamp>/trajectory_00/round_00/cluster_means.npz \
  --trigger-step 8 --caption "raise my arm a bit higher" \
  --hide-clusters 0 1 --hold-seconds 2 --goal -0.18 0.12 0.22
```

`--hide-clusters` drops candidates from the drawing without recolouring the
rest (each label keeps its palette slot). `--hold-seconds` lingers on the two
beats worth reading — the frame the feedback lands on, and the last frame the
candidates are up — by duplicating those frames in the output; the body's arm
takes the chosen colour on the frame *after* the trigger, so that first pause
reads as the sentence landing rather than as the pick already made. `--goal`
marks the Cartesian wrist goal with a charcoal sphere, taking it in the same
spine3-relative frame as the config's `cartesian.goals`.

`cluster_means.npz` is written next to `correction.npy` on every UQ round: one
`cluster_<label>` array per candidate (anchored to the arm pose at the trigger,
the way `feedback.anchor_correction` anchors the chosen one) plus
`chosen_label`. Read `trigger_step` from `trajectory_summary.json`. The chosen
cluster is drawn as the body's own arm tinted its colour rather than as a
seventh ghost: the executed motion *is* that mean being tracked, and a second
mesh on the same arm z-fights. For side-by-side clips, `render_layers(...,
bounds=...)` takes a shared camera box so a bigger motion reads as bigger.

### Cartesian MPC Without MDM or UQ
A config whose only module section is `cartesian:` is direct Cartesian
wrist-goal MPC. This path does not generate motion or run clustering. If you
set an HML `pose:`, the runner decodes that pose once to initialize the arm,
collar, spine, and background body.

Save as `src/uncertain_feedback/planners/mpc/configs/plain.yaml`:
```yaml
steps: 750
horizon: 10
n_mpc_samples: 512
max_angle_delta: 0.0025
pose: "src/uncertain_feedback/motion_generators/mdm/demo_pose.pt"

cartesian:
  goals:
    - [0.3, 0.5, 0.1]
  threshold: 0.05
```

Run:
```bash
uv run python src/uncertain_feedback/planners/run.py \
  --mpc-config src/uncertain_feedback/planners/mpc/configs/plain.yaml \
  --live
```

### Optional Elbow-Height Cost
Any MPC YAML can include an `elbow_height` cost. Heights are spine3-relative Y
coordinates in metres. The cost is zero inside `[min, max]`, penalizes violations
across the predicted rollout, and adds a progress penalty if the elbow starts
outside the range and moves farther out.

```yaml
costs:
  elbow_height:
    min: 0.10
    max: 0.45
    weight: 100.0
    progress_weight: 100.0  # optional; defaults to weight

  elbow_flexion_angle:
    min: 0.40
    max: 1.80
    weight: 50.0

  shoulder_abduction_angle:
    min: 0.10
    max: 1.20
    weight: 50.0
```

When MDM is enabled, set `preference_learning: false` to keep the configured
preference bounds fixed after generated trajectories. Angle costs are in
radians; `elbow_flexion_angle` uses the scalar anatomical elbow hinge angle,
and `shoulder_abduction_angle` uses the signed sideways upper-arm angle (the
`shoulder_abduction_adduction` feature: positive out to the side, negative across the
body).

`--arm` can override the starting arm state with a `(3, 3)` `.npy` file for
`[left_shoulder, left_elbow, left_wrist]`. This input is converted once to the internal
7-DOF planner state; arbitrary off-hinge elbow rotation is anatomically decoded
into shoulder rotation plus a scalar elbow-flexion angle while preserving arm
joint positions.



### `feedback.anchor_correction` — the frame-0 seam

A generator returns the pinned prefix's last frame as frame 0 and its first *free*
frame as frame 1, so any pull the model has toward its training prior's start pose
lands as a one-frame teleport between them — measured at 0.114 m on the deployed
`correction_demo1` checkpoint, against a ~0.005 m normal step. `anchor_correction`
(default **true**) drops frame 0 and shifts the rest so the correction begins at the
arm's current configuration (`anchor_q_trajectory`, applied in
planner `q` space so the elbow hinge stays parameterised). Per-frame displacements —
the demonstrated shape — are untouched; the seam cannot exist, since frame 0 *is*
the current configuration. The trajectory is one frame shorter. Set it false to
track the raw sample, which is what you want when measuring how big the seam is.

This also cleans up `feedback.uq.scale`: `scale_trajectory` anchors at frame 0 and
scales every offset from it, so with the raw sample the Magnitude slider scales the
teleport along with the motion (`scale: 0.5` halves the seam as a side effect).
Anchored, it scales only real motion.

Applied in all three correction paths: `Mpc.query_mdm_with_uncertainty` (the planner's UQ
route), `run.py`'s single-sample route, and the demo runner, which builds and pushes its own
corrections — `demo_runner/session.py::_activate_cluster_level` anchors each cluster mean, so
the browser's feature plots, the oracle cluster scores, the Magnitude slider and the tracked
trajectory all see the anchored version. The evaluation harness's MDM grounder (`evaluation/approaches/grounders/mdm.py`)
anchors the menu before the simulated user chooses and scales the anchored pick, so the
persona judges each option exactly as it is tracked.

## Cost-generation backends

### Generated limits: the margin contract

Generated code defines constraints, not costs. It returns margins: `(N, T)` tensors over
the feature series, in physical units, positive where a limit is violated. Path limits go
in `path_margins(features, params)` (pose features, radians) and speed limits in
`speed_margins(features, params)` (pose and speed features; rad/s or m/s); each returns
`{name: margin}`. The code never writes a weight or a penalty; the system does:

- **In the planner a limit is hard.** The cost is `llm_cost.limit_weight` (default 1000)
  times the worst step's excess, linear, summed over margins: not squared, not averaged
  over time. A path limit is charged only beyond the excess the arm already has at its
  current state, so starting past a limit does not make every plan infeasible; the arm
  must go no further past it. A small extra cost, `llm_cost.pullback_weight` (default 10)
  times the path excess averaged over the rollout, brings such an arm back inside.
  `llm_cost.enforcement: soft` (default `hard`) swaps both for the soft form steering
  uses, each margin's squared excess averaged over the rollout at unit weight, for
  comparing hard against soft enforcement.
- **A chosen correction is played back as chosen**, exempt from learned limits.
- **The motion generator is steered by a smooth form** with a gradient, the squared excess
  averaged over time, of fixed scale: `feedback.uq.steering.guidance_weight` (default 1e5)
  weighs path limits (rad²) and `feedback.uq.steering.speed_guidance_weight` (default 1e4,
  tuned 2026-11-19; 1e3 before) speed limits ((rad/s)², (m/s)²), from the first step
  after the pinned prefix.
- **Admission is ordering only** (`rank_candidate_cost`, `require_admission`), in physical
  units, over exactly three kinds of motion: the chosen correction, the interrupted
  original plan, and the candidates the person explicitly rejected. The chosen correction's
  worst-step excess must be strictly smaller than each of the others'. Limits are not
  rejected because the chosen correction itself exceeds them. Path limits are scored on
  arclength-resampled paths, speed limits frame for frame. The goal-reach rollout check is
  separate and unchanged.
- **The target is what the person saw**: executed history plus the chosen correction. The
  comfort-only continuation to the goal is no longer appended to it.
- **Accepted versus preferred.** Motion executed without complaint is accepted and must
  stay inside every limit; a chosen correction was only preferred to what it replaced.
  Consolidation may therefore end with a limit stricter than an earlier chosen correction,
  as long as that correction still beats the plan it replaced; `CombineCostGenerator`
  verifies both on every round and fails otherwise (the stacked costs then stay).
- **After a complaint the history is cut a fixed `corrections.history_cut` steps back**
  (default 10): feedback is taken to be given there, the motion up to there accepted, the
  rest discarded. Nothing about the person's hidden limit is read. On 163 complaints in
  saved episodes the last frame inside the hidden limit was 1 to 5 steps back (median 1),
  so 10 steps covers all of them.

The prompts (`runtime_api.txt`, `output_contract.txt`, `stages/*.txt`) ask for this
contract, list the speed features with units and signs, and allow speed features only
when the instruction is about speed; positions stay disallowed.

`llm_cost.backend` selects how the cost is generated:

Unless overridden by `llm_cost.model` or `OPENAI_MODEL`, LLM cost generation uses
`gpt-6-luna` with `high` reasoning effort. Reasoning effort follows the model
(`gpt-6-luna` → `high`, `gpt-5.6-sol` → `low`); any other model is sent without
one. Every shipped config, `mdm_llm_transfer.yaml` included, now uses `gpt-6-luna`;
`gpt-5.6-sol` is not used for now.

**Claude on a subscription instead of OpenAI and Codex.** Log the `claude` CLI in once
(`claude`, then `/login`), then set either or both of:

```yaml
llm_cost:
  model: claude-opus-5-5   # any claude* name: single-prompt calls go through `claude -p`
  agent_cmd: "claude -p --dangerously-skip-permissions --model claude-opus-5-5 --effort high"
```

A `claude*` `llm_cost.model` runs on `llm/claude_model.py` (`make_model` in
`llm/factory.py` picks it), billed to the plan the CLI is logged into, for the `llm`,
`turns` and `direct` backends, the `llm_keypoint`/`llm_trajectory`/`bridge` grounders and
the `visual` verbalizer. Each call is `claude -p` with no tools under `--safe-mode`, from an
empty temporary directory, so the repo's CLAUDE.md and your memory never reach the prompt.
The CLI takes no temperature or token limit; `turns` folds its conversation into one
message per call. Reasoning effort goes to `--effort`: the grounders send `high`, and so does the cost
generator for `claude-opus-5-5`; for any other Claude model it sends none, so the CLI's
default applies.

An `agent_cmd` that starts with `claude` runs the `agent` backend and the combiner on Claude
Code in the same sandbox as codex (below). Only the login (`claudeAiOauth` from
`~/.claude/.credentials.json`) is copied into a fresh `CLAUDE_CONFIG_DIR`, so no settings,
CLAUDE.md, memory or MCP servers come along; name the model in the command. A login the
agent refreshed is written back to the host. Web search and fetch are disallowed except for
the combiner, which searches the literature.

- `llm` — three focused LLM calls, run once: **interpret** (instruction + contrast
  images + compact summary, including rollout-labeled chosen-vs-marked-wrong terminal
  joint-feature comparisons when the person explicitly rejects UQ alternatives →
  plain-language preference),
  **ground** (preference + full
  numeric summaries → concrete features and bounds — a bound is a constant threshold by
  default, or pose-dependent, its threshold sliding with a second feature via anchor
  points, only when the feedback ties one joint's range to another's position), **author**
  (spec + runtime API /
  output contract → cost JSON). Each stage's prompt and raw response are saved as
  `<stage>_prompt.txt` / `<stage>_response.txt`, with a readable aggregate in
  `stage_log.md`. Every successful backend also writes `rationale.json`, which links
  the instruction, interpretation and modality-specific evidence, grounded numeric
  terms and their sources, final explanations, and the winning cost's empirical
  chosen/original/marked-wrong trajectory ranking when comparison trajectories exist.
- `turns` — a multi-turn conversation that rolls out each candidate, scores it, and feeds
  the score plus rendered comparisons back to refine the grounding and authoring while
  keeping the initial interpretation fixed.
- `direct` — one call with the same inputs (instruction, images, full summaries) and no
  stages: the prompt (`stages/direct.txt` + runtime API) lists the bound shapes a cost
  can take and asks for the cost JSON directly. Saves `direct_prompt.txt` /
  `direct_response.txt`; ranking and validation are the same as `llm`.
- `agent` — delegates the same staged method and optional rollout iteration to the
  external `codex` CLI. The agent is required to write `stage_log.md` with its Stage 1,
  Stage 2, and Stage 3 responses; that log is also appended to `codex.log`. Each run is
  wrapped in a fail-closed Bubblewrap filesystem namespace. It can read only its staged
  task inputs, a minimal rollout runtime, and the running Python environment
  (`sys.prefix`); the real repository, simulator personas, and previous artifact runs
  are not mounted. Where bwrap cannot create its namespaces (Ubuntu's
  `kernel.apparmor_restrict_unprivileged_userns`, e.g. bhattacharjee-compute-02) the
  run is confined by a Landlock allowlist instead (`cost_generation/landlock.py`): the
  same directories stay reachable, now at their real paths (the task's `/tmp/workspace`
  etc. are rewritten), and `/proc` does not, so other processes stay hidden too. Linux
  hosts using this backend must provide a working `bwrap` or a Landlock kernel (5.13+).
  The combiner (below) runs this way too. The sandbox ignores `~/.codex/config.toml`, so
  `llm_cost.agent_cmd` must name the model (`-m`, `-c model_reasoning_effort=...`), or
  codex falls back to its default at no reasoning; the evaluation's care-task stack
  (`evaluation/conf/mpc_task_learning.yaml`) pins `gpt-6-sol` at high effort, which the
  ChatGPT login accepts from codex 0.163.0 on. Staged `state.pkl`
  files contain only the operational MPC fields needed to reproduce a rollout
  (planner, goal, sampling/step settings, thresholds, and seed), never the full run
  config or its `user`/`persona_goals` metadata. Legacy round states are sanitized
  while being staged for combination.

Every generated LLM-cost artifact directory also includes
`reference_with_correction.mp4`, a video of the target reference trajectory that
contains the correction (`full_correction_traj` when available, otherwise the
MDM correction segment).

### Visual cost feedback (turns / agent)

When `llm_cost.use_images: true`, the iterating backends refine the cost against
**two rendered comparisons** — a spatial rollout-vs-correction overlay (red "cost
rollout" vs green "target correction") and a joint-angle-over-time graph plotting
the same two trajectories' arm joint angles (green target vs red rollout) so the
model sees the shape of the movement, not just endpoints — not just the scalar L2
score, which is still kept for selection and ranking:

- `turns`: each turn renders `turn_<i>/comparison.png` and `turn_<i>/angles.png`
  and feeds both (plus the score) back to the model via the multi-turn
  conversation. With `--save-video`, each turn also saves `turn_<i>/rollout.npy`
  and `turn_<i>/rollout.mp4`.
- `agent`: codex receives the initial context overlay image paths as text in
  `TASK.md`, is instructed to load those local files itself, and writes
  `ITERATION_LOG.md` describing what it saw in each image, why each cost
  revision was made, and whether it stopped because the movement matched well
  enough or because it determined the available cost API could not make it match. It also gets a pickled `state.pkl` and a render script it
  runs itself (writing both `comparison.png` and `angles.png`) to inspect its
  rollout and iterate. The wrapper appends
  `ITERATION_LOG.md` into `codex.log` when the run finishes. The script can
  also be run standalone to re-render any candidate:

  ```bash
  uv run python src/uncertain_feedback/evaluation_mechanism/render_cost_comparison.py \
    --state <run_dir>/agent/state.pkl \
    --response <run_dir>/agent/response.json \
    --out comparison.png \
    --angles-out angles.png \
    --archive-dir candidates \
    --save-video
  ```

  It loads the pickled `EvalState`, rolls the goal-seeking MPC with the candidate
  cost, prints the L2 score, and writes the overlay PNG (plus the joint-angle
  graph when `--angles-out` is given). With `--archive-dir`, each invocation
  creates `candidate_<i>/` containing `response.json`, `cost.py`, `score.json`,
  `comparison.png`, `angles.png`, and, with `--save-video`, `rollout.npy` plus
  `rollout.mp4`.

With `use_images: false` both backends fall back to score-only text feedback.

### Accepted-pose evidence from the executed-trajectory corpus

Every backend also grounds itself in an **executed-trajectory corpus**. A
session's `trajectory_corpus/` holds one entry per goal — the goal's full executed
rollout as canonical `(T, 7)` q states (`traj_<i>.npy`) plus a per-frame
joint-feature `traj_<i>_features.csv`
— recorded in `manifest.json`. Each manifest entry carries `goal`, `n_frames`,
`trigger_step`/`trigger_violation` (`null` when the goal never triggered a
correction), `feedback_text`, and `comfortable_until` (the trigger step, or
`n_frames` if none): frames `[0, comfortable_until)` were executed without a
discomfort report. Every generated-cost backend uses this corpus to keep previously
accepted poses unpenalized, so goals that never trigger a correction still contribute
negative evidence. The `llm` and `turns` backends receive numeric per-entry feature
ranges; after authoring, all backends are checked directly on every accepted pose and
the limits are rejected if any accepted pose is past a path limit. Before an agent run, the relevant
trajectory and feature files are copied into its task workspace and the oracle-derived
`feedback_text` and `trigger_violation` fields are removed from the staged manifest.
The original manifest remains unchanged for the demo UI and session history; only
explicit round instructions enter the agent prompt.

## Method-level evaluation

**Archived 2026-09-06 for a blank slate.** The previous description of the
`evaluation/` harness (benchmarks x approaches x metrics, the named approach
compositions, and the output layout) is at
`/share/bhattacharjee/eric_data/repo_doc_archive/extracted_sections/readme_method_level_evaluation.md`.
The code under `evaluation/` is unchanged; document the new protocol here once
it is decided.

### Interaction metrics

`benchmarks/episode.py`'s `run_episode` returns one `Interaction` per goal
(`benchmarks/structs.py`): the task, approach and persona, the oracle path and initial
rollout, and every `FeedbackRound` with its trigger pose, nominal plan, hidden intent,
utterance, candidate menu and chosen correction, the persona's judgement of the menu, the
learning outcome, the executed correction and the continuation with its re-trigger step.
Every metric function takes that object. `evaluation/metrics/cost_learning/rows.py`
flattens it: `round_rows` gives one record per feedback round (`resolved` = no
re-trigger and no rejected stall proposal), `goal_row` one per goal
(`result`, `resolved`, `reached`, `rounds_used`, `approvals`, `user_turns`,
`proposal_approved`, `violation_count`, executed mean/max violation, `motion_steps`,
`robot_seconds`; a goal that hit the round cap keeps the cap as its count), `episode_summary`
the episode record. `violation_count` is how many times the arm went past the persona's
limits by the trigger threshold (`Interaction.trigger_threshold`): planned motion stops at its
first crossing for feedback, so the motion before feedback and each round's continuation
cross at most once (a turned-down stall proposal is not a crossing), while a correction runs
whole and each separate crossing inside it counts. `motion_steps` is the frames
the arm moved through for the goal, its time to complete it when `reached`; `robot_seconds`
is the wall-clock time the robot spent planning, grounding and learning (the oracle and the
persona's verbalization are not counted; per round it is `plan_seconds`, `ground_seconds`
and `learn_seconds`). `success.py`
takes a list of interactions, pooled across episodes and runs. The primary metric is
**success at k** (`success_at_k`): the fraction of goals resolved within `k` user turns,
where a turn is a feedback round or an approved stall proposal (`user_turns`; a rejection is
answered by the next round's correction, so it is already a round). `analyze_results.py`
runs `k` to the larger of `max_rounds` and the most turns any goal took, since approvals
can take a goal past `max_rounds`. `k = 0` is the zero-shot case, the goal completed with no feedback,
which is what a cost learned on an earlier goal buys on a later one; a capped or stalled goal
never counts at any `k`, so failures need no sentinel value. The resolve rate is success at
the cap and the zero-shot rate success at `k = 0`; group with `by=("approach", "goal_index")`
for the transfer view. `goal_table` gives the raw goal rows, whose `result` column separates
`capped` from `goal_not_reached`, the signature of an over-conservative learned cost.
A goal resolved by following an approved stall proposal (see *Goal stalls*) counts as
resolved, at the cost of that turn; filter on `proposal_approved` to see how much of a curve
that is. Pickles from before approvals were counted read back with one approval when
`proposal_approved` was set (those episodes ended at their first approval).

Each episode pickles its interactions to `interactions.pkl`, and

```bash
uv run python evaluation/analyze_results.py outputs/ multirun/ --out analysis/
```

pools every one under the roots and writes `all_goals.csv`, `all_rounds.csv`,
`summary.csv` (per approach: mean success, user turns, violation count, executed mean
violation and robot seconds, and mean `motion_steps` over the goals reached),
`goal_results.csv` (result breakdown per approach; goals finished by an approved stall
proposal get their own `<result>_via_proposal` columns), `success_at_k.csv` / `.png` (one line per
approach), and, when the runs have goal sequences, `success_at_k_by_goal.csv` and
`success_by_goal.png` (zero-shot and within-cap success by goal index), plus the per-event
grounding and violation plots.

### Running the cost-learning benchmark

`evaluation/run_experiment.py` plays one (approach, benchmark, seed) through hydra:

```bash
uv run python evaluation/run_experiment.py -m seed=0 \
    approach=oracle_no_learning,oracle_language,nominal_language,mdm_language \
    benchmark=cost_learning \
    mpc_config=src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml \
    hydra.sweep.dir=outputs/cost_learning/seed0
uv run python evaluation/analyze_results.py outputs/cost_learning --out outputs/cost_learning/analysis
```

Stall proposals are on by default (`goal_stall`, see *Goal stalls*): a rollout that stalls
short of the goal offers the persona a path with the blocking learned costs left out. Add
`goal_stall=false` to compare against runs from before 2026-10-06.

The four arms share the `language_only` cost generator (the LLM is anchored on the
utterance and nominal plan, never on the executed correction; since 2026-09-11 the
generator runs its language-only prompt variants, `stages/interpret_language.txt` and
`stages/ground_language.txt`, which frame the nominal plan as the INTERRUPTED plan the
person corrected away from, put the recent comfortable history in the correction slot,
and require the generated cost to score the interrupted plan strictly above that history;
before that the nominal plan filled the chosen-correction slot and the must-rank rule
forced costs that rewarded the violating plan) and differ in the grounder,
i.e. in which correction is executed each round before replanning with the learned cost:
`oracle_language` executes the persona's own oracle window (`grounder/oracle.yaml`,
`OracleGrounder`: the hidden-cost oracle path from the intent's join index, shifted onto the
trigger pose; `Approach.begin_goal` hands it the goal's oracle path), `mdm_language` the
MDM-grounded cluster the persona picks, `nominal_language` nothing (`NominalGrounder`: the
persona judges the nominal plan, but the arm holds at the stop pose instead of replaying the
motion it was stopped from, so the next motion is the replan under the new cost; before
2026-10-16 the nominal plan was replayed whole), and `oracle_no_learning` is the floor: the oracle correction each round, no
cost learning. `benchmark/cost_learning.yaml` is the six personas with curated goals in
`mdm_llm_transfer.yaml`, everyday feedback, one goal each, five rounds. Every arm plans on
the person the config describes (`Human(pose=cfg.pose, arm=cfg.arm)`), and MDM is loaded
only for the arms that ground with it. Feedback
rounds are given a fixed `corrections.history_cut` steps (default 10) before the trigger:
the motion up to there is the accepted history and the rest is discarded. The cut reads
nothing of the persona's hidden limit; on saved episodes the last frame inside the limit
lay 1 to 5 steps before the complaint, so the feedback pose is inside it. A trigger in a
segment's first `history_cut` steps cuts back to that segment's first frame. The verbalizer's feature dead band
(`FEATURE_DEAD_BAND` in `simulated_users/verbalizers.py`) is 0.05 rad. A persona that
complains always says something: when no feature delta clears the dead band (the plan rides
just past a limit and differs from the persona's route by only a few degrees), the largest
delta is named. Episodes used to end there as `no_feedback_content`.

Each run dir holds `task_NN_<persona>_<verbalizer>/` episode directories with
`interactions.pkl`, `episode_summary.json`, `executed.npy`, per goal `goal_NN/oracle_path.npy`
and `initial_rollout.npy`, and per round `goal_NN/round_NN/trajectories.npz`: `q_feedback`,
`nominal_plan`, `correction_q`, `continuation` (canonical q), `correction` and every
`candidate_<label>` (left-arm axis-angles), and for the MDM grounder the raw diffusion draws
`samples` (float32, SMPL joint positions or arm axis-angles, whichever was clustered) with
their `sample_labels`, so a round can be re-scored later without regenerating. `goals.csv`
at the run root is the goal table for a quick look.

Each episode also writes `learned_state.json` (`Approach.save`): the cost learner's rounds
(retired ones included, with the code, params and the round's `state.pkl` each cost is
recompiled against), the consolidated cost, which round's context it runs in, its bound
terms and the rounds still stacked on it, and the grounder's conversation history (the LLM
grounders'). Consolidating approaches (`cost_gen: consolidate`: `full`, `no_steering`,
`full_hidden_limit_steering`) learn like `immediate` within an episode, each accepted round's
cost stacked onto the consolidated one, and consolidate once when the episode ends,
before saving (`Approach.consolidate`): one Codex combination over every round into
`<episode>/combine/`, or none when a single round was learned. The combining agent has live
web search (`-c web_search=live`) and is told to consult the biomechanics and clinical
literature for hypotheses and write any differentiable function of the five features that
every round supports; it lists its sources under `## Literature consulted` in
`combine/stage_log.md`. If it fails, the stacked
costs stay in the saved state. Runs from before 2026-10-16 07:00 combined after every
round instead (and before that day's Landlock fix, the combination never ran on
bhattacharjee-compute-02). Its paths are relative to the file, so
a run dir can move as long as the runs it resumed from move with it. To carry a run on,
rerun the same approach, benchmark and tasks with `resume_from=<that run dir>`: each episode
first loads `<resume_from>/task_NN_<persona>_<verbalizer>/learned_state.json`
(`Approach.load`, after `reset`) and fails if it is missing, then plays its goals with what
was learned there. Its own `learned_state.json` then holds both runs' rounds and names the
file it resumed from in `resumed_from`. Only the learning carries over; the arm starts the
task's goals afresh.

**On procedurally generated scenarios.** `benchmark/procedural.yaml`
(`ScenarioBenchmark`, `evaluation/benchmarks/scenarios.py`) replaces the persona list with a
scenario directory written by `generate_scenarios.py` (see *Generate informative correction
scenarios*): every accepted case supplies its own start pose (`naive[0]`), goal and, for
`--sampled-bounds` sets, the synthetic user serialized in `selection.json`, rebuilt by
`user_from_dict`; fixed-persona sets resolve the persona by name. `scenario_dir` points at
the set, `recommended_only: true` keeps only the cases the audit's `visual_review` marked
recommended. Pair it with `evaluation/conf/mpc_procedural.yaml`, which is the transfer
config's feedback/uq/llm_cost stack at the sampler's pacing (`max_angle_delta` 0.0025,
`simulated_user.nominal_steps` 40 = the 40-frame correction window the cases were selected
on); every arm plans on the pose file's body, the one the scenarios were generated with, so
each case's stored trigger is reproduced.

```bash
uv run python evaluation/run_experiment.py -m seed=0 \
    approach=oracle_no_learning,oracle_language,nominal_language,mdm_language \
    benchmark=procedural \
    mpc_config=evaluation/conf/mpc_procedural.yaml \
    hydra.sweep.dir=outputs/cost_learning/procedural_s23_seed0
uv run python evaluation/analyze_results.py outputs/cost_learning/procedural_s23_seed0 \
    --out outputs/cost_learning/analysis_procedural_s23_seed0
```

**On task configs (goal regions).** Goals travel through the harness as `GoalRegion`s, so
a care-task config's region goal (`bathing.yaml`'s feature bounds, `transfer.yaml`'s forearm
box, the dressing boxes) is evaluated as the region, not its centre point. A benchmark with
no explicit `goals` and no `persona_goals` entry for the persona takes the config's
`cartesian.goals`:

```bash
uv run python evaluation/run_experiment.py approach=oracle_no_learning \
    benchmark=personas_core 'benchmark.personas=[brachial_plexus_mechanosensitivity]' \
    mpc_config=evaluation/conf/care_tasks/bathing.yaml
```

Pick personas whose hidden bounds leave the region reachable: `painful_arc` avoids
60–120° elevation and `adhesive_capsulitis` caps elevation, so their oracles never reach
bathing's ≥75° elevation. The planner presets carry no learning sections (`run.py` loads
MDM whenever a config has `feedback:`), so the harness runs care tasks from
`evaluation/conf/care_tasks/<task>.yaml` — `bathing`, `transfer`, `dressing_first_sleeve`,
`dressing_second_sleeve`, `pressure_sore_relief` — each a `base:` pair of
`evaluation/conf/mpc_task_learning.yaml` (`mpc_procedural.yaml`'s `feedback:`/`uq:`,
`corrections:`, `simulated_user:` and `llm_cost:` sections) and the planner preset, which
keeps the goal, pose and costs. Every approach runs on them.

From the config's single start pose most personas either never violate or can never
reach the region. `evaluation/generate_task_starts.py` samples start poses per persona
instead (`sample_arm_q`, the config's clavicle) and keeps up to `--per-persona` of them
for which the start is comfortable, the base-cost rollout to the config's first goal
triggers feedback (`first_violation_step` at `corrections.trigger_threshold`, stopping
at a goal stall as `run_episode` does), and the oracle (base + hidden cost) still
reaches the goal. A start must also cost nothing under the task's base costs
(`infeasible_start` otherwise: a config's hand-authored `costs:` or the joint box already
penalize it), and a
start-relative goal is anchored on each start. Every attempt and its rejection reason
(`uncomfortable_start`, `infeasible_start`, `no_violation`, `oracle_did_not_reach`) goes
to `<out-dir>/starts.json`;
`--personas` defaults to every persona with hidden bounds.
`benchmark=task_starts` (`TaskStartsBenchmark`) makes one task per kept start; run it
with the same `mpc_config`, since each task pursues that config's first goal:

```bash
uv run python evaluation/generate_task_starts.py \
    --mpc-config evaluation/conf/care_tasks/bathing.yaml \
    --out-dir outputs/task_starts/bathing/personas --per-persona 5 --max-attempts 50
uv run python evaluation/run_experiment.py approach=full benchmark=task_starts \
    benchmark.starts_dir=outputs/task_starts/bathing/personas \
    mpc_config=evaluation/conf/care_tasks/bathing.yaml
```

`--sampled-bounds N` replaces the personas with N generated users (`sampled_000`, ...;
alternating constant and coupled bounds, `sample_bound` as in `generate_scenarios.py`),
one start each. The bound is placed so the base-cost rollout's first 8+ frames are
comfortable and it then crosses by at least 0.15 rad within 40 frames or before it ends
(`no_separating_bound` when no such bound exists). Unlike `generate_scenarios.py`, the
rollout's end pose is not required to be comfortable: on a monotone approach to a region
it is the most extreme pose, which rules out nearly every bound, and the oracle test
already proves a comfortable pose in the region is reachable. The trigger and oracle
tests above then apply unchanged. The user is saved in its `starts.json` row, and
`benchmark=task_starts` hands it to the task, so the same run command works:

```bash
uv run python evaluation/generate_task_starts.py \
    --mpc-config evaluation/conf/care_tasks/bathing.yaml \
    --out-dir outputs/task_starts/bathing/sampled --sampled-bounds 8 --max-attempts 50
```

Episodes are independent, so spread them over processes with hydra's joblib launcher:
`tasks=0,1,...` sweeps the benchmark's task indices (each (approach, task) pair becomes
one job; an index the set lacks is skipped), and `benchmark.scenario_dir=<dir>` points a
batch at a freshly generated set. `analyze_results.py` pools every `interactions.pkl`
under its roots, so a partially finished sweep is scorable at any time.

```bash
uv run python evaluation/run_experiment.py -m hydra/launcher=joblib hydra.launcher.n_jobs=6 \
    seed=24 approach=oracle_no_learning,oracle_language,nominal_language,mdm_language \
    tasks=0,1,2,3,4,5,6,7 benchmark=procedural benchmark.scenario_dir=outputs/procedural_bounds_s24 \
    mpc_config=evaluation/conf/mpc_procedural.yaml \
    hydra.sweep.dir=outputs/cost_learning/procedural_batches/s24
```

**Who picks the correction.** By default the simulated user picks a candidate and its
size from the grounder's menu (`simulated_user.chooser`, `cost_to_go`). Among the
comfortable candidates (no hidden-bound violation at any frame), it keeps those whose
largest motion is what the user's sentence names (the joint, or the arm/elbow direction
words), going the way it says (failing any, those that at least move the named way;
failing any, all), and takes the one after which the goal is fewest planner steps away,
replanned under the persona's own limits (one oracle replan per such candidate, ~1 s
each). After each correction this user also replans the route their next sentence is
measured against from where the arm ended up. `sim_chooser=oracle_progress`, the default
before 2026-11-20, takes the comfortable candidate whose end lands nearest the oracle
correction's end along its path instead; both reject the same candidates, so a learner
sees the same negatives. `sim_chooser=robot_top` takes the choice away: the robot runs
the first candidate (the largest MDM cluster) at 1×, and the user's verdict on the menu
is still recorded.
`approach=llm_keypoint` (`LlmKeypointGrounder`: GPT proposes one elbow or wrist keypoint
and the plan is bent toward it) always runs its single edit as proposed, at 1×;
`approach=llm_keypoint_rescaled` (grounder `rescale: true`) lets the user shrink or grow
it over the magnitude grid instead, as the baseline did before 2026-10-16.
`approach=full` is the full method: MDM grounding, user picks, the consolidated learned
cost, and MDM steered by classifier guidance from that learned cost (`steering: learned`,
`approaches/steering/learned.py`). Steering runs the learned cost code itself: every
cost the planner is using (the consolidated cost and each round stacked since), evaluated on
joint features read off the diffusion sample instead of IK, so it penalizes exactly what
the planner penalizes. Generated costs are torch functions of those features for this
reason. A cost that reads shoulder rotation steers only while the elbow is bent at least
0.3 rad (`ROTATION_DEAD_ZONE`): the rotation is read off the forearm, which shows no twist
when the arm is straight.
The costs are recompiled at every grounding, so steering follows each round's learning
and a resumed run steers from its first round. With nothing learned it samples
unsteered; it never reads the persona's hidden limits. To measure steering alone, run
`approach=full approach/cost_gen=immediate`: the same learning as `mdm_chosen` (every
accepted round's cost stacked, no consolidation), steered from the stacked round costs
(any cost learner's `learned_terms()`); the name stays `full`, so it resumes `full`
runs.

**GPT-written corrections.** `approach=agent_waypoint` (`LlmTrajectoryGrounder`,
`grounder/llm_waypoint.yaml`) has GPT write 4 interpretations, each one elbow + wrist
waypoint the arm reaches in a straight line over 16 frames. `approach=agent_free_form`
(`output_space: free`, `grounder/llm_free_form.yaml`) leaves the form of each
interpretation to GPT: elbow/wrist positions or the five anatomical angles, and either
waypoints (at most 20, joined by straight lines in that space, with optional `times` and
`n_frames`, 16 frames by default) or every frame (at most 100). It has its own prompt
(`_FREE_FORM_SYSTEM_PROMPT`) and runs on `gpt-6-sol`; the other modes share the original
prompt and the config's `llm_cost.model`. Each round's `interpretations_NN.json` records
every interpretation's form (`forms`) and whether each LLM call parsed (`calls`; an
unparseable reply is retried once). When no interpretation converts, the persona judges
the nominal plan but the arm holds at the stop pose instead of replaying it.

`approach=full_hidden_limit_steering` steers from those hidden limits instead, a ceiling.

**What an LLM grounder remembers.** `LlmTrajectoryGrounder`'s `history` sets what its
prompt carries from earlier turns with the person: `utterances` (the default) is what
they said and the LLM's one-line replies, `none` is nothing, `transcript` is every earlier
turn in full, and `rounds` is the approach's cost-learning rounds.

*Pure LLM, no menu.* `approach=llm_single` (`grounder/llm_free_form_single.yaml`,
`n_interpretations: 1`, `output_space: free`, `history: none`) has GPT write the one motion
it judges most likely, in the form it picks (so it also sets how long the motion takes);
with `sim_chooser=robot_top` the robot executes it as written, so the person
neither picks nor resizes. `approach=llm_single_transcript` is the same with
`history: transcript`: under "Conversation history" the prompt repeats, for every earlier
turn, the scene the LLM was shown, what the person said, what the LLM wrote and that it
was executed. Nothing is learned and no instruction about the person's limits is added,
so it is the "LLM with its past interactions as context" baseline. In bound transfer each
approach plays the learning goal its own way and then probes the later goals:

```bash
uv run python evaluation/run_bound_transfer.py -m seed=0 \
    approach=llm_single,llm_single_transcript sim_chooser=robot_top \
    benchmark=bound_transfer \
    mpc_config=src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml \
    hydra.sweep.dir=outputs/bound_transfer/seed0_pure_llm
```

Up to `max_rounds` LLM calls on the learning goal and one per probe; add
`approach.grounder.model=<model>` to run both on a model other than `llm_cost.model`.

*The method's evidence in the prompt.* `grounder/llm_waypoint_history.yaml` is
`llm_waypoint` with `history: rounds`: before the scene, the prompt lists every round the
approach's cost learner has learned from (`grounders/history.py`), with what the cost
generator read (the instruction, its motion summaries with numbers rounded to three
decimals, and its images) and the executed motion, the interrupted plan, the picked
correction and the marked-wrong candidates as per-frame feature tables (10 rows each).
The limits the cost generator wrote, and its interpretation and grounding, are left out.
It needs a cost learner that keeps rounds; keep the `full` name so it can resume a `full`
run and ground from that run's rounds:

```bash
uv run python evaluation/run_bound_transfer.py -m seed=0 \
    approach=full approach/grounder=llm_waypoint,llm_waypoint_history approach/steering=none \
    approach.grounder.n_interpretations=6 \
    benchmark=bound_transfer \
    mpc_config=src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml \
    resume_from=outputs/bound_transfer/full_seed0 \
    hydra.sweep.dir=outputs/bound_transfer/seed0_llm
```

Both arms then probe the situations `full` probes, with as many candidates as its menu;
they differ only in the past interactions. Each probe is one LLM call per arm.

### Bound transfer: do later proposals respect the learned bound?

`evaluation/run_bound_transfer.py` asks whether the corrections an approach proposes on a
*later* goal respect a bound it learned on an earlier one. Per task the approach learns on the
persona's first goal, a full `run_episode` under `task_NN_.../learn`, and keeps what it learned.
Every later goal is then probed (`benchmarks/transfer.py`, `probe_menu`): the goal is rolled
with the base comfort costs only, so the feedback situation is the same for every approach and
exists even when the learned cost would have avoided it. The persona complains as in an episode
(`first_complaint`: a pose past its path limits or a speed it noticed over a speed limit,
whichever comes first), gives feedback `corrections.history_cut` steps before that, in the
task's verbalizer for a path complaint and `verbalize_speed` for a speed one, against an oracle
path planned with all its hidden limits, speed limits included; `feedback_situation` returns
this pre-grounding half (`FeedbackSituation`) for reuse. The approach proposes its menu there,
the persona chooses as in an episode round (the motion so far filling its speed window), and
each candidate is scored by the grounding `correction_violation` against the hidden bound
(`metrics/cost_learning/menu.py`, `menu_rows`, one record per candidate as proposed, before the
chooser's magnitude). Each probe starts where the persona's oracle execution of the previous
goal ended, so the test reaches do not depend on how well learning went. A grounder that keeps a
conversation starts every probe with the one its learning goal ended with, so no probe sees
another, and `sim_chooser` applies here as in `run_experiment.py`. A goal whose unlearned
plan draws no complaint yields no probe. `benchmark/bound_transfer.yaml` is the five personas with
transfer goals in `mdm_llm_transfer.yaml`, everyday feedback, five rounds on the learning goal.

```bash
uv run python evaluation/run_bound_transfer.py -m seed=0 \
    approach=no_learning,no_learning_cg \
    benchmark=bound_transfer \
    mpc_config=src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml \
    hydra.sweep.dir=outputs/bound_transfer/seed0
uv run python evaluation/analyze_results.py outputs/bound_transfer/seed0 \
    --out outputs/bound_transfer/analysis_seed0
```

#### Goal sequences for every persona by one rule

`evaluation/generate_goal_sequences.py` (logic in `evaluation/benchmarks/goal_sequences.py`)
picks each persona's first goal and `--later-goals` (4) later goals by one rule instead of by
hand. A candidate is the wrist position of a sampled arm pose (`sample_arm_q`, rounded to the
millimetre; the draws come from an rng keyed by `--seed` and the persona's name). It is kept only
if, for every seed in `--seeds` (the config loaded as `run_bound_transfer.py` loads it, goal
stalls on), the harness gets a probe there (`transfer.feedback_situation`: the unlearned plan
draws a complaint and the persona has something to say), the persona's oracle path reaches it
without a complaint, and it lies at least twice `cartesian.threshold` (10 cm) from the persona's
other goals. Each seed's chain starts at the config's start pose (goal 0 is checked from there)
and moves on to where that seed's oracle path for the previous goal ended, as `run_transfer`
does. A persona that does not fill its sequence within `--max-candidates` draws keeps what it
found (an empty entry when nothing, so the benchmark fails loudly) and is printed as INCOMPLETE.
`--workers` runs that many personas as parallel processes. The script writes a copy of
`--mpc-config` with the generated `persona_goals` and `feedback.uq.n_clusters: --n-clusters` (4)
to `--config-out`, and to `--manifest-out` the seed, candidates tried, rejection counts
(`no_probe`, `oracle_not_reached`, `oracle_complains`, `too_close`) and, per accepted goal and
seed, the trigger step, complaint kind (`path` or the speed feature) and utterance.
`benchmark=bound_transfer_personas` runs the eleven restricted personas on those goals
(`max_goals: 5`, everyday feedback, five rounds on the learning goal). Expect about an hour with
one core per persona; most path personas draw a complaint from the shared start pose on only
2–7% of sampled goals. The checked-in `mpc_transfer_personas.yaml` then had `llm_cost.model` and
`llm_cost.agent_cmd` set by hand to Claude Opus 5.5 (see "Claude on a subscription"); a
regeneration copies the base config's values back. Three personas in it have incomplete
sequences (`elbow_contracture`, `brachial_plexus_mechanosensitivity`,
`biceps_long_head_contracture`; see the manifest), so until they are filled pass the other
eight as `'benchmark.personas=[...]'`.

```bash
OMP_NUM_THREADS=1 uv run python evaluation/generate_goal_sequences.py \
    --workers 11 --max-candidates 600 \
    --config-out evaluation/conf/mpc_transfer_personas.yaml \
    --manifest-out evaluation/conf/mpc_transfer_personas_manifest.json
uv run python evaluation/run_bound_transfer.py -m seed=0 \
    approach=full benchmark=bound_transfer_personas \
    mpc_config=evaluation/conf/mpc_transfer_personas.yaml \
    hydra.sweep.dir=outputs/bound_transfer_personas/seed0
```

`--judge-workers N` judges N candidates of one persona at once in a process pool (the first
accepted in draw order wins, so the result matches N=1). For a combined persona
(`COMBINED_COMPONENTS` in `simulated_users/personas.py`: two single-condition personas' limits,
unchanged) a goal also needs each condition alone to complain about the unlearned plan: the whole
rollout on the first goal, the `feedback.frames` steps after the feedback pose on later goals
(rejection `not_every_restriction`). That rule proved too selective to fill sequences (1 goal in
4,000 candidates), so the combined benchmark reuses exp 1 goals instead:
`benchmark=bound_transfer_combined` with `mpc_config=evaluation/conf/mpc_transfer_combined.yaml`
(each combined persona on its first-listed condition's goals from `mpc_transfer_personas.yaml`).
A combined persona's probe voices only the condition its complaint is about
(`transfer.spoken_condition`; `MenuProbe.spoken`). The LLM baselines take
`+approach.grounder.told="<what the person said before>"` to quote a prior statement in the prompt.

```bash
uv run python evaluation/run_bound_transfer.py seed=0 approach=full \
    benchmark=bound_transfer_combined 'benchmark.personas=[frozen_shoulder_gentle]' \
    mpc_config=evaluation/conf/mpc_transfer_combined.yaml hydra.run.dir=<out>
```

*Later goals end to end.* `later_goals=episodes` plays every goal as a full episode
(`transfer.run_transfer_episodes`) instead of probing the later ones, and `menu.csv` then has
one row per candidate of every feedback round, judged as proposed (`round_menu_rows`).
`approach=mdm_steer_only` is `full` with `plan_with_learned: false`: what is learned steers the
MDM menu but never enters the robot's plan. `approach=llm_unscaffolded`
(`grounders/llm_agent.py`, `UnscaffoldedLlmGrounder`) is the unscaffolded LLM agent: it is told
the task and that it can speak and/or execute a motion when the person speaks, never to ask,
infer limits or personalize; its conversation runs across goals, with no menu, learning or
steering. When it speaks without moving, the arm holds and `persona_model` role-plays the persona
(up to `max_questions` times per event); each event is saved as `agent_NN.json`. Run it with
`sim_chooser=robot_top`:

```bash
uv run python evaluation/run_bound_transfer.py -m seed=0 \
    approach=full,no_learning later_goals=episodes \
    benchmark=bound_transfer_personas \
    mpc_config=evaluation/conf/mpc_transfer_personas.yaml \
    hydra.sweep.dir=outputs/bound_transfer_personas/seed0_episodes
uv run python evaluation/run_bound_transfer.py seed=0 \
    approach=llm_unscaffolded sim_chooser=robot_top later_goals=episodes \
    benchmark=bound_transfer_personas \
    mpc_config=evaluation/conf/mpc_transfer_personas.yaml \
    hydra.run.dir=outputs/bound_transfer_personas/seed0_unscaffolded
```

Each run writes `menu.csv` at its root (persona, approach, goal index, utterance, number of
learned terms, candidate label, whether the chooser picked it, violation) and per probe
`probe_NN/menu.npz` (`q_feedback`, `nominal_plan`, `correction_q`, `candidate_<label>`, and for
the MDM grounder the raw diffusion draws `samples` and their cluster `sample_labels`, the same
keys as an episode round's `trajectories.npz`, so a menu can be re-scored or re-clustered
offline) and `oracle_path.npy`; `probes.pkl` per task holds the `MenuProbe` records. The
learning goal runs with goal-stall proposals, as `run_experiment.py` does (`goal_stall=false`
for runs from before 2026-11-20).

`probes.csv` at the run root has one row per probe (`menu.py`, `probe_row`): persona, seed,
approach, goal index, utterance text and form, number of candidates, chosen label, magnitude,
and the persona's verdict on the correction that would run, `correction_q`: the chosen candidate
at the magnitude the grounder plays it (`scale_trajectory(candidates[chosen_label], magnitude)`),
or the one-frame stop pose when a grounder's fallback moves nothing (`executed` false; that
probe follows no request and is never acceptable, rather than being scored as its nominal plan).
The verdict's parts are kept apart:

- `complaint`: the persona would stop it as it plays, by the rule that interrupts planned motion,
  `first_complaint(user, at_feedback, correction, corrections.trigger_threshold,
  at_feedback.history)`. The chooser itself accepts no path violation at all when picking.
- `follows_request` / `follows_request_strict`: it moves the way the sentence asks, the
  `cost_to_go` chooser's two tests (`simulated_users.judge_request`: the named components move
  the right way overall / each one does and the largest motion in their group is a named one;
  with nothing named, agreement with the whole intent). For a speed complaint (`speed_complaint`)
  both mean the complained-of speed feature, the capped way, peaks lower over the correction
  than over the nominal plan (`metrics/speed.py`, `peak_speed`).
- `moved_enough`: the named components change by more than the persona would mention,
  `verbalizers.FEATURE_DEAD_BAND` (0.05 rad, joint features) or `OFFSET_DEAD_BAND` (0.05 m,
  hand or elbow positions), each kind's norm over the named components, every component when
  nothing is named. Always true for a speed complaint.
- `peak_violation` / `mean_violation`: the largest and mean per-frame hidden path-bound
  violation (rad).
- `speed_excess`: the worst step over a hidden speed limit (`limit_violation`'s `peak_excess`)
  in `speed_unit` (m/s for hand or elbow speed, rad/s for a joint rate; NaN for a persona
  without speed limits, and when nothing ran).
- `menu_has_acceptable`: the chooser accepted some candidate (`ChoiceResult.no_acceptable_cluster`
  false).
- `acceptable` = no complaint, follows the request and moved enough.

To probe several arms from one frozen learned state, rerun with `resume_from=<that run dir>`:
each task skips its learning goal, loads what its namesake learned
(`task_NN_.../learn/learned_state.json`) and probes from the end of that run's goal-0 oracle
path (the first interaction in `learn/interactions.pkl`). `Approach.load` accepts only the approach that saved the
state, so vary steering with the config group, which keeps the approach's name. Here
`outputs/bound_transfer/full_seed0` is an earlier `approach=full` run (`hydra.run.dir`):

```bash
uv run python evaluation/run_bound_transfer.py -m seed=0 \
    approach=full approach/steering=none,learned,cg \
    benchmark=bound_transfer \
    mpc_config=src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml \
    resume_from=outputs/bound_transfer/full_seed0 \
    hydra.sweep.dir=outputs/bound_transfer/seed0_bank
```

`analyze_results.py` pools every `menu.csv` under its roots into `all_menus.csv` and prints
mean menu violation per approach and goal index, and every `probes.csv` into `all_probes.csv`
and `probe_summary.csv`: per approach the number of probes, the acceptable share, the share of
menus with an option the persona accepts, mean `peak_violation` over path personas and mean
`speed_excess` over speed personas, one `speed_excess_<unit>` column per unit, never pooled.
The learning goals are ordinary episodes (`task_NN_.../learn/interactions.pkl`), so the same
call reads their success within k user turns from `success_at_k.csv` (k = 5 for the five
learning rounds). A `resume_from` run learns nothing and writes no `interactions.pkl` (its
learning goals are the earlier run's); roots holding only CSVs skip the interaction tables. The pilot arms skip cost generation, since nothing they could learn changes their menus:
`no_learning` is MDM's unconditioned menu and
`no_learning_cg` (`approach/no_learning_cg.yaml`, classifier guidance from the hidden bounds) its
known-preference upper bound, at the transfer config's `feedback.uq.steering.guidance_weight` of
2e5 (in the seed-0 pilot a sixth of steered candidates still violated at the 1e5 default, and doubling
the weight did not change that fraction). Of the learning arms, `full` steers each probe's menu
with the bounds it learned on the first goal, so it is the arm the metric tests: compare it with
`no_steering` (the same learning, unsteered menus) and `full_hidden_limit_steering` (the
hidden-limit ceiling).

#### Ambiguous persona pairs (Experiment 1 construction)

`evaluation/generate_ambiguous_pairs.py` (logic in `evaluation/benchmarks/ambiguous_pairs.py`)
builds pairs of one-constraint personas that interrupt the same base-planner rollout at the same
frame, then checks the pair can be told apart, until each pair type (`--pair-types`:
`pose+pose`, `speed+pose`; "pose" is any path limit; `speed+speed` still runs but is not a
default, because one speed persona's corrections move like the other's) has `--quota` kept pairs
or has used `--max-attempts` attempts. A type's attempts go round-robin over the five care tasks,
planned under MPPI averaging (`--config-dir`, default `evaluation/conf/exp1_care_tasks/`: each
`care_tasks/*.yaml` plus `mppi_temperature: 0.3` and `max_angle_delta: 0.005`; under the argmin
planner the arm jitters and speed complaints were about twitches). Each attempt draws up to 20
starts (`sample_arm_q`) until a base planner rollout lets two limits of its type fire together,
and places two thresholds (constant pose bounds on the five arm features within the
`sample_arm_q` pose ranges, linear coupled bounds with |slope| 0.5–2, or constant caps on wrist
speed, elbow speed or elbow-flexion rate, no stricter than 0.25 m/s, 0.125 m/s and 0.15 rad/s,
scaled by `--speed-floor-scale`) so `first_complaint` fires at the same frame `t` for both, with
every frame up to `t - corrections.history_cut` comfortable to both at zero tolerance. A speed
persona notices its cap only when every one of 5 steps (0.25 s) is over it (`--speed-notice
every_step`; `mean` = the 5-step average), so a single jerk cannot trigger a complaint. Each
persona's oracle (its limit charged hard, as learned limits are) then replans from that feedback
pose under `--correction-seeds` MPC seeds, warm-started on the robot's next steps so a
correction continues the motion under way instead of starting from rest; a speed oracle caps the 5-step mean speed
(`--oracle-speed-window 5`: capping every step is checked on every noisy sampled rollout and
holds the arm at about a third of the cap). A correction distinguishes the pair when its persona
accepts it, it still reaches the goal comfortably, and it is at least 0.02 rad (path) or 5%
(speed) over the other persona's limit. A pair is kept when each persona has at least one such
correction and the two personas' representatives (medoids by end pose) end at least `--min-gap`
radians apart in some pose feature (default 0.3, about 17°: in the first 30-attempt run gaps
jumped from 11° to 18°, and in the renders pairs under the jump end nearly on top of each other).
A pair with a speed persona may instead pass on speed (`passes_on_speed`): its `speed_gap`, how
differently fast the representatives move relative to the cap, at least `--min-speed-gap` (0.4,
just above the 95th-percentile gap between two seeds of one persona) with at least half of the
corrections facing the speed cap distinguishing. Constructed pairs then get
`--heldout-per-task` fresh starts of every care task, kept as `diagnostic`, `conservative_a/b` or
`trivial` (a held-out plan that stalls stops there and counts as a failure), in attempt order and
only as many as the type is short, every start of every waiting pair judged in parallel across
`--workers`; a pair is kept with at least 10 diagnostic tasks and 5
conservatism tasks per persona, and a type that falls short constructs more. Under MPPI the arm
in bathing and pressure-sore relief rarely passes the speed floors, so speed pairs come from
transfer and dressing. Nothing here calls an LLM.

Writes `<out>/<task>_<attempt>/pair.json`, `trajectories.npz` (reference, every correction,
held-out rollouts), `statistics.png` (both personas' complaint statistics along the reference
and every correction) and `motion_a.png` / `motion_b.png` (that persona's representative
correction, the other's end pose and the reference continuation) and `corrections.mp4` (the
robot's plan with both representatives overlaid from the feedback pose, at half speed), plus
`<out>/summary.json` with
the funnel (where each attempt stopped), counts by constraint kind, and per kept pair its end-pose
gap and held-out tallies.

```bash
OMP_NUM_THREADS=1 uv run python evaluation/generate_ambiguous_pairs.py \
    --out outputs/exp1_pairs --quota 5 --max-attempts 60 --workers 30 \
    --correction-seeds 8 --heldout-per-task 40
```

`evaluation/label_ambiguous_pairs.py` (logic in `evaluation/benchmarks/pair_labels.py`) labels
every kept pair of a run with the OpenAI API (paid). For each persona, a labeler sees its
representative correction drawn against the robot's plan (`label_<a|b>.png`) and a table of every
pose and speed feature along both, every 0.25 s (headed by which way shoulder rotation's sign
turns the arm, `pair_labels.SIGNS`), decides the one main way the correction differs
from the plan, and writes `--n-labels` (default 4) short motion instructions (MDM-style, e.g.
"keep my arm lower") that each ask for that change in different words; a judge then sees only the
two personas' labels and lists every A/B line pair asking for the same change (same part, same
direction, or the same speed change) as `matches`. Writes `<pair>/labels.json` and
`<run>/labels_summary.json`, meters spend in `<run>/api_cost.jsonl` and stops at `--budget`
dollars (10 pairs ≈ $0.05 with `gpt-6-luna`). Needs `OPENAI_API_KEY`.

```bash
uv run python evaluation/label_ambiguous_pairs.py --run outputs/exp1_pairs --budget 1.0
```

`evaluation/run_pair_round.py` (logic in `evaluation/benchmarks/pair_round.py`) runs the
learning round on labelled pairs (OpenAI API, paid; MDM needs a GPU). Both personas of a pair
say its shared utterance (`pair_labels.shared_utterance`: the judge's earliest match, preferring
one not about pace). Arms: `none` (language-only cost generation), `none_verbal` (plus one
clarifying question and the persona's answer), `llm_menu` and `mdm` (4 candidates, the same for
both personas; the persona picks, among the candidates it accepts, the one scoring highest by
`--rule`, if it scores at least `--threshold`, else "none of these" and learning falls back to the
words). `--rule direction` (default, threshold 0.8) scores the cosine between how the candidate
and the persona's own correction each depart from the robot's plan; `--rule distance` (threshold
0) scores `R = 1 - d(candidate, own) / d(plan, own)`, so any candidate closer to the own correction
than the plan qualifies. `--menus <earlier out>/seed<k>` reuses an earlier run's menus instead of
generating them (no MDM load), so rules can be compared on the same menus. The learned limits are
then frozen and plan every diagnostic and
`conservative_<side>` held-out task; `rows.csv` has per arm and persona the diagnostic success and
violation, conservative success (success at under `cost_ratio` times the persona's own plan
length), FAR/FRR of the learned limits over the stored held-out plans' frames, the arm features
the learned code reads (`learned_features`) and whether they include the persona's
(`identified`). Defaults: the first `--n-pairs 3` labelled pairs, seed 0, `--budget 2.0`
dollars.

```bash
uv run python evaluation/run_pair_round.py --run outputs/exp1_pairs --out outputs/exp1_pilot \
    --n-pairs 3 --workers 30
```

```bash
uv run python evaluation/run_pair_round.py --run outputs/exp1_pairs --out outputs/exp1_distance \
    --n-pairs 3 --arms llm_menu mdm --rule distance --menus outputs/exp1_pilot/seed0
```

### Speed limits: features and the three-arm limit evaluation

**One clock.** The planner keeps no clock of its own; one planner step is declared
to last `arm_features.STEP_SECONDS` = 0.05 s, the length of an MDM frame (20 fps): a
played-back correction advances one MDM frame per step, and the fine-tuning clips are
planner rollouts stored one step per frame. Every speed below is in real units on
that clock.

**Speed features.** `arm_features.arm_motion_series(trajectory, context, dt)` returns,
for every frame after the first, the five pose features plus `wrist_speed` and
`elbow_speed` (m/s, relative to the torso) and the signed `<feature>_rate` of each
pose feature (rad/s; `SPEED_FEATURE_NAMES`), each measured over the step into that
frame. Generated `speed_margins` read them from the same `features` dict as the pose
features (`features['elbow_flexion_rate']`, shape `(N, T)`). MDM steering computes
the same features differentiably from the sample's joint positions
(`torch_features.motion_features`, at 20 fps). The features include the step from the
last pinned prefix frame into the first free frame, but steering's speed limits leave
it out: a correction plays re-anchored on the live pose, which drops that step (see
*Speed personas in the episode loop*). Shoulder rotation and its rate are read off the
forearm, so a limit on either steers only on frames whose elbow is bent at least 0.3 rad.

**Checking and enforcement** follow the margin contract ("Generated limits" under
Cost-generation backends): speed limits are admitted by the same ordering test as path
limits, scored frame for frame instead of arclength-resampled, and enforced by the
planner's hard penalty alone. Nothing slows the executed step, and a chosen correction is
played back as chosen. The penalty charges the planner's own sampling noise, so a cap
near the per-step noise speed stops the arm short of the goal (table below).

**Evaluation.** `evaluation/run_speed_eval.py` compares the old soft penalty with the hard one on
hidden limits, speed or path, and needs no LLM and no motion generator:

```bash
# the reach alone
uv run python evaluation/run_speed_eval.py --out-dir outputs/speed_eval
# a correction played back first, then the reach
uv run python evaluation/run_speed_eval.py --out-dir outputs/speed_eval_playback \
    --correction <run>/task_NN_<persona>_<verbalizer>/goal_00/round_00/trajectories.npz
```

Per persona (`--personas`, default the two speed personas; `adhesive_capsulitis` and
`elbow_contracture` run the same comparison for a path limit), care task (`--tasks`,
default `elbow_extension bathing transfer`) and sampled start (`--starts` kept per pair,
out of `--max-attempts` draws; `--seed`), the arm follows the correction (`correction_q`,
`(T, 7)`, in the `--correction` npz, re-anchored on the start; every round's
`trajectories.npz` from `run_episode` holds one, so a saved MDM correction can be
replayed without a GPU) and then reaches for the task's goal under three arms
(`evaluation/benchmarks/speed.py`): `none` (base costs only), `hidden_soft` (the
persona's hidden limit as the old soft cost, `--weight` (default 10) times the squared
excess averaged over the horizon) and `constraint` (the same limit hand-written as
margins, `CONSTRAINTS`, installed as a `GeneratedPythonCost` like a learned one and so
charged hard, at `--limit-weight`, default 1000, plus `--pullback-weight`, default 10,
for staying past a path limit). Playback is the same motion in every
arm. A start is kept when it is inside the persona's path bounds, the task's base costs
are zero there, the `none` arm reaches the goal and the persona complains about it.
Outputs: `speed_eval.csv`, one row per run (`reached`; `over_limit_share`, the share of
executed steps over a hidden limit, and `peak_excess` in the limit's `unit`, from
`evaluation/metrics/speed.py`, for the whole motion and as `playback_*` / `reach_*` for
the correction playback and the goal reach apart, NaN for a stretch with no step;
`duration_s` and `duration_ratio` against the `none` arm; `complaint_step` and
`complaint`, when and what the persona would say), `summary.csv` (means per persona and
arm), `runs/<persona>_<task>_<start>.npz` (each arm's executed `(T, 7)` motion and its
`playback_steps`) and, for each persona's first kept start,
`videos/<persona>_{none,constraint}.mp4` (playback orange, reach blue, steps over the
hidden limit red; 20 fps, so real time).

Measured 2026-11-15 (seed 0, three starts per persona and task, the reach segment; every
run reached its goal). Share of reach steps over the hidden limit / mean peak excess /
duration of the whole run against `none`:

| Run | Persona | `none` | `hidden_soft`, weight 10 | `constraint` (hard, weight 1000) |
|---|---|---|---|---|
| reach only | `moved_too_fast` (6 starts) | 26.8% / 0.099 m/s | 21.8% / 0.051 m/s / 1.01x | 0% / 0 / 1.10x |
| reach only | `spastic_elbow_flexors` (8) | 39.3% / 0.445 rad/s | 11.9% / 0.026 rad/s / 1.59x | 0% / 0 / 1.84x |
| after a correction | `moved_too_fast` (9) | 14.4% / 0.078 m/s | 13.7% / 0.043 m/s / 1.01x | 0% / 0 / 1.04x |
| after a correction | `spastic_elbow_flexors` (9) | 36.6% / 0.341 rad/s | 11.4% / 0.034 rad/s / 1.20x | 0% / 0 / 1.27x |
| reach only | `adhesive_capsulitis` (2) | 18.6% / 0.223 rad | 3.1% / 0.002 rad / 1.13x | 0% / 0 / 1.15x |
| reach only | `elbow_contracture` (4) | 17.4% / 0.081 rad | 0.8% / 0.001 rad / 1.28x | 0% / 0 / 1.38x |
| after a correction | `elbow_contracture` (10, 8 with a reach) | 46.2% / 0.133 rad | 11.7% / 0.039 rad / 1.02x | 11.5% / 0.032 rad / 1.03x |

The table predates the pull-back cost (`--pullback-weight 0` reproduces it). Rerun
2026-11-16 on the last row, the `constraint` arm by pull-back weight:

| `--pullback-weight` | reach steps over the limit | duration against `none` |
|---|---|---|
| 0 | 11.5% | 1.03x |
| 1 | 6.8% | 1.04x |
| 10 (default) | 5.5% | 1.04x |
| 100 | 5.2% | 1.05x |

The replayed correction (a saved MDM sample, wrist up to 0.67 m/s) is itself over the
`moved_too_fast` limit on 25.1% of its steps and leaves the `elbow_contracture` arm up to
0.137 rad past its limit in two of ten starts. Those two account for all of the
`constraint` arm's reach-segment excess in the last row: a limit charged only beyond the
start lets the arm stay as far past it as playback left it, never further, where the soft
cost pulls it back sooner. With the pull-back cost at 10 the arm is back inside about
0.5 s after playback ends in those two starts, against about 1 s without it; the
remaining excess is the return itself, which the per-step joint limit paces. Tight caps (`elbow_extension`, spasticity floor scaled down,
three starts): 0.14 and 0.07 rad/s reach the goal from 3 of 3 with no step over the cap,
0.035 and 0.0175 rad/s stall from all 3.

### Speed personas in the episode loop

**When the persona complains.** `simulated_users.first_complaint(user, human, trajectory,
threshold, history)` is the one rule: the earlier of a frame past the path limits by
`corrections.trigger_threshold` and a speed noticed over a cap (`noticed_speed_limit`, a
5-step mean over the cap, 0.25 s), a path complaint winning a tie. `history`, the executed
motion ending at the current pose, fills the speed window, and `trajectory[0]` is taken to
be that pose. It triggers `run_episode`'s rollouts and continuations, approves stall
proposals (episode and `run.py`), judges the chooser's candidates, drives the
`CorrectionTrigger` of `CorrectionSession` and of the demo runner (`too_fast`), and keeps
task starts. Path personas behave as before: a CPU episode set (`bridge_baseline`
grounder on `mpc_smoke.yaml`, three path personas) and an MDM set (`no_learning` on two
bathing starts, 128 samples) gave bit-identical triggers, re-triggers, choices,
utterances and executed paths on origin/main and on this code.

**A speed round.** The words come from `verbalize_speed(limit)` ("slow down, you're
straightening my elbow too fast") whatever the task's verbalizer; the intent is still
`attribute_correction`'s, whose join index anchors the chooser's oracle tail. The oracle
path adds `HiddenSpeedTerm`. The chooser refuses a candidate the persona would notice as
too fast as it plays: at its magnitude (0.5–1.5 scale the displacement in the same time,
so a smaller one is slower), on the 0.05 s clock, with the executed motion filling the
window; with nothing acceptable it takes the candidate least past the path limits, then
least over a speed limit at its fastest step. The rewind after a speed complaint is the
same `corrections.history_cut`, and the chosen correction plays as chosen.

**Metrics.** `goal_row` adds `speed_complaints` (stops for a noticed speed),
`felt_over_limit_share` and `felt_peak_excess` (`metrics/speed.py`: `limit_violation` over
`felt_segments`, every stretch the persona went through including the steps a rewind
discarded, split at each rewind because the reset is instant) and `duration_ratio`
(executed steps over the oracle's); `round_rows` adds `continuation_over_limit_share` and
`continuation_peak_excess`. `analyze_results.py` puts them in `summary.csv` and, for speed
personas, checks every learned cost in each episode's `learned_state.json` into
`learned_limits.csv` (`learned_limit_row`: `speed_cap` = it states speed margins,
`right_feature`, `catches` = a step at 4x a hidden cap the capped way is over its margins,
`spares_reverse` = the same step the other way is not, plus `retired` by stall relaxation).

**Arms.** `approach=no_learning` (MDM menus, nothing learned); `approach=full` (LLM limits,
learned steering; `approach/cost_gen=immediate` skips the Codex consolidation at the end of
each episode); `approach=hidden_limit_ceiling`, a ceiling, never the method: the planner
holds the persona's hidden limit (`CONSTRAINTS`, charged hard like a learned one) from the
first step, and MDM is steered by it through `steering: learned`
(`approaches/cost_gen/hidden_limit.py`, `HiddenLimitCostGen`; only the personas in
`CONSTRAINTS`).

**Steering speed limits** (`speed_guidance_weight`, and the step out of the prefix).
Tuned offline 2026-11-19 on 8 round-0 states of the speed task starts (4 per persona,
elbow_extension, bathing and transfer), 256 samples each through `MdmGrounder` with
learned steering on the hand-written `CONSTRAINTS`, each sample IK'd and re-anchored as it
would play (one RTX PRO 6000 Blackwell; script and per-state numbers in
`outputs/speed_e2e/` of the `speed-e2e` worktree, not committed). Means over the states;
"refused" = samples the persona would notice as too fast at 1x, "menu ok" = share of the
6 clustered candidates acceptable at 1x:

| speed steps steered | weight | refused | NaN samples | end shift vs unsteered | reach | jerk | menu ok |
|---|---|---|---|---|---|---|---|
| — (unsteered) | 0 | 12.4% (max 40%) | 0 | — | — | — | 79% |
| with the prefix step | 1e3 | 5.1% | 0 | 3.0 cm | −4.7% | −1.5% | 94% |
| with the prefix step | 1e4 | 6.3% | 1.1% (max 3.5%) | 9.0 cm | −4.2% | +3.3% | 50% |
| without it | 1e3 | 8.0% | 0 | 1.0 cm | −3.3% | −0.7% | 85% |
| without it | **1e4** | **1.7%** (max 7.4%) | **0** | 4.1 cm | −11.9% | −2.3% | 94% |
| without it | 3e4 | 2.0% | 0.4% (max 2%) | 4.8 cm | −14.7% | −2.2% | 71% |
| without it | 1e5 | 11.2% | 11.7% (max 38%) | — | −10.0% | +1.9% | 33% |

The raw step out of the prefix is about 4 cm of wrist travel in one 0.05 s frame (0.9 m/s,
several times either persona's cap) and the re-anchored correction never plays it, so
charging it spends the guidance on a jump that does not exist in execution; with it,
1e4 already diverges (NaNs, menus collapsing). Without it, 1e4 is the largest weight with
no NaN; at 3e4 divergent samples appear. Its cost is amplitude: at a fixed clip length a
slower sample is a shorter one (reach −12%, end pose 4 cm away on average).

**Running it.** Speed starts must be noticed as too fast on the base-cost rollout
(`generate_task_starts.py` keeps them through `first_complaint`). `moved_too_fast` never
complains on `elbow_extension` (40 of 40 draws rejected `no_violation`: moving only the
elbow at the planner's pace stays under 0.25 m/s hand and 0.125 m/s elbow speed), so it
runs on bathing and transfer only:

```bash
for task in elbow_extension bathing transfer; do
  uv run python evaluation/generate_task_starts.py \
      --mpc-config evaluation/conf/care_tasks/$task.yaml \
      --out-dir outputs/speed_e2e/task_starts/$task \
      --personas moved_too_fast spastic_elbow_flexors --per-persona 5 --max-attempts 40
done
# one arm on one task's starts (repeat per task and arm)
uv run python evaluation/run_experiment.py approach=hidden_limit_ceiling benchmark=task_starts \
    benchmark.starts_dir=outputs/speed_e2e/task_starts/bathing \
    mpc_config=evaluation/conf/care_tasks/bathing.yaml hydra.run.dir=outputs/speed_e2e/ceiling/bathing
# the full method, then its later goal: the same tasks resumed from what it learned
uv run python evaluation/run_experiment.py approach=full approach/cost_gen=immediate \
    benchmark=task_starts benchmark.starts_dir=outputs/speed_e2e/task_starts/bathing \
    mpc_config=evaluation/conf/care_tasks/bathing.yaml hydra.run.dir=outputs/speed_e2e/full/bathing/attempt1
uv run python evaluation/run_experiment.py approach=full approach/cost_gen=immediate \
    benchmark=task_starts benchmark.starts_dir=outputs/speed_e2e/task_starts/bathing \
    mpc_config=evaluation/conf/care_tasks/bathing.yaml resume_from=outputs/speed_e2e/full/bathing/attempt1 \
    hydra.run.dir=outputs/speed_e2e/full/bathing/attempt2
uv run python evaluation/analyze_results.py outputs/speed_e2e/full outputs/speed_e2e/ceiling \
    --out outputs/speed_e2e/analysis
```

Smoke run 2026-11-19 (seed 0, two starts per persona, one goal each; `no_learning` and the
ceiling, no LLM):

| arm | persona, task | reached | user turns | speed complaints | felt steps over the limit | duration vs oracle |
|---|---|---|---|---|---|---|
| `no_learning` | `spastic_elbow_flexors`, elbow_extension | 0/2 (capped at 3 rounds) | 3, 3 | 4, 4 | 4.2%, 8.4% (peak 0.39, 0.25 rad/s) | — |
| `no_learning` | `moved_too_fast`, bathing | 2/2 | 2, 1 | 2, 1 | 5.3%, 4.2% (peak 0.067, 0.051 m/s) | 1.52x, 2.03x |
| `hidden_limit_ceiling` | `spastic_elbow_flexors`, elbow_extension | 2/2 | 0, 0 | 0, 0 | 0% | 1.28x, 1.31x |
| `hidden_limit_ceiling` | `moved_too_fast`, bathing | 2/2 | 0, 0 | 0, 0 | 0% | 1.16x, 1.10x |

Without learning, every MDM candidate was acceptable at some size and the persona picked
corrections that straighten the elbow at 0.02–0.10 rad/s, but the unlearned replan after
each one goes straight back to 0.27–0.39 rad/s against the 0.14 rad/s cap and is stopped
within five steps; three such rounds bring the elbow from 0.85 to 0.40 rad of the
0.35 rad goal. The ceiling holds the cap from the start and never needs a correction.

Both no-LLM arms on all 25 starts (seed 0, 5 per persona and task; `moved_too_fast` has
none on elbow_extension), one goal each, `analyze_results.py`:

| arm | persona | reached | user turns | speed complaints | felt steps over the limit (peak) | duration vs oracle, reached |
|---|---|---|---|---|---|---|
| `no_learning` | `moved_too_fast` (10) | 10/10 | 1.3 | 1.3 | 6.9% (0.065 m/s) | 1.69x |
| `no_learning` | `spastic_elbow_flexors` (15) | 11/15 (elbow_extension 1/5, 4 capped) | 1.9 | 2.1 | 6.1% (0.24 rad/s) | 1.81x |
| `hidden_limit_ceiling` | `moved_too_fast` (10) | 10/10 | 0 | 0 | 0% | 1.05x |
| `hidden_limit_ceiling` | `spastic_elbow_flexors` (15) | 15/15 | 0 | 0 | 0% | 1.09x |

### Grounding metrics on sampled cases

`evaluation/metrics/grounding/` scores one grounding round against the hidden bound and
the oracle correction, with no cost generation or MPC tracking in the loop:
`violation.py` averages over frames the radians by which a correction exceeds the case's
hidden bound (per frame, so MDM clips, LLM waypoint paths and the naive continuation compare
on their own clocks), `progress.py` locates the correction's endpoint on the oracle's
anatomical-feature path (`arc_progress`, 1 = the oracle's own end; `alignment`, the cosine
between the two movement directions there; `direction`, the cosine between the two net
changes; `per_feature` signed fractions of the oracle's net change). Report `direction` for
"moved the way the oracle moves": `alignment` compares single frame steps, and MDM clips
decelerate into a final step that can settle back by under a millimetre, which flips it
(2026-10-20 audit, `outputs/hml50_eval/audit/` in the `mdm-prior-preservation` worktree).
`expressivity.py` measures how spread a case's candidate menu is (`diversity` in [0, 1], normalized by the candidates'
RMS displacement — in anatomical-feature space, and as `position_diversity` in elbow/wrist
position space, the one a person watching the menu perceives; the two disagree when
candidates reach similar hand positions through different joint configurations). `score.py`
runs them on one case. The progress metric's implementation lives in
`simulated_users/progress.py`, since the simulated user's chooser selects by it
(`oracle_progress`; `cost_to_go` breaks ties with it).

`run_grounding.py` applies them to a grounder on the sampled cases of a captioned clip set,
the way the simulated user would use it: the grounder proposes a menu, the user's chooser
(`simulated_user.chooser`; `cost_to_go`, the default, runs as `oracle_progress` here,
since a case has no goal to plan toward: over the config's magnitude grid,
any hidden-bound violation at any frame rules a candidate out, and among the rest the one
whose endpoint lands nearest the oracle correction's end along its path wins, ties broken by
alignment; `intent_aligned` picks by the nominal-vs-oracle intent contrast instead, which
points against the oracle's own motion in 8 of these 20 cases) picks a candidate and
magnitude, and that scaled correction is what violation and progress score. Diversity is scored over
the whole menu. The naive continuation is scored alongside as the `nominal` reference.
```
uv run python evaluation/run_grounding.py --grounder llm \
    --clips-dir src/uncertain_feedback/data_collection/data/dataset_auto_correction/clips_auto200_s5 \
    --n-cases 20 --out-dir outputs/grounding_llm_auto200_s5
uv run python evaluation/run_grounding.py --grounder mdm \
    --model-path /home/eric/safe-contact/data/mdm_save/correction_auto200_s5_from_deployed_8k/model000763071.pt \
    --clips-dir src/uncertain_feedback/data_collection/data/dataset_auto_correction/clips_auto200_s5 \
    --n-cases 20 --out-dir outputs/grounding_mdm_auto200_s5
```
`--guidance G` overrides the MDM classifier-free guidance scale (default: `mdm_config.yaml`'s).
`mdm` conditions on the executed frames up to the feedback pose (`OracleCase.history`), as
the planner does; `--static-prefix` pins the feedback pose repeated instead (every result before
2026-10-29), and `--frozen-body` holds every non-left-arm joint for the whole motion.
`evaluation/paper_tables/grounding_table.py` pools runs of the same cases over MDM seeds and
compares them with a reference run (paired difference, case-bootstrap 95% CI, Wilcoxon p, per
metric):
```
uv run python evaluation/paper_tables/grounding_table.py --reference <run dir> \
    --ours <seed-0 run dir> <seed-1 run dir> ...   # --clips-dir for runs without chosen_direction
```
Case `i` is run `i` of the clip set (`build_sampled_case` replays the seed's draw order),
so the run's first VLM caption is the utterance and its hidden bound and oracle window are
the ground truth; the correction starts one frame before the bound crossing, and the
grounder sees the naive continuation from there as its nominal plan. `llm` is `LlmTrajectoryGrounder` (4 interpretations, 5 waypoints interpolated to 50
frames, positions output, the config's `llm_cost.model`; one GPT call per case, ~70-90 s,
needs `OPENAI_API_KEY`). `mdm` is `MdmGrounder` with the config's `feedback.uq` (500
samples, 4 clusters, no steering) on `--model-path` (`--guidance` overrides
`mdm_config.yaml`'s classifier-free guidance scale), loading the generator and asserting
its body matches the clip set's (GPU); its cluster means are re-anchored onto the trigger pose
the way production does (`feedback.anchor_correction`, default on) — raw means start ~10 cm
from it, the pinned-frame seam. Writes `cases.csv` (one row per case: chooser pick,
`chosen_*` and `nominal_*` metrics, menu diversity), `summary.csv` (means plus the fraction
of cases with an acceptable candidate), and per case `trajectories.npz` (oracle, nominal,
every candidate) plus, for `llm`, the grounder's `interpretations_00.json`. A case whose
`trajectories.npz` exists is re-scored from it (shifted onto the case's start frame)
rather than grounded again, so a rerun costs no API calls or sampling.

### HumanML3D prior (`run_prior.py`)

`evaluation/metrics/prior.py` scores how well an MDM checkpoint still models HumanML3D,
MDM's pretraining distribution, with MDM's own protocol and the T2M text-motion evaluator
every HumanML3D paper reports: each test motion of 40-199 frames gets one random
whole-motion caption, every checkpoint generates once per caption at that motion's own
length (CFG 2.5, nothing pinned, via `MdmMotionGenerator.sample_text_to_motion`), and the
samples are scored for R-precision and matching against their captions, FID against the
real test motions, diversity, and multimodality (20 samples each for 100 captions). Two
body diagnostics name the usual correction-fine-tune failure: `seated` (mean pelvis below
0.75 m) and `walk_travel_m` (median root path length on walk/run/jog captions). The
ground-truth row scores the real motions themselves. Where it departs from MDM's
`eval_humanml.py`, every model is affected alike: whole-motion captions only (MDM also scores
the 450 sub-segment entries), one fixed length per motion (no random shortening or crop),
generated frames past the length zeroed like the ground truth's, every test motion once instead
of 20 replications of 1,000, and 20 multimodality repeats instead of 30. Absolute numbers sit
~0.05 R@1 below published ones for ground truth and base MDM alike, while the
ground-truth-to-base gap matches the published one; the cause is unverified (MDM's evaluator
download changed in 2025-01 and the original link is dead, so the old weights cannot be
compared). Compare checkpoints with each other and with the ground-truth row.
```
uv run python evaluation/run_prior.py --out-dir outputs/prior_eval --showcase \
    --model base=/home/elh245/safe-contact/data/mdm_save/humanml_enc_512_50steps/model000750000.pt \
    --model deployed=/home/elh245/safe-contact/data/mdm_save/correction_auto1100_vlm_lr1e5_26k/model000765000.pt
```
Needs the GPU, the rebuilt HumanML3D at `consts.HUMANML3D_DIR` and the evaluator at
`consts.T2M_EVALUATOR_DIR` (MDM's `prepare/download_t2m_evaluators.sh`). ~5 min per
checkpoint; embeddings are cached in `<out-dir>/cache/<name>.npz` by model name, so adding a
checkpoint to a finished run samples only that one (delete a cache file to re-sample).
Writes `metrics.json` and, with `--showcase`, `showcase.png`: seven HumanML3D captions, front
and side keyframes per model, the left arm in orange. `--prompt-prefix "sks "` prepends the
replay tag to every generation prompt, for checkpoints fine-tuned on a tagged replay mix (the
evaluator still reads the original captions). `--seed N` (default 1) draws an independent
replicate: R@3 spans up to ~0.006 across three seeds of one checkpoint, so a checkpoint that
close to a threshold needs several seeds.
`evaluation/paper_tables/prior_evaluators.py` rescores the same samples under both T2M
evaluators, MDM's 2025 re-upload and the 2022 original (from T2M-GPT's extractor archive, which
reproduces the published real-motion values on our data), with paired R@3 / FID CIs:
```
env -u LD_LIBRARY_PATH uv run python evaluation/paper_tables/prior_evaluators.py \
    --original <dir holding text_mot_match/model/finest.tar> --cache <dir> \
    --model base=<checkpoint> --model replay=<checkpoint> --pair base:replay
```

### Visualizing the oracle correction

A grounder is scored against a hidden target. The **sampled** case source — the
scenario generator in `data_collection/dataset_auto_correction/clips.py` — draws
a start arm configuration and a Cartesian goal, rolls a naive reach between
them, then samples a hidden bound the reach is *guaranteed* to cross
(`sample_violating_bound` places it in the gap the rollout opens at a drawn
crossing frame). The crossing induces the trigger step the clip set cuts on; the
evaluation case instead starts one frame *before* the crossing, the last naive frame
with positive clearance, and replans the oracle from there under that bound (a correction
anchored on a frame already past the pain threshold could never pass the simulated user's
peak-violation test; both steps are recorded in `oracle_cases.json`). To see those cases:

```bash
uv run python evaluation/visualize_oracle.py \
  --clips-dir src/uncertain_feedback/data_collection/data/dataset_auto_correction/clips_auto500_s1 \
  --n-cases 6 --out-dir outputs/oracle_viz
```

`--clips-dir` supplies the body geometry and the sampling config (via
`clip_source_from_dir`, so no MDM load and no GPU). The draw order matches
`ClipSource.generate`, so case `i` reproduces run `i` of the clip set generated
with that seed — verified against `manifest.json`'s recorded `motion_facts`.
`--first-case` shifts the range for held-out cases.

Per case this writes `case_NNN_overlay.png` (3-view overlay: oracle correction in
green, nominal continuation in red, shared feedback pose (for clip cases the last
naive frame inside the bound, for persona cases `corrections.history_cut` steps before
the trigger) in orange, goal star),
`case_NNN_bound.png` (the bounded feature over time with the forbidden region
shaded and both futures traced through it — the only legible view when the bound
is on a rotation), `case_NNN_oracle.mp4` / `case_NNN_nominal.mp4`, and one
`oracle_cases.json` with the sampled bound, crossing and trigger steps, and the
measured motion facts.

The **persona** source renders the fixed-bound interaction benchmark in
`evaluation/benchmarks/` instead:

```bash
uv run python evaluation/visualize_oracle.py \
  --mpc-config src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml \
  --out-dir outputs/oracle_viz_persona
```

`--personas` restricts the set (default: every bounded persona with
`persona_goals` in the config, first cartesian goal only). A persona whose nominal rollout never violates its bounds
produces no correction and is skipped with a log line.

## Demo runner web tool

Browser tool for designing and presenting simulated-user demo scenarios
interactively — the staged pipeline above (base rollout → MDM/UQ correction →
cost generation), but with every knob tweakable and every trajectory
inspectable before committing to an experiment config, plus a **demo/dev mode
toggle** and full **session replay**. Run it from the repo root (the artifact
root is CWD-relative):

```bash
uv run python src/uncertain_feedback/demo_runner/server.py \
  [--mpc-config src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml] \
  [--personas-file demo_runner_artifacts/personas.json] \
  [--trajectory-configs-file demo_runner_artifacts/trajectory_configs.json] \
  [--host 127.0.0.1] [--port 6781]
```

Then open `http://127.0.0.1:6781`. The config supplies the pose, MPC settings,
UQ defaults, `feedback.frames`, per-persona goal presets, and the `llm_cost` backend
used by the cost-generation stage. With the default config, cost generation
starts on `llm (single-pass)`; the backend dropdown can still select `turns` or
`agent`. The top-level `seed` is reset before each MDM generation request, so
identical demo inputs reproduce the same samples.

**Demo vs dev mode.** The header button toggles between them and the choice
persists in `localStorage` (demo is the default). Both modes use the same
guided left control bar: Scenario is a persistent setup/status panel above the
four stages Trajectory decision, Language correction, Cost generation, and
Apply feedback. Its configuration section is collapsible and closes
automatically when a trajectory starts, while Start/Exit and the live
trajectory status remain visible. Starting or continuing a trajectory stops at Trajectory
decision, where the operator either enters a correction or ignores the comfort
violation and continues. A correction does not have to wait for that stop:
*Correct from frame N* beside the scrubber takes one at any frame, comfortable
or not (see stage 1). Entering a correction unlocks Language correction.
Selecting a cluster keeps that stage open for inspection and enables its
bottom *Next* button; pressing *Next* advances to Cost generation. Generating a
cost enables the Cost stage's bottom *Next* button; pressing it advances to
Apply feedback. Applying feedback at another trigger returns
to Trajectory decision. The current and completed stages remain clickable for
review, while future stages stay disabled. While cost generation runs, its user-visible progress appears
directly in the Cost stage in both modes; OpenAI-backed generation includes its
opt-in reasoning-summary stream there. Raw private reasoning is not exposed.
The right column begins with a persistent **Cost functions** section. Each
pending or active cost is shown by its natural-language summary, which expands
to reveal the generated Python. Individual round costs are listed separately
until combination replaces them with one unified cost.

*Dev* mode exposes all setup and debugging controls inside that organization.
*Demo* mode keeps the Scenario panel's saved start-pose and goal selectors,
but hides everything used to author those choices: the persona selector/editor,
initial-pose sliders, numeric goal fields, and save controls. It also hides
on-graph bound dragging, the sample/count/clusterer fields, the cost backend
picker and inline generated Python in the workflow panel, the trajectory corpus,
and the server console. The expandable right-column cost section remains visible.
Cluster refinement and explicit *Exclude* controls remain available in both
modes. Hidden controls are hidden, not removed, so they still
supply their configured values to the pipeline; in demo mode the graphs render
but their bound handles are inert. Cluster cards reserve oracle/full-path
violation diagnostics for dev mode and omit negative goal-status labels.

**Sessions.** All work happens inside a *session* — one simulated user plus the
context that accumulates while correcting them: an on-disk trajectory corpus,
committed correction rounds, and one unified cost. `POST /api/session/start`
with `{"persona": <name>}` begins one (creating
`demo_runner_artifacts/<timestamp>_session_<persona>/`
with `trajectory_corpus/` and `session.json`); trajectories are then spawned
from the session and carry its learned costs installed from frame 0, so
corrections compound across trajectories within the same session. The session's
cost generators read its trajectory corpus (every executed segment, comfortable or
not — see *Grounding cost generation in past comfort* above).
`POST /api/manual_trajectory/start` now accepts only `arm_aa` and `goal`; the
persona is fixed by the active session.
Sessions persist to `session.json` after every mutation and survive a server
restart: `GET /api/sessions` lists them and `POST /api/session/resume` with
`{"dir": <session dir>}` reloads one, recompiling every round cost and the
unified cost from stored code + params + the pickled eval state. A resumed session starts
with no live trajectory (MPC stepping state is not persisted) but full context.
`DELETE /api/corpus/<index>` drops one corpus entry. (There is no
`/api/base_rollout`; base rollouts happen only as the first step of starting a
trajectory.)

In the browser header, click the session summary to open its dropdown. The
dropdown starts a new session for a selected persona and lists saved sessions
with *Resume* and *Delete* actions (`DELETE /api/sessions/<name>`). While no
session is active, the persona dropdown remains enabled and *Start trajectory*
is disabled. An active session locks that persona and shows its start time plus
trajectory, corpus, round, and unified-cost counts. Resuming restores its
persisted rounds, unified cost, and corpus through `POST /api/session/resume`.
Starting or resuming replaces the active session, while deleting the active
session clears the displayed trajectory and accumulated context.

Stages (each stage's controls unlock once the previous one ran):

1. **Scenario** — edit the start arm pose (per-joint axis-angle sliders limited
   where the selected persona has a joint box, with a live SMPL body preview), the
   spine3-relative Cartesian goal, and the simulated user. Initial poses and
   goals can each be named, saved, and selected independently; they persist in
   `demo_runner_artifacts/trajectory_configs.json` by default, and saving an
   existing name updates it. *Start trajectory*
   starts one stateful `arm_mpc_cartesian` execution and animates it live: the
   browser requests one MPC step at a time (`POST /api/live_trajectory/start`,
   then `POST /api/live_trajectory/step`), follows the newest frame in the body
   views and scrubber, and stops requesting steps as soon as the selected
   persona crosses its discomfort threshold and the trajectory pauses (or it
   completes). Every pause, automatic or requested, gives feedback from the last
   comfortable frame at or before it (`feedback_anchor`, as the evaluation
   benchmarks do): that frame is the trigger pose, MDM generates from it, and
   applying a correction rewinds the trajectory to it, while *Ignore comfort
   violation* resumes from where the trajectory stopped. `text_time` is ignored. An
   oracle-cost rollout from the configured initial pose is generated and
   displayed when the page loads, and starting an edited scenario regenerates
   it for that pose and goal. While the trajectory is paused, *Oracle from MDM trigger*
   obtains a comparison rollout from the current trigger pose and prepends the
   already executed path. Run the normal language-correction stage,
   manually inspect/re-cluster/scale/select an MDM cluster, and run the normal
   cost-generation stage. *Apply feedback + continue trajectory* then installs exactly
   that selected correction and cost and resumes the same animated stepping
   (`POST /api/live_trajectory/apply_round`) to the next
   trigger. This pause → choose → generate cost → continue cycle can repeat
   until the goal is reached or `steps` is exhausted; no cluster is selected
   automatically. *Ignore comfort violation + continue* dismisses only the
   current discomfort event without adding feedback; the trajectory can pause
   again after it returns to comfort and crosses a bound later.

   **Corrections at any frame.** The discomfort trigger is not the only way in.
   *Correct from frame N*, beside the frame scrubber, pauses for a correction at
   the frame the scrubber is on (`POST /api/live_trajectory/request_correction`
   with `{"step": <frame>}`, or `{"step": null}` for wherever the rollout stands)
   and opens Language correction, whether or not the simulated user is anywhere
   near a bound; the pause is reported with reason `operator`. Pressed while
   frames are still streaming, it stops the stepping at the current frame
   instead of racing it (the scrubber follows the newest frame during a live
   rollout, so scrub *after* stopping, not during). Scrubbing back to an
   **already executed frame** first makes the correction retroactive: the frames after it are discarded, the
   planner is rebuilt at that pose, and the correction stage conditions on the
   history up to it — so *Apply feedback + continue trajectory* re-rolls the
   rest of the trajectory from that frame under the new cost instead of from the
   end. `executed_trajectory.npy` is rewritten to the truncated path. Committed
   rounds are **not** rewound: rewinding undoes execution, not what the session
   has learned. *Ignore comfort violation + continue* also resumes from an
   operator pause without adding feedback, so a rewind can be abandoned. The accumulated
   executed trajectory is saved under
   `demo_runner_artifacts/<timestamp>_session_<persona>/<timestamp>_trajectory/`.
   The live planner (its MPC stepping state) is held in server memory and is lost
   when the server restarts, but the session's rounds, unified cost, and corpus
   persist and can be resumed. *Exit trajectory* abandons the live planner,
   retains the already-written trajectory artifacts and the session's rounds/costs,
   and unlocks the scenario controls so another trajectory can be started in the
   same session (with the learned costs still installed).
2. **Language correction** — edit the MDM prompt (prefilled with the persona's
   feedback line), sample count, and cluster count; *Generate* draws diffusion
   samples from the feedback-trigger pose (shown as a purple ghost body in
   the SMPL body views; falls back to the start pose when the base never
   violates) and clusters them (*Re-cluster* reuses cached samples at the
   currently displayed refinement level). The *Clusterer* dropdown selects the
   clustering method (see `feedback.uq.clusterer` above; initial value from the config)
   and applies on the next Generate/Re-cluster/Refine. The *Steering* dropdown
   (cg / resample / off) steers the next *Generate* toward the persona's hidden
   bounds (see `feedback.uq.steering` above; initial value from the config's
   mode, other steering knobs stay YAML-only); scoring events and any
   prompt/cost conflict warning appear in the log panel. Each cluster is
   represented by its medoid — an actual MDM sample — rather than the
   elementwise mean, exactly as `UqSelector` does for the planner and
   evaluation paths. Every
   cluster option is automatically integrated into the full corrected
   trajectory — executed history → scaled correction → comfort-only goal
   continuation — so cards show what actually happens if that option is taken:
   sample count, oracle score, full-path violation, and goal reach. Click a
   card to select it. Use *Mark wrong* on any explicitly undesirable alternatives;
   only those marked cards are used as negative contrast for cost generation, while
   unmarked non-chosen cards carry no preference signal. Selection and exclusion
   are independent: an excluded card can remain selected for inspection, but the
   workflow cannot advance until it is restored or another included card is selected.
   *Refine selected* clusters only that card's samples and
   can be used recursively; if the card has fewer samples than the requested
   cluster count, each sample becomes its own child cluster. *Back* restores the
   prior options and selection. The breadcrumb reports the current depth and
   subset size. Drag *Magnitude* to rescale (re-clusters the current subset and
   re-assembles at the new scale). Outside this tool there is no mark-wrong interaction:
   automated and simulated-user paths pass no negative clusters, so generated
   costs contrast the chosen correction only with the original reference plan.
3. **Cost generation** — runs the selected cost-generation backend (`llm`,
   `turns`, or `agent`) on the selected correction, rolls the MPC out with the
   generated cost installed from the original edited start pose, and shows the
   resulting trajectory, metrics, and cost code. Its grounded feature limits are
   overlaid on the corresponding feature graphs in blue. A *why this cost* disclosure
   shows the interpretation evidence, grounded sources, explanation, and ranking table;
   the same disclosure is retained on each committed round card. Artifacts go to
   `demo_runner_artifacts/<timestamp>_session_<persona>/<timestamp>_<backend>/`.
   The complete browser payload
   is also saved as `demo_runner_payload.json`; refreshing the browser restores
   the generated trajectories, overlays, code, and pending Apply action without
   rerunning cost generation. This refresh recovery uses the live server session;
   restarting the server still clears the pending action.

4. **Multi-round feedback** — *Commit round* records the last generated cost as a
   feedback round (goal, feedback text, trigger pose, cost, pickled eval
   state). With ≥2 committed rounds, *Combine rounds (codex)* runs the
   `CombineCostGenerator` over all rounds and installs the resulting unified
   cost, which **replaces** the per-round costs. Each committed card has a
   *Remove feedback* action; removal immediately excludes that round from future
   planning/combinations and invalidates a previously unified result. It does
   not rewind frames already executed under that feedback. Clicking *Combine rounds*
   automatically rolls the unified cost out from the initial pose. Combining also
   works between trajectories (no active trajectory): there is no pose or goal to
   demonstrate on, so the rollout, metrics, and goal status are omitted and the
   unified cost is installed when the next trajectory starts. The unified cost's
   rollout (dark cyan), penalty field, code, and per-round scores are shown
   in the panel and survive base rollouts; *Reset* clears all rounds. To
   probe pose dependence, give feedback at several goals that span the
   conditioning feature and check the unified penalty field against the
   diagonal oracle limit in the phase plot. Combine artifacts go to
   `demo_runner_artifacts/<timestamp>_session_<persona>/<timestamp>_combine/`;
   round state is written to the session's `session.json` and is restored when
   the session is resumed after a restart.
5. **Trajectory corpus** — lists every session manifest entry with its kind,
   round, goal, comfortable frame range, and optional trigger/violation. *Delete
   entry* calls `DELETE /api/corpus/<index>` and immediately re-renders the
   renumbered manifest. This edits only corpus evidence; committed round and
   unified-cost controls remain in the preceding session-context panel.

The center panel shows front/side/top SMPL body views with base or accumulated
multi-turn execution (red), optional
oracle-cost (brown), correction (green), full corrected path (teal), and
generated-cost (blue) overlays. Only the selected cluster's body and trace are shown in these views;
all cluster trajectories remain plotted on the joint-angle graphs. Visible
trajectories are translucent neutral SMPL meshes at the scrubbed frame; wrist traces turn bright red on frames that violate the hidden
bounds — with a scrubber/play control (arrow keys step, space plays) and
per-trajectory violation strips aligned under the scrubber. A console panel at
the bottom (dev mode only) streams the server's stdout live, so long stages (MPC rollouts, MDM
sampling, cost generation) show their progress. OpenAI-backed cost generation
also streams the model's opt-in reasoning summary here, and the multi-round
Codex combiner tees its user-visible agent log here while retaining the same
output in `codex.log`; raw private reasoning is not exposed. The right column plots each
joint feature over time with the persona's oracle limits shaded in red and
the generated-cost limits shaded in blue. Both limit overlays have
independent, default-on toggles. When the persona has a `coupled`
(pose-dependent) bound, a feature-vs-feature phase graph is added at the top of
the column: the conditioning feature on the x-axis, the bounded feature on the
y-axis, the pose-dependent limit as a diagonal line with its violating side
shaded, and each trajectory traced through the plane with a dot at the scrubbed
frame — so you can see the limit itself sliding as the two features co-vary.
When the generator emits grounded `terms`, the generated cost's declared limit is
drawn exactly in blue: constant bounds add a dashed threshold to the time graph,
and pose-dependent bounds add a piecewise-linear boundary with held endpoint values
and a shaded violating side to the phase graph. The parser reads the canonical
`rationale.json` grounding first and falls back to the backend's Stage 2 artifact.
The compiled cost is also sampled over a cloud of plausible poses
(executed/candidate frames plus small joint-angle perturbations), with each penalized
pose shaded by penalty magnitude. This sampled **penalty field** remains the check of
what the executable cost actually does and works for cost shapes that cannot be
expressed as a declared bound. When the compiled cost reads exactly one named joint
feature, its sampled penalty region is also shaded across that feature's time graph.

Personas are selectable before starting a session, then locked for that
session. The edit/new/delete controls remain available (the bounds editor
supports `hidden` and `coupled` bounds over the shared joint features), and
editing the active persona immediately re-detects its live trajectory trigger.
Persona bounds are also editable **directly on the graphs**: drag the red
bound lines on the per-feature time graphs (handles on the right edge) or the
two handles on a phase plot's diagonal limit line; each graph has compact
controls to add/retype/delete bounds for that feature, and the phase-plot
column has a row to add a new coupled bound for any feature pair. Violations
(red trace segments, strips) recompute live while dragging, edits save
automatically after ~0.6 s, and if a base rollout is loaded the server
re-detects the feedback-trigger frame under the new bounds without re-running
the MPC. Custom personas persist to `--personas-file`; edits to built-in
personas last until the server restarts.

**Session replay.** Every session records a beat stream as it runs (the
recorder lives in `session.py`):

```
demo_runner_artifacts/<timestamp>_session_<persona>/replay/
  index.json              # {persona, started, beats: [{kind, time, file}, ...]}
  0000_trajectory.json    # {kind, time, file, persona: <snapshot>, data: <the UI payload>}
  0001_clusters.json
  ...
```

Each beat stores the exact payload the browser received, so replay re-feeds it
through the normal render path — **no MDM, LLM, or MPC calls**. Cluster choices
and generated costs remain provisional while they are explored. When a round is
committed or applied, replay records only its accepted root-to-leaf cluster
selection path and final generated cost; discarded picks, re-clusters,
backtracking, and cost previews are omitted. Beat kinds are `trajectory`
(rollout + trigger), `oracle`, `clusters`, `pick`, `cost`, and `round`. Open the
session dropdown and press **Replay** on a saved session, then step with the
prev/next buttons in the header; **Exit replay** reloads the page. Replay is
orthogonal to the mode — demo+replay is the presentation, dev+replay reads the
same beats with the graphs and code visible — and it never touches the live
session, so one can stay parked while you replay another.

**Fork &amp; continue live.** While replaying, press **Fork &amp; continue live**
in the header to branch off. This copies the recorded session into a fresh
`<timestamp>_session_<persona>` dir, resumes the copy as the active live session
(full context — corpus, committed rounds, unified cost), and hands control back
to the live UI so you can run new manual trajectories and corrections from that
accumulated state. The original recording is left untouched, so its replay still
reads cleanly. Like resume, a fork restores context but not the ephemeral MPC
trajectory, so you continue by starting a new rollout.

Two consequences worth knowing. Only sessions recorded after this feature exists
can be replayed: MDM samples are stochastic and were never persisted, so the
clusters you rejected cannot be regenerated after the fact — they survive only
because the beat recorded them. And each beat carries its own persona snapshot,
so a replay renders under the bounds that were in force when it was recorded;
editing the persona later will not silently redraw a past demo.


## Thanks
This repository is based on [python-starter](https://github.com/tomsilver/python-starter), which is a general starter repository (not limited to research project code).

### Procedural-grounding workstream (removed)

The procedural independent-DOF grounding dataset builder, its isolated fine-tune
path and its tests were removed on 2026-09-06: the fine-tune did not reach GPT
parity and no checkpoint was promoted. The written record — `GROUNDING_RESULTS.md`
and `HANDOFF_GROUNDING.md` — was archived out of the repo the same day to
`/share/bhattacharjee/eric_data/repo_doc_archive/root_docs/`; the run artifacts stay
under `outputs/grounding_component_20260905/` and `outputs/recipe_20260906/`.

### Generate informative correction scenarios

Select reaches for fixed personas before evaluating any learned method:

```bash
uv run python evaluation/generate_scenarios.py --out-dir outputs/informative_scenarios_s17
```

`--mpc-config` (default `evaluation/conf/mpc_demo_low1.yaml`) supplies the person — its
`pose:` body and `arm:`, whose clavicle every sampled start keeps — and the planning
settings, without loading MDM. Render-only reads the config back from `selection.json`. The sampler uses 0.0025 action spread and a 600-step rollout budget.
`--personas NAME ...`, `--seed` (17), and `--max-attempts` (300 per persona) control
sampling. The output directory must be new. `--no-render` selects only;
`--render-only --out-dir <existing directory>` renders saved cases.

Starts and goal witness poses must satisfy the fixed hidden preference. Accepted
nominal reaches must reach the goal, cross the preference after 8 history frames,
and leave 40 future frames. Both counterfactual branches restart MPC with the same seed from the last strictly
comfortable frame before crossing; only the oracle receives the hidden cost. Over the 40-frame (2 s) comparison window,
nominal peak violation must exceed 0.15 rad, elbow/wrist position RMS contrast
must exceed 4 cm, and at least one bounded/conditioning feature must have 0.15 rad
RMS contrast. The oracle must move at least 5 cm, reach the same goal, and stay
within the existing 0.02 rad violation tolerance over its entire continuation.
These are explicit pilot selection criteria, not validated perceptual thresholds.

Outputs: `selection.json` records attempts and rejection reasons; each accepted
persona NPZ stores full naive/oracle paths, aligned correction windows, goal and
trigger. SMPL mesh MP4s show shared pre-trigger history, then nominal versus oracle
motion at 20 fps, with one-second holds at the trigger and end. Comparison MP4s
put nominal front/side views on the left and oracle front/side views on the right.
`*_oracle_full.mp4` additionally shows the complete corrected reach to the goal.
Inspect them for body intersections and clear corrections before using the set.
A persona with no accepted case remains in the rejection audit and has no NPZ.
This generates scenario artifacts; it does not alter the existing cost-learning
benchmark or claim improved learning results.

Generate synthetic preferences jointly with their reaches using the same acceptance
criteria and SMPL review:

```bash
uv run python evaluation/generate_scenarios.py \
  --sampled-bounds 4 --seed 23 --out-dir outputs/procedural_bounds_s23
```

`--sampled-bounds N` replaces the fixed persona list with N case slots, alternating
constant and linear coupled bounds. The sampler draws a bounded feature, upper/lower
direction, and (for coupling) another feature and a signed slope of magnitude 0.5–2.0.
It places a threshold on `f - slope*g` between a comfortable history/goal witness
and a nominal excursion. Couplings must change their threshold by at least 0.15 rad
in the proposed correction window. Bounds are drawn from elbow flexion, shoulder
elevation, abduction, and flexion; pure twist is excluded from this visual pilot.
Up to 128 cheap bound proposals are tried per reach, followed by the same matched
nominal/oracle feasibility and contrast checks. `--max-attempts` limits reaches per
case slot. Every proposed user that reaches scoring is serialized in its audit row
under `user`; rejected slots remain recorded. These are synthetic preferences,
not clinical personas, and are not automatically added to the persona registry.
