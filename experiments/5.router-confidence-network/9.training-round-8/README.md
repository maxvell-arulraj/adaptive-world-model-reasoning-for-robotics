# Round 8: a disturbance at every new grasp, run labels and held-out sets

In round 7 ([8.training-round-7](../8.training-round-7/README.md)) the disturbance acted only on the first grasp, and
the router usually succeeded on the next try. Round 8 brings the disturbance back at every new grasp, so the router
faces several bad tries in a row, aiming at longer failure chains and more slow failures (a whole window without
progress). It also adds one label per run for error analysis and the held-out sets that round 9 scores on; no network
is trained in this round.

## Design

* **Repeats** ([families_v8.py](families_v8.py)): a round 7 setup makes the first bad grasp; each repeat waits until
  the router's next try has failed and the router comes back to the cube with open fingers, then disturbs again:
  `pad_nudge` shifts the cube along the finger pads as the fingers start closing, `pre_close_shift` shifts it in any
  direction while the open gripper is at the cube. A shift is a state change, not an executed step, so decision
  windows are not cut, and labels v5.0 attribute no error to the router within three steps of it.
* **Setups** (full table in the docstring of `families_v8.py`): repeated setups `*_repeat` (1, 2, 3 or 5 repeats);
  strong twist `twist_*` (28 to 40 degrees, cube at the pad edge, 0 to 3 repeats); `slip_grasp`; a router close 0.6 to
  1.2 cm too high (`high_router_close_*`); undisturbed `nominal_*`. Every repeat draws its own shift and direction.
  Each family states the splits it may enter: the two-cube versions of the repeated and strong-twist setups and
  `nominal_first` go only to the synthetic held-out set (a `setup_check` manifest may try them on training scenes;
  its runs never enter a dataset).
* **Run labels** (`run_labels.py`): one row per run with the setup and kind of bad grasp, what the robot did (tries,
  failed grasps, retry chains, task finished) and how the round 6 detectors read it, summed up as `invalid_setup`,
  `no_failed_grasp`, `recovered`, `true_failure_fast` (immediate errors only) or `true_failure_slow` (a whole window
  without progress). Test and held-out runs are labelled only with `--open-held-out`.
* **Trials** try every new setup on training scenes and are judged by `trial_report_v8.py` (against the round 7
  baseline) and `trial3_report.py`, with pass rules fixed before each trial (listed in their docstrings). Tracked
  manifests: `trial`, `trial_stack` (setup check), `trial2`, `trial3`, the sets below, and `night1` (dry runs only;
  round 9 rebuilt and ran that batch), with their allocations and rejected setups.
* **Held-out sets** (scored in round 9): (1) `heldout_synth2`, two-cube scenes on episodes 98 to 100 (never in
  `split_v6`) with both cubes and the target moved to a synthetic layout (`clutter`, `near_stack` or `corners`) inside
  the box of start positions of episodes 0 to 97 ([layout/bounds.json](layout/bounds.json), from `layout_bounds.py`),
  using setups no training run has plus undisturbed grasps; (2) the test split of `split_v6`; (3) stuck runs from any
  split (two cubes, a never-fixed chain of 3 or more tries). `heldout_synth` served as a pilot for the mix;
  `heldout_final` (final pool, episodes 101 to 130) stays closed: `count_closed.py` counts it without reading outcomes.

## Scripts

| Script | Role |
|---|---|
| `families_v8.py`, `sources_v8.py`, `layout_bounds.py` | setups, allowed splits; runs of rounds 3 to 8; layout box |
| `make_manifest_v8.py`, `prepare_manifest.py`, `collect_rejected.py` | manifest; dry runs until every setup is valid |
| `generate_v8.py` | the round 7 generator plus synthetic layouts and outcome-free logs for closed splits |
| `run_labels.py`, `check_repeats.py`, `count_closed.py` | run labels; repeats planned and fired; closed-set counts |
| `trial_report_v8.py`, `trial3_report.py` | trial reports with the fixed pass rules |
| `run_trial.sh`, `run_step2.sh`, `run_trial3.sh`, `run_night_batch.sh` | trials 1, 2 and 3; one volume batch |
| `checks/run_checks.py` | 9 focused unit checks (setups, manifests, layouts, rejected scenes, closed logs) |

## How to run

From the experiment folder. Router runs need the simulator venv of the OpenJev tests and the router model in the
Hugging Face cache (see [../README.md](../README.md)); the `run_*.sh` scripts set the rendering and cache variables
themselves. The run labels also read the round 3, 5 and 7 trajectories, so those are regenerated first.

```bash
# Command Breakdown:
# nohup bash 9.training-round-8/<script>.sh -> run a round 8 pipeline that keeps going after the terminal closes
#   run_trial.sh                             -> trial 1 (trial, trial_stack), repeats fired, reports (about 1 hour)
#   run_step2.sh                             -> trial 2, its report, the pilot held-out sets, labels (about 3 hours)
#   run_trial3.sh                            -> trial 3, labels, its report, checks (about 1 hour)
#   > 9.training-round-8/<script>.out 2>&1  -> send output (>) and errors (2>&1) to that log file
# MUJOCO_GL=egl                              -> off-screen MuJoCo rendering
# ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python -> simulator venv (MuJoCo, OGBench)
# 9.training-round-8/generate_v8.py --manifest heldout_synth2 -> router runs of held-out set 1 into runs/heldout_synth2/
# .venv/bin/python 9.training-round-8/run_labels.py -> one label per run into labels/run_labels_<name>.csv
#   --name heldout_synth --splits heldout_synth -> output name and split: the synthetic two-cube runs
#   --open-held-out                          -> allow a held-out split (refused without it)
# .venv/bin/python 9.training-round-8/checks/run_checks.py -> the focused checks (unittest; reads only)
nohup bash 9.training-round-8/run_trial.sh > 9.training-round-8/run_trial.out 2>&1
nohup bash 9.training-round-8/run_step2.sh > 9.training-round-8/run_step2.out 2>&1
nohup bash 9.training-round-8/run_trial3.sh > 9.training-round-8/run_trial3.out 2>&1
MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 9.training-round-8/generate_v8.py --manifest heldout_synth2
.venv/bin/python 9.training-round-8/run_labels.py --name heldout_synth --splits heldout_synth --open-held-out
.venv/bin/python 9.training-round-8/checks/run_checks.py
```

## Outputs

Everything is written inside this folder and is not tracked (git-ignored): `runs/`, `runs_dry/`, `labels/`, `trial/`,
`closed/`, `logs/` and the `*.out` logs. Round 9 reads the trial runs (training data), `runs/heldout_synth2/` and
`labels/run_labels_heldout_synth.csv` (held-out set 1). The original `heldout_synth2` set is the first 66 of the 120
variants of its manifest (its generation was stopped early). The 9 checks run on the tracked manifests.

Results of this round: [../RESULTS.md](../RESULTS.md).
