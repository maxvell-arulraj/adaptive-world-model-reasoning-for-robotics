# Test 9: closed loop in the simulator

[All tests](../README.md) · [Experiment README](../../README.md) · [Results](../../RESULTS.md) · Previous:
[test 8](../8.test_episode_replay/README.md) · Next: [test 10](../10.test_confidence_network/README.md)

**Question.** Test 8 replayed recorded states: the router answered, and the next state came from the dataset whatever
the answer was. Can the router finish the cube task when its answers drive the OGBench simulator (MuJoCo), so that
every answer shapes the next state?

**Design.** At every step the simulator state becomes the perception dict of the dataset JSON (`build_state`), the
test 8 rules turn it into the situation text, the router answers the next-action question (nine options) and, for a
move, the movement questions, the answers become one OGBench action, and the simulator executes it. A rule policy (the
test 8 labels themselves, no model) drives the same loop as the reference. Each setup has its own folder and README:

| Setup | Scene | Scripts |
|---|---|---|
| [1.classic_episode_setup](1.classic_episode_setup/README.md) | one cube, from the stored first state of a dataset episode (42 by default); the trajectory is compared with the expert's | `check_simulator.py` (no model), `closed_loop.py` |
| [2.extended_episode_setup](2.extended_episode_setup/README.md) | two cubes taken from two episodes, stacked on one target; code picks the cube to handle | `stack_two_cubes.py`, `replay_run.py` (no model) |

## Shared venv

This folder holds the simulator venv of the project, Python 3.12: the router pins of the experiment (torch,
transformers, bitsandbytes, accelerate, the OpenJev clone in editable mode, fla-core), the simulator (`ogbench` 1.2.1,
`mujoco` 3.6.0, `gymnasium` 1.2.3) and the dataset readers (`h5py`, `hdf5plugin` for the compressed frames). Tests 10
to 14, experiment 5, `model-adaptive-world-model`, `model-comparison` and `model-continuous-policy-network` run in it
too. [requirements.txt](requirements.txt) lists the top-level packages and
[requirements-freeze.txt](requirements-freeze.txt) the exact versions installed. The OpenJev clone
(`original-openjev/`, Setup section of the [experiment README](../../README.md)) must exist first, since
`requirements.txt` installs it from `../../original-openjev`. From the experiment folder:

```bash
# Command Breakdown:
# cd tests/9.test_closed_loop     -> move into this test folder; the editable path ../../original-openjev in
#                                    requirements.txt is relative to it
# uv venv                         -> create a new virtual environment with uv
#   --python=3.12                 -> built on Python 3.12
#   .venv                         -> in the folder .venv/ here (git-ignored)
# uv pip install                  -> install packages with the pip interface of uv
#   --python .venv/bin/python     -> into the venv whose interpreter is .venv/bin/python (no activation needed)
#   -r requirements.txt           -> every package listed in requirements.txt: the router pins, the OpenJev clone in
#                                    editable mode, the simulator and the dataset readers
cd tests/9.test_closed_loop
uv venv --python=3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Inputs

- The OGBench dataset `cube_single_expert.h5`, read from `$STABLEWM_HOME/datasets/ogbench/` (default:
  `datasets/stablewm-data/datasets/ogbench/` at the repository root).
- OpenJev-4B in the Hugging Face cache (Setup section of the [experiment README](../../README.md)), for router runs.
- The expert records of each episode (`episode-<id>_steps.json`, git-ignored): episode 42 in the test 8 folder and
  episodes 43 to 70 in its `holdout/`, rebuilt from the dataset with `extract_episode.py`
  ([test 8 README](../8.test_episode_replay/README.md)). Later tests also read episodes prepared by experiment 5
  (Setup section of the [experiment 5 README](../../../5.router-confidence-network/README.md)).

## How to run

Every script runs from this folder with headless rendering, for example:

```bash
# Command Breakdown:
# MUJOCO_GL=egl                   -> set for this command only: MuJoCo renders off-screen through EGL (NVIDIA
#                                    driver), so no display is needed
# .venv/bin/python                -> the Python interpreter of the shared venv
# 1.classic_episode_setup/closed_loop.py
#                                 -> one closed-loop run of setup 1 (episode 42 by default)
#   --policy openjev              -> the router drives the loop (rules: the rule policy, no model)
MUJOCO_GL=egl .venv/bin/python 1.classic_episode_setup/closed_loop.py --policy openjev
```

The options and outputs of each setup are in its README. All outputs (run folders, frames, logs, simulator checks)
are git-ignored and recreated by the scripts. Results: [RESULTS.md](../../RESULTS.md).
