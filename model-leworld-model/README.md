# LeWorld Model (LeWM)

The world model of the project's computed path, from the upstream repository https://github.com/lucas-maes/le-wm.
The adaptive reasoning system ([model-adaptive-world-model](../model-adaptive-world-model/README.md)) imports its `jepa.py` and
`module.py` from the clone and plans with CEM toward goal frames; the model comparison runs LeWM + CEM alone as the
`lewm` controller.

This folder tracks only this README and the dependency lists. The clone (`original-lewm/`) and the venv (`.venv/`) are
git-ignored and built locally.

## Setup

From the repository root:

```bash
# Command Breakdown:
# git clone <upstream> model-leworld-model/original-lewm -> the upstream code, into the git-ignored original-lewm/
# git -C model-leworld-model/original-lewm checkout 8edfeb3 -> the commit used for the results (-C runs git in the clone)
# cd model-leworld-model                     -> the venv is created in this folder (.venv/, git-ignored)
# ~/.local/bin/uv venv --python=3.10 .venv  -> a Python 3.10 venv
# ~/.local/bin/uv pip sync requirements-freeze.txt --python .venv/bin/python
#                                           -> install exactly the tested versions (requirements.txt lists the
#                                              top-level pins with the reason for each)
# ~/.local/bin/uv tool install 'huggingface_hub==2.2.0'
#                                           -> the hf command line tool in its own environment, so it does not
#                                              conflict with the huggingface-hub pin of the venv
git clone https://github.com/lucas-maes/le-wm.git model-leworld-model/original-lewm
git -C model-leworld-model/original-lewm checkout 8edfeb3
cd model-leworld-model
~/.local/bin/uv venv --python=3.10 .venv
~/.local/bin/uv pip sync requirements-freeze.txt --python .venv/bin/python
~/.local/bin/uv tool install 'huggingface_hub==2.2.0'
```

The adaptive reasoning system and the comparison run LeWM inside the shared simulator venv of the OpenJev tests; this venv
serves the upstream evaluation below.

## Checkpoint

The pretrained LeWM checkpoint of the OGBench cube task comes from the Hugging Face repository
[`quentinll/lewm-cube`](https://huggingface.co/quentinll/lewm-cube), which also hosts the dataset (download steps in
the [root README](../README.md)). It goes where `policy=cube/lewm_object` resolves it:

```bash
# Command Breakdown:
# hf download quentinll/lewm-cube weights.pt config.json -> the two files of the pretrained model
#   --local-dir "$STABLEWM_HOME/checkpoints/cube/lewm_object" -> the folder the code reads
hf download quentinll/lewm-cube weights.pt config.json --local-dir "$STABLEWM_HOME/checkpoints/cube/lewm_object"
```

## First simulation (upstream evaluation)

```bash
# Command Breakdown:
# cd model-leworld-model/original-lewm      -> the clone (from the repository root)
# ../.venv/bin/python eval.py --config-name=cube -> the upstream evaluation of the cube task with the LeWM venv
#   policy=cube/lewm_object                 -> the pretrained planner downloaded above
#   eval.num_eval=1                         -> number of evaluation episodes
cd model-leworld-model/original-lewm
../.venv/bin/python eval.py --config-name=cube policy=cube/lewm_object eval.num_eval=1
```

Results go to `$STABLEWM_HOME/cube/`: one rollout video per episode (`env_<n>.mp4`) and a summary in
`ogb_cube_results.txt`. The success rate of that summary checks only the cube position (within 4 cm of the goal cube,
gripper ignored), so a start where the cube already sits at its goal counts as a success before any action: with
seed 42, 4 of 10 starts are of this kind.

## Troubleshooting

`pygame` binary-extension error at render time: reinstall it with
`~/.local/bin/uv pip install --python .venv/bin/python --reinstall --no-deps pygame==2.6.1`.
