# Fast LeWorld Model (Fast-LeWM)

A faster variant of LeWM from the upstream repository https://github.com/Yuntian-Gao/Fast-LeWorldModel. The model
comparison uses it as the `fast_lewm` controller (fast LeWM + CEM) and in the short-task replay evaluation: the
comparison process starts [`../model-comparison/fast_lewm_server.py`](../model-comparison/fast_lewm_server.py) with
the Python of this folder's venv and exchanges plans with it through a pipe.

This folder tracks only this README and `requirements-freeze.txt`. The upstream clone (`original-fast-leworld-model/`)
and the venv (`.venv/`) are git-ignored and built locally.

## Setup

From the repository root:

```bash
# Command Breakdown:
# git clone <upstream> model-fast-leworld-model/original-fast-leworld-model
#                                   -> the upstream code; fast_lewm_server.py imports jepa.py / module.py from this folder
# git -C <clone> checkout 2fc3bca   -> the commit used for the results (-C runs git inside the clone)
# cd model-fast-leworld-model       -> the venv is created in this folder (.venv/, git-ignored)
# ~/.local/bin/uv venv --python=3.10 .venv -> a Python 3.10 venv (the upstream project targets Python 3.10)
# ~/.local/bin/uv pip sync requirements-freeze.txt --python .venv/bin/python
#   --extra-index-url https://download.pytorch.org/whl/cu128 -> index of the CUDA 12.8 builds of torch
#   --index-strategy unsafe-best-match -> take each pinned version from whichever index has it
#                                     -> installs exactly the packages of the venv used for the results
git clone https://github.com/Yuntian-Gao/Fast-LeWorldModel.git model-fast-leworld-model/original-fast-leworld-model
git -C model-fast-leworld-model/original-fast-leworld-model checkout 2fc3bca
cd model-fast-leworld-model
~/.local/bin/uv venv --python=3.10 .venv
~/.local/bin/uv pip sync requirements-freeze.txt --python .venv/bin/python --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
```

The upstream installation (conda and the `requirements.txt` of the clone) works as well; MuJoCo must stay below 3.12
(3.6.0 is used here), as the upstream README explains.

## Checkpoint

The pretrained checkpoint for the OGBench cube task comes from the Hugging Face repository
[`naiverer/fast-leworldmodel`](https://huggingface.co/naiverer/fast-leworldmodel). The server reads it from
`$STABLEWM_HOME/checkpoints/fast-lewm/` (default `STABLEWM_HOME`: `datasets/stablewm-data/` at the repository root,
see the [root README](../README.md)):

```bash
# Command Breakdown:
# hf download <repo> <file>          -> download one file of a Hugging Face model repository
#   naiverer/fast-leworldmodel Fast-lewm_ogb_object.ckpt -> the repository and the cube-task checkpoint
#   --revision f95379fe193c8bfc6a59c9d8437d5052bd72ff71  -> the revision used for the results
#   --local-dir "$STABLEWM_HOME/checkpoints/fast-lewm"   -> where fast_lewm_server.py looks for it
hf download naiverer/fast-leworldmodel Fast-lewm_ogb_object.ckpt --revision f95379fe193c8bfc6a59c9d8437d5052bd72ff71 --local-dir "$STABLEWM_HOME/checkpoints/fast-lewm"
```

## Use

No command is run in this folder: the `fast_lewm` lane of [the model comparison](../model-comparison/README.md)
(`run_compare.py --models fast_lewm`) and its replay scripts start the server themselves. The action normalizer is
shared with LeWM (`model-adaptive-world-model/config/lewm_action_stats.json`).
