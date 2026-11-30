# Model router: Laya

This experiment checked whether **Laya**, a small typed-decision model, can act as the "router" of the cube task: read
one perception state (format of [experiment 4](../4.test-scripts/2.episode-to-3dperception-convertion/README.md)) and
pick the next robot action with a calibrated probability. One test asks it to judge a gripper-cube distance. Laya was
replaced by the OpenJev-4B router of [experiment 2](../2.system-1-model-router-openjev/README.md), a much larger model.

## 1. What Laya is

Python library and HTTP server `laya-serve` (Apache-2.0, https://github.com/NandhaKishorM/laya): `POST /v1/systemone`
answers typed questions (`choice`, `score`, `noul` = yes/no) about a free-text `state` in one forward pass (~33-40 ms on a T4).

## 2. Install

Requirements: Python 3.10+, [uv](https://docs.astral.sh/uv/), up to ~2.3 GB of disk for the checkpoints and, optionally,
a GPU. [requirements-freeze.txt](requirements-freeze.txt) lists the exact versions of the run (`laya` 0.4.11).

```bash
# Command Breakdown:
# cd experiments/1.system-1-model-router-laya -> move into this experiment folder (path from the repository root)
# uv venv --python=3.10 .venv  -> create a virtual environment (uv venv) with Python 3.10 (--python=3.10) in .venv/,
#                                 inside this folder (git-ignored)
# source .venv/bin/activate    -> run the venv's activation script in this shell, so python and laya-serve come from it
# uv pip install "laya[serve]" -> install (uv pip install) the laya package with its "serve" extra (the laya-serve HTTP
#                                 server); the quotes stop the shell from expanding the square brackets
cd experiments/1.system-1-model-router-laya
uv venv --python=3.10 .venv
source .venv/bin/activate
uv pip install "laya[serve]"
```

## 3. Start the server

```bash
# Command Breakdown:
# LAYA_HOST=127.0.0.1 -> listen only on this machine (the default 0.0.0.0 would expose the server on the network)
# LAYA_PORT=8000      -> TCP port of the HTTP API (8000 is the default)
# LAYA_MODELS=english -> load only the English checkpoint `laya` (ModernBERT-large, 421M parameters, 512-token context)
# LAYA_DEVICE=cuda    -> run on the NVIDIA GPU, or cpu without one (default: the first of CUDA, MPS, XPU and CPU found)
# laya-serve          -> start the HTTP server (the variables before it apply to this process only) in its own terminal,
#                        venv active; it is ready at "Uvicorn running on http://127.0.0.1:8000" (~45 s on a first start
#                        with the download); a start-up RuntimeWarning about choice questions with 11+ options is harmless
LAYA_HOST=127.0.0.1 LAYA_PORT=8000 LAYA_MODELS=english LAYA_DEVICE=cuda laya-serve
```

## 4. Simple use case: judging a gripper-cube distance

The state is one-dimensional, the gripper being straight above the cube: "The cube rests on the table directly below
the robot gripper. The gripper is 10 cm above the cube." [test_simple_use_case.py](tests/1.test_simple_use_case/test_simple_use_case.py)
sends 495 requests: nine heights from 2 to 50 cm, thresholds of 11 and 20 cm, five state phrasings, and three question
types (`noul` with four phrasings, one of them negated; `choice` near / far; `score` over five distance bins).

```bash
# Command Breakdown:
# .venv/bin/python -> the venv's Python (the full path works without activating the venv); run from this folder
#   -I             -> isolated mode: ignore PYTHON* environment variables and the current folder when importing
#   tests/1.test_simple_use_case/test_simple_use_case.py -> the test script (Python standard library only)
#   --url URL      -> optional, base URL of laya-serve on another host or port (default http://127.0.0.1:8000)
.venv/bin/python -I tests/1.test_simple_use_case/test_simple_use_case.py
```

## Results and omitted logs

- Laya reacts to the distance, but the outcome depends almost entirely on the phrasing (chance level 50 %): "Is the
  gripper more than T cm away from the cube?" scores 95.6 %, "less than T cm away" 74.4 %, "Is the cube within T cm of
  the gripper?" 42.2 % (a confident "no" at every height) and "Can it grasp the cube now?" 34.4 %.
- The near / far `choice` scores 92.2 % (100 % with the short and "distance is" states): p(near) ≈ 0.80 below 11 cm and
  ≈ 0.10 above. Placing the distance in one of five bins (`score`) is close to random: 26.7 % (chance level 20 %).
- A router that only works with one specific phrasing is fragile, so Laya is not reliable as is for the cube task.

The run log is not in the repository; the script recreates it next to itself (`test_simple_use_case_<timestamp>.log`).
