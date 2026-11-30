# System 1 router: OpenJev-4B in 4-bit

This experiment checks whether **OpenJev-4B**, an open 4B-parameter decision model, can act as the System 1 router
of the OGBench cube task. The router reads a situation text built from the robot state and answers typed questions
about the next action: which action, then along which axes, in which direction and how far. The model is released in
bf16 (8.4 GB on disk), so it is loaded in **4-bit** to fit an 8 GB GPU. Fourteen numbered tests take it from loading
the model to a closed loop in the OGBench simulator. The question is the same as in the
[Laya experiment](../1.system-1-model-router-laya/README.md), with a much larger model.

Results: [RESULTS.md](RESULTS.md)

| Piece | Role | Source |
|---|---|---|
| OpenJev | Python library (`openjev`) and HTTP server. Answers typed questions (`choice`, `noul` = yes/no, `score` = ordered levels) about a free-text `state` in one forward pass, with no text generation. MIT. | https://github.com/ejhshen/OpenJev |
| OpenJev-4B | The checkpoint: text backbone of Qwen3.5-4B (32 layers: 8 full-attention, 24 linear-attention) plus a small option-set interactor and decision head (36 MB, fp32). MIT. | https://huggingface.co/shenjunhao/OpenJev-4B |

The runtime pins `transformers==5.12.1` and needs `fla-core` (Triton kernels for the linear-attention layers) and
Python 3.11+. Only the backbone is quantized (NF4); the decision head stays in fp32, as released. `calibration.json` of
the release says `temperature 1.0, fitted: false`: the probabilities are raw softmax outputs, and OpenJev's
`confidence` is a normalized entropy, not a calibration guarantee.

## Setup

Commands run from this folder. Needed: Python 3.11+ (3.12 here), [uv](https://docs.astral.sh/uv/), an NVIDIA GPU
with CUDA and about 8 GB of memory (the tests ran on an RTX 2000 Ada Laptop GPU), about 8.5 GB of disk for the
checkpoint and 6 GB for the experiment venv (`.venv/`, git-ignored).

**Venv, Hugging Face cache and download.** `hf download` and every router run use the cache named by `HF_HOME` /
`HUGGINGFACE_HUB_CACHE`; the scripts read the model with `local_files_only=True` and never download. When the
environment points these variables at another cache (some editors and job launchers do), point them back at the cache
that holds OpenJev-4B before any router run, as below (`run_stage12.sh`, `run_stage14.sh` and the router loop of
experiment 5 do it themselves). The tests used snapshot `7236cd173fd47019511336bd0491d575d2ae1ac3`.

```bash
# Command Breakdown:
# export HF_HOME=$HOME/.cache/huggingface -> root folder of the Hugging Face files (the default location), set for this
#                                            shell and every program it starts
#   HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub -> the hub cache inside it, where the model is stored and read
# uv venv --python=3.12 .venv       -> create the experiment venv in .venv/ with Python 3.12
# source .venv/bin/activate         -> activate it in this shell, so python, uv pip and hf use it
# uv pip install huggingface_hub    -> the Hugging Face hub library, which provides the `hf` command
# hf download shenjunhao/OpenJev-4B -> download the whole checkpoint repository into that cache; a partial download
#                                      (--include / --exclude) is refused later by the offline lookup of the runtime
export HF_HOME=$HOME/.cache/huggingface HUGGINGFACE_HUB_CACHE=$HOME/.cache/huggingface/hub
uv venv --python=3.12 .venv
source .venv/bin/activate
uv pip install huggingface_hub
hf download shenjunhao/OpenJev-4B
```

**4-bit loading and the OpenJev runtime.** [openjev_4bit.py](openjev_4bit.py) holds the whole adaptation:
`bnb_config()` (NF4 weights, bf16 compute, double quantization of the per-block scales), `load_backbone_4bit()`
(only the backbone, quantized while it is read, straight onto the GPU; test 1) and `patch_openjev()`. OpenJev's loader
calls `Qwen3_5TextModel.from_pretrained(...)` and then `.to(device)`, which Transformers refuses on a 4-bit model; the
patch wraps `from_pretrained` to add the quantization config and a GPU `device_map`, and turns the following
`.to(device)` into a no-op. The OpenJev clone in `original-openjev/` (git-ignored) stays unmodified.

```bash
# Command Breakdown:
# uv pip install torch "transformers==5.12.1" bitsandbytes accelerate
#                                  -> PyTorch with its CUDA libraries, the Transformers version pinned by OpenJev (quotes
#                                     keep the shell from reading "=="), the NF4 kernels, and the device_map placement
# git clone <url> original-openjev -> clone the OpenJev repository into original-openjev/
# git -C original-openjev checkout e279c44 -> the commit the tests used (-C runs git inside that folder)
# uv pip install -e "original-openjev[serve]" -> editable install of the clone (imports read its src/, no copy), with
#                                     the "serve" extra (fastapi and uvicorn for the HTTP server)
# uv pip install "fla-core==0.5.2" -> the linear-attention kernels; upstream asserts this exact version
# SNAP=$(ls -d .../snapshots/*)    -> store the path of the cached snapshot folder (${VAR:-default}: the default cache
#                                     when HUGGINGFACE_HUB_CACHE is not set in this shell)
# python -m openjev.cli validate-artifact "$SNAP" -> upstream check of the checkpoint: manifest, file hashes, config
uv pip install torch "transformers==5.12.1" bitsandbytes accelerate
git clone https://github.com/ejhshen/OpenJev.git original-openjev
git -C original-openjev checkout e279c44
uv pip install -e "original-openjev[serve]"
uv pip install "fla-core==0.5.2"
SNAP=$(ls -d "${HUGGINGFACE_HUB_CACHE:-$HOME/.cache/huggingface/hub}"/models--shenjunhao--OpenJev-4B/snapshots/*)
python -m openjev.cli validate-artifact "$SNAP"
```

[requirements.txt](requirements.txt) lists the top-level packages and [requirements-freeze.txt](requirements-freeze.txt)
every installed version. The Transformers warning `The fast path is not available ... causal-conv1d` is expected:
upstream keeps the short convolution in PyTorch and uses `fla-core` only for the gated delta rule.

**Query script.** [ask_openjev.py](ask_openjev.py) applies the patch, loads the engine and prints the selected option,
its probability and the full distribution. Imported: `load_engine()` once, then `ask(engine, state, question, options,
qtype)` per question, which returns `selected`, `probability`, `probabilities`, `confidence` and `model_seconds` (tests
3 to 7 use this path). The first call compiles the `fla-core` Triton kernels, so a router should send a dummy request
first.

```bash
# Command Breakdown:
# .venv/bin/python ask_openjev.py  -> run the query script with the experiment venv's Python
#   --state "..."                  -> free-text (or JSON) description of the situation
#   --question "..."               -> the question asked about the state
#   --options "near=..." "far=..." -> the allowed options; "name=description" adds a description
#   --type choice|noul|score       -> optional (default choice): noul = yes/no without options, score = ordered levels
#   --execution-mode expanded|shared_prefix|auto -> optional (default expanded); shared_prefix computes the state once
#   --json                         -> optional: print the result as JSON only
.venv/bin/python ask_openjev.py --state "The gripper is 10 cm above the cube." \
  --question "How far is the cube from the gripper?" --options "near=closer than 11 cm" "far=farther than 11 cm"
```

**Simulator venv and data.** Tests 9 to 14, the router loop of experiment 5 and the later systems share one venv,
`tests/9.test_closed_loop/.venv`: the router pins above plus the OGBench simulator (`ogbench`, `mujoco`, `gymnasium`)
and the dataset readers (`h5py`, `hdf5plugin`); its install is in the [test 9 README](tests/9.test_closed_loop/README.md).

## Tests

Index with the shared conventions, the setup and scripts of each test, and the untracked inputs of tests 8 to 14
(dataset file, stage 8 records): [tests/README.md](tests/README.md).

| # | Question | README |
|---|---|---|
| 1 | Does the Qwen3.5 backbone fit on the 8 GB GPU in 4-bit NF4 and run a forward pass? | [test 1](tests/1.test_load_4bit/README.md) |
| 2 | Does the unmodified OpenJev `DecisionEngine` run through the 4-bit patch and answer the upstream example? | [test 2](tests/2.test_engine_4bit/README.md) |
| 3 | Can the model judge simple robot states, from non-spatial questions to 3-D pick-and-place states? | [test 3](tests/3.test_simple_use_case/README.md) |
| 4 | Which single move brings the gripper closest to the cube, under which wording; then diagonals, chains of sub-questions, obstacles? | [test 4](tests/4.test_3d_distance/README.md) |
| 5 | Can it pick the next pick-and-place phase from a goal and a current situation, then move toward the named object? | [test 5](tests/5.test_pick_place/README.md) |
| 6 | Same with diagonal moves and tracked margins: how should unclear situations reach the world-model planner? | [test 6](tests/6.test_pick_place_diag/README.md) |
| 7 | When the move itself is unclear, should the model or the code call the path computer? | [test 7](tests/7.test_pick_place_path/README.md) |
| 8 | How does the router answer on real dataset episodes, and which question design and wording to keep? | [test 8](tests/8.test_episode_replay/README.md) |
| 9 | Can the router drive the OGBench simulator in a closed loop, with one cube and with two stacked cubes? | [test 9](tests/9.test_closed_loop/README.md) |
| 10 | What does the confidence network of experiment 5 do when it judges every router answer in that loop? | [test 10](tests/10.test_confidence_network/README.md) |
| 11 | Do step options of 0.5, 1 and 2 cm, none of them saturating the action, work in the loop? | [test 11](tests/11.test_step_options/README.md) |
| 12 | Do rewritten step and axes questions fix the router's use of those options? | [test 12](tests/12.test_step_wording/README.md) |
| 13 | Does a margin at the edge of "high" stop the rules from flipping between lifting and carrying? | [test 13](tests/13.test_rule_margin/README.md) |
| 14 | What do the round 3 and round 4 networks of experiment 5 do in the resulting loop, in shadow mode and applied? | [test 14](tests/14.test_intervention_network/README.md) |

## Code used by later folders

`ask_openjev.py`, `openjev_4bit.py` and the code of tests 8, 9, 11, 12 and 13 stay unchanged, because later folders
import them:

- [Experiment 5](../5.router-confidence-network/README.md): its router loop `4.training-round-3/rollout_loop.py` (the
  "stage 13" loop) imports `ask_openjev.py` and the code of tests 8, 9 and 13 (which installs tests 11 and 12);
  `confidence_net.py` imports `extract_episode.py` of test 8, and `prepare_episodes.py` runs it.
- [model-adaptive-world-model](../../model-adaptive-world-model/README.md): the adaptive reasoning system runs the router
  through that loop (the loop of test 14), with the simulator venv of test 9.
- [model-comparison](../../model-comparison/README.md): runs every compared model through the adaptive reasoning system, same venv.
- [Experiment 3](../3.system-1-model-router-semif/README.md) (SemIf): its test 7 keeps the case and log format of
  test 7 here, so that `compare_with_openjev.py` compares the two models case by case.
