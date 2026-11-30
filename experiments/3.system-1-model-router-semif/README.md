# Model router: SemIf with Qwen3.5-4B (4-bit)

This experiment checked whether **SemIf** can act as the "router" of the cube task, and whether it is faster than
OpenJev's `shared_prefix` mode on the same decisions ([experiment 2](../2.system-1-model-router-openjev/README.md),
test 7: 733 ms per case, 404 ms for the next action, 758 ms for the 7 movement questions). SemIf
(https://github.com/TheoLeeCJ/SemIf, MIT; formerly named OpenJev, but a different code base from that of experiment 2)
reads the probability of each option from the next-token logits of the stock [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
after one forward pass (the option letters A, B, C...), with no text generation, while OpenJev-4B uses a trained
option-set interactor and decision head (36 MB, fp32) on a Qwen3.5-4B backbone. Both run in 4-bit NF4, same settings.

**Outcome against OpenJev:** SemIf is faster than OpenJev-4B and as accurate on the next action, but less accurate on the
movement questions, even with prompts reworded for it, so OpenJev-4B stayed the router.

## Setup

Requirements: Python 3.11+ (3.12 used), [uv](https://docs.astral.sh/uv/), about 9 GB of disk for the model and 6 GB
for the venv, and an NVIDIA GPU with 8 GB (an RTX 2000 Ada Laptop GPU in these runs). The SemIf clone (`original-semif/`)
and the venv (`.venv/`) are built in this folder and git-ignored. [requirements.txt](requirements.txt) lists the
top-level packages, [requirements-freeze.txt](requirements-freeze.txt) the exact versions.

```bash
# Command Breakdown:
# cd experiments/3.system-1-model-router-semif -> move into this experiment folder (path from the repository root)
# git clone <SemIf URL> original-semif -> copy the SemIf repository into original-semif/ (with its history)
# git -C original-semif checkout 23cf1f3 -> the commit the runs used (-C runs git inside the clone)
# uv venv --python=3.12 .venv   -> create a virtual environment (uv venv) with Python 3.12 (--python=3.12) in .venv/
# uv pip install --python .venv/bin/python -> install packages into that venv (--python names its interpreter)
#   torch==2.10.0 ... pytest==8.4.2 -> the ten versions pinned by original-semif/requirements.txt: torch (PyTorch),
#     transformers (model code), accelerate (weight placement), safetensors (weight files), huggingface-hub (downloads,
#     provides the hf command), tokenizers, sentencepiece and protobuf (tokenization), numpy (arrays), pytest (tests)
#   bitsandbytes==0.50.2        -> 4-bit NF4 quantization; not a SemIf dependency, needed for the 8 GB GPU
#   fla-core==0.5.2             -> Flash Linear Attention kernels, as in experiment 2 (else a much slower PyTorch path)
#   --no-deps -e original-semif -> (second install) SemIf itself as an editable install (-e: imports read the clone,
#                                 nothing is copied), without its dependencies (--no-deps: installed just before)
# .venv/bin/hf download Qwen/Qwen3.5-4B -> with the venv's hf command, download the model (8.8 GB) to the Hugging Face cache
#   --revision 851bf6e8...      -> the commit pinned in original-semif/manifests/models.json; SemIf refuses a remote
#                                 model without a pinned commit
cd experiments/3.system-1-model-router-semif
git clone https://github.com/TheoLeeCJ/SemIf.git original-semif
git -C original-semif checkout 23cf1f3
uv venv --python=3.12 .venv
uv pip install --python .venv/bin/python torch==2.10.0 transformers==5.17.0 accelerate==1.12.0 safetensors==0.8.0 huggingface-hub==1.31.0 tokenizers==0.23.2 numpy==2.2.6 sentencepiece==0.2.1 protobuf==7.36.1 pytest==8.4.2 bitsandbytes==0.50.2 fla-core==0.5.2
uv pip install --python .venv/bin/python --no-deps -e original-semif
.venv/bin/hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
```

## Scripts

- [semif_4bit.py](semif_4bit.py): SemIf's loader has no argument for a quantization config, so this module patches
  `Qwen3_5ForCausalLM.from_pretrained` at runtime to add the NF4 config of the OpenJev experiment (the clone stays
  untouched). It also raises unless the linear-attention layers run on fla-core, since a silent fallback to a slower
  PyTorch path would make the latency comparison meaningless.
- [goal_prefix.py](goal_prefix.py): SemIf's own caches hit only when the whole state is the same, so this module caches
  the fixed goal once at start-up and copies that cache for each request, where only the situation changes.
- [ask_semif.py](ask_semif.py): one question about a state with a closed set of options, with the interface of
  `ask_openjev.py` (experiment 2); SemIf only has a categorical readout, so `noul` (yes/no) and `score` are choices.

```bash
# Command Breakdown:
# .venv/bin/python ask_semif.py -> run the tool with the venv's Python, from this folder
#   --state "..." --question "..." -> the situation, as free text (or JSON), and the question asked about it
#   --options ...    -> the allowed options; "name=description" adds a description (a final \ continues the line)
# Optional: --type choice|noul|score (question type, default choice), --json (JSON output only), --execution-mode
#   direct|serial (SemIf's path: a full forward pass, or a cache reused for an identical state; default direct)
.venv/bin/python ask_semif.py \
  --state "The gripper is 10 cm above the cube." \
  --question "How far is the cube from the gripper?" \
  --options "near=closer than 11 cm" "far=farther than 11 cm"
```

## Results and omitted logs

- With the prompts tuned for OpenJev and the goal cached, a case takes 462 ms against 733 ms and the next action stays
  at 100 %, but the axes question falls from 100 % to 34.6 % ([test 7](tests/7.test_pick_place_path/README.md)).
- Rewording for SemIf helps a lot ([test 4](tests/4.test_simple_use_case_wording_tuning/README.md),
  [test 8](tests/8.test_pick_place_path_wording_tuning/README.md)): on fresh moves, axes reach 78.8 % and 22 of 29 kept
  moves are entirely right, against 47 of 50 for OpenJev, at 511 ms per case against 742 ms.
- OpenJev stays the more reliable choice for the movement questions; SemIf stays the faster and equal choice for the
  next action, 100 % in about 200 ms against 400 ms.

The run logs are not in the repository; each test script recreates its own. All six tests: [tests/](tests/README.md).
