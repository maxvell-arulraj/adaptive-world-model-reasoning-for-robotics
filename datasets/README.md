# Data and model files

Datasets and model checkpoints are not stored in Git. The code reads them from the folder named by the environment
variable `STABLEWM_HOME` and falls back to `datasets/stablewm-data/` in this repository; that folder is git-ignored
(root `.gitignore`), so it can be filled in place.

## Data folder

From the repository root:

```bash
# Command Breakdown:
# export STABLEWM_HOME="$(pwd)/datasets/stablewm-data" -> name the data folder for every later command of this shell
# mkdir -p "$STABLEWM_HOME/downloads" "$STABLEWM_HOME/datasets/ogbench"
#                                                     -> create the download and dataset folders (-p: parents too,
#                                                        no error when they exist)
# Optional, with direnv: echo 'export STABLEWM_HOME="$(pwd)/datasets/stablewm-data"' > .envrc, then direnv allow
#   (.envrc is git-ignored) sets the variable on every entry into the repository folder
export STABLEWM_HOME="$(pwd)/datasets/stablewm-data"
mkdir -p "$STABLEWM_HOME/downloads" "$STABLEWM_HOME/datasets/ogbench"
```

## Downloads

The `hf` command comes from `~/.local/bin/uv tool install 'huggingface_hub==2.2.0'` (see the
[LeWM README](../model-leworld-model/README.md)).

```bash
# Command Breakdown:
# hf download quentinll/lewm-cube cube_single_expert.tar.zst --local-dir "$STABLEWM_HOME/downloads"
#                                   -> the OGBench single-cube expert dataset, compressed (Hugging Face repository
#                                      quentinll/lewm-cube, the dataset LeWM was trained on)
# tar --zstd -xvf <archive> -C "$STABLEWM_HOME/datasets/ogbench"
#                                   -> extract it (--zstd: zstandard compression, -x extract, -v list files,
#                                      -f the archive file, -C target folder): cube_single_expert.h5, about 95 GB
# trash-put <archive>               -> optional: move the downloaded archive to the trash once extracted
# hf download quentinll/lewm-cube weights.pt config.json --local-dir "$STABLEWM_HOME/checkpoints/cube/lewm_object"
#                                   -> the pretrained LeWM model (about 69 MB)
# hf download naiverer/fast-leworldmodel Fast-lewm_ogb_object.ckpt --revision f95379fe193c8bfc6a59c9d8437d5052bd72ff71
#   --local-dir "$STABLEWM_HOME/checkpoints/fast-lewm" -> the pretrained Fast-LeWM model at the revision used (69 MB)
# hf download shenjunhao/OpenJev-4B -> the OpenJev-4B router model, into the Hugging Face cache (~/.cache/huggingface),
#                                      not into this folder
hf download quentinll/lewm-cube cube_single_expert.tar.zst --local-dir "$STABLEWM_HOME/downloads"
tar --zstd -xvf "$STABLEWM_HOME/downloads/cube_single_expert.tar.zst" -C "$STABLEWM_HOME/datasets/ogbench"
trash-put "$STABLEWM_HOME/downloads/cube_single_expert.tar.zst"
hf download quentinll/lewm-cube weights.pt config.json --local-dir "$STABLEWM_HOME/checkpoints/cube/lewm_object"
hf download naiverer/fast-leworldmodel Fast-lewm_ogb_object.ckpt --revision f95379fe193c8bfc6a59c9d8437d5052bd72ff71 --local-dir "$STABLEWM_HOME/checkpoints/fast-lewm"
hf download shenjunhao/OpenJev-4B
```

Expected layout:

```text
datasets/stablewm-data/
├── checkpoints/
│   ├── cube/lewm_object/{weights.pt, config.json}
│   └── fast-lewm/Fast-lewm_ogb_object.ckpt
└── datasets/ogbench/cube_single_expert.h5
```

The upstream LeWM evaluation also writes its videos and summary to `$STABLEWM_HOME/cube/`.

## Files built from the dataset

These are rebuilt by scripts of the repository and are git-ignored in the folders that use them:

| Files | Built by | Read by |
|---|---|---|
| expert records `episode-<id>_steps.json` | [experiment 5 setup](../experiments/5.router-confidence-network/README.md) and the [stage 8 test](../experiments/2.system-1-model-router-openjev/tests/8.test_episode_replay/README.md) | the router loop, the confidence-network datasets |
| perception JSON of episodes | [the converter of experiment 4](../experiments/4.test-scripts/2.episode-to-3dperception-convertion/README.md) | the record extraction, the round 1 dataset of experiment 5 |
| goal frames `goals/` | `make_goals.py` of the [model comparison](../model-comparison/README.md) | the light scenes of the comparison |
| rollout manifest and evaluation suites | `make_manifest.py`, `make_eval_suites.py` of the [continuous policy](../model-continuous-policy-network/README.md) | its generation and evaluation scripts |
