# Dataset structure analysis

`analyze_dataset_structure.py` inspects a local trajectory HDF5 file (stable-worldmodel /
OGBench "flat" layout) and writes a Markdown report explaining its structure:

1. **Layout overview**: every HDF5 dataset with shape, dtype, chunking, compression and role
   (`per-step`, `per-episode`, `other`), plus episode-length statistics.
2. **Field relationships**: automatically detected slices and one-step shifts between fields
   (e.g. `observation[0:6] == proprio_joint_pos`, `prev_qpos[t] == qpos[t-1]`).
3. **Per episode**: a min/max/mean summary of each field over the step window, and a
   step-by-step table with the camera frame(s) embedded.

Field names are discovered at runtime, so datasets with several cubes
(`privileged_block_1_*`, ...) or several cameras need no code changes.

## Requirements

`h5py`, `hdf5plugin`, `numpy`, `Pillow`, e.g. the LeWM / Fast-LeWM venv.

## Usage

```bash
# Command Breakdown:
# export STABLEWM_HOME=$PWD/datasets/stablewm-data -> (from the repository root) the data folder that holds the OGBench
#                                                     dataset (see the root README); skip it when already set
# python .../analyze_dataset_structure.py         -> the analysis script, with a Python that has the requirements above
#   --dataset <file>                               -> the HDF5 file to describe
#   --num-episodes 1 --episode-id 42               -> first call: one specific episode, all steps (0 to 200)
#   --num-episodes 3 --selection random --seed 7   -> second call: three episodes drawn with a fixed seed
#   --start-step 10 --end-step 30 --step-stride 5  -> steps 10 to 29, one table row every 5 steps
export STABLEWM_HOME=$PWD/datasets/stablewm-data
python experiments/4.test-scripts/1.dataset-structure-analysis/analyze_dataset_structure.py \
    --dataset $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 --num-episodes 1 --episode-id 42
python experiments/4.test-scripts/1.dataset-structure-analysis/analyze_dataset_structure.py \
    --dataset $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 \
    --num-episodes 3 --selection random --seed 7 --start-step 10 --end-step 30 --step-stride 5
```

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | required | Local `.h5` / `.hdf5` file |
| `--num-episodes` | `1` | Number of episodes to report |
| `--episode-id` | none | Episode index; only used when `--num-episodes 1` |
| `--selection` | `first` | `first` (episodes 0..N-1) or `random` when no id is given |
| `--seed` | `0` | Seed for `--selection random` |
| `--start-step` | `0` | First step, inclusive |
| `--end-step` | `201` | Last step, exclusive (clamped to the episode length) |
| `--step-stride` | `1` | Keep one table row every N steps |
| `--image-size` | `128` | Saved frame size in pixels |
| `--max-table-dim` | `8` | Wider fields are summarized but not shown per step |
| `--fields` | auto | Explicit list of step-table columns (overrides `--max-table-dim`) |
| `--precision` | `3` | Float decimals |
| `--output-dir` | `./outputs` | Output root next to the script |

## Output

```
outputs/<dataset-stem>/<run-name>/
├── report.md
└── images/ep_<id>/<image-field>_step_<t>.png
```

`<run-name>` is `ep-<id>_steps-<start>-<end>` for a single episode or
`n<N>-<selection>_steps-<start>-<end>` otherwise. `outputs/` is git-ignored.
