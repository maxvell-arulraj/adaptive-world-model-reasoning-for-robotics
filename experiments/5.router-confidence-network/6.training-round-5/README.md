# Round 5: a template-driven expanded dataset

Rounds 3 and 4 trained on rollouts drawn at random; the router recovered from most injections, so the positives came
mostly from a few long loops and almost none from three of the seven manipulation phases. Round 5 builds the data the
other way round: failure events and successful recoveries of the round 3 rollouts become **source templates** with a
named failure mechanism, and a generator recreates each mechanism in controlled variants (offsets, grasp alignment,
timing, severity), hands over to the router and labels the observed outcome. Label specification v5.0 replaces the
overlapping 16-step horizon of round 3 with non-overlapping 12-step windows. The round 3 MLP and the round 4 GRU
(histories 8 and 16) are retrained with the unchanged `train_r3.py` of [round 3](../4.training-round-3/README.md).

## Design

* **Labels** ([LABELS_v5.md](LABELS_v5.md), spec v5.0): non-overlapping 12-step windows over the router-executed steps,
  one sample each (the decision at the first step). A full window without progress (`prolonged_no_progress`) or an
  executed action with an observed harmful consequence (`immediate_error:<type>`, always its own window) is positive;
  progress or a stable completion is negative; the rest is masked. Stages and progress are those of spec v3.1.
* **Templates and families.** `mine_templates.py` turns failures and recoveries of the round 3 rollouts into source
  templates; a fixed rule assigns the mechanism, so held-out rollouts are never read. `families.py` holds 30 families
  (21 first ones, 9 sharper ones added after the first pilot) with a severity ladder (nominal, mild, moderate, severe);
  a family is *sourced* (built on mined events) or *designed* (no mined event behind it).
* **Variants** (`variant_loop.py`): the rules and scripted primitives recreate the condition without asking the router,
  then the router drives until a stable completion, a stall, the step cap or an established loop (48 router steps
  without progress). The whole trajectory, setup included, is stored, so the GRU history before each window is real.
* **Splits and categories.** A family takes the split of its episodes (round 3 pools); only development variants (train,
  validation) were generated. Grasping, lifting, carrying, placement and releasing are tracked (target: 30 to 50
  problem-containing training trajectories and 10 validation ones each); approaching and above-cube positioning are not.
* **Manifests** (`manifest/`, tracked): `pilot` (the 21 first families), `pilot2` (sharpened families), `batch1a`,
  `batch1b` and `batch2`; `rejected_<name>.json` lists setups that never reached the hand-over in a dry run.

## Scripts

| Script | Role |
|---|---|
| `labels_v5.py`, `mine_templates.py` | window labels of spec v5.0 (reasons, immediate errors, slow recoveries, categories); source templates and baseline coverage from the round 3 rollouts (read only) |
| `families.py`, `variant_loop.py` | the mechanism families and their severity ladders; one variant rollout (setup, hand-over, early stop) |
| `make_variant_manifest.py`, `generate_variants.py`, `summarize_variants.py` | deterministic variant manifest; resumable generation (`--dry-run`: rule policy, no model); yield and coverage per mechanism and category |
| `run_batch1.sh`, `run_batch2.sh` | the pipelines that wrote batches 1 and 2: manifest, dry run, manifest re-made without rejected setups, router runs, coverage report (a rerun rewrites the tracked `manifest/` files) |
| `build_dataset_v5.py` | one row per window in the layout of `dataset_v3.npz`, so `train_r3.py` reads it unchanged |
| `run_training_b2.sh`, `evaluate_v5.py` | the retraining after batch 2 (27 runs); per-category evaluation on identical windows (`--held-out` needed for test and final) |
| `checks/run_checks.py` | focused unit checks: window tiling, label rules, template split isolation, round 3 dataset digest |

## How to run

All commands run from the experiment folder, after the round 3 rollouts have been regenerated. Generation replays the
tracked manifests (621 variants) with the simulator venv and the router on the GPU (about 0.55 GPU minutes per variant).

```bash
# Command Breakdown:
# .venv/bin/python 6.training-round-5/mine_templates.py   -> labels the round 3 rollouts with 12-step windows, writes templates/
# for m in pilot pilot2 batch1a batch1b batch2; do ...; done   -> runs the inner command once per tracked manifest ($m = name)
# MUJOCO_GL=egl                               -> off-screen MuJoCo rendering
# ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python   -> the simulator venv of the OpenJev tests
# 6.training-round-5/generate_variants.py --manifest $m   -> the variants of manifest/manifest_<m>.json into runs/<m>/ (resumable)
# .venv/bin/python 6.training-round-5/summarize_variants.py   -> yield and coverage of the generated variants
#   --manifests pilot pilot2 batch1a batch1b batch2 --name batch2   -> manifests to include; report coverage/batch2.{md,json}
.venv/bin/python 6.training-round-5/mine_templates.py
for m in pilot pilot2 batch1a batch1b batch2; do MUJOCO_GL=egl ../2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python 6.training-round-5/generate_variants.py --manifest $m; done
.venv/bin/python 6.training-round-5/summarize_variants.py --manifests pilot pilot2 batch1a batch1b batch2 --name batch2
```

```bash
# Command Breakdown:
# .venv/bin/python 6.training-round-5/build_dataset_v5.py   -> one row per window: dataset_<name>.npz and its summary
#   --name v5b2 | v5b2_source | v5b2_upto1    -> the dataset name
#   --manifests pilot pilot2 batch1a batch1b batch2   -> the variant manifests to read
#   --splits train val                        -> the development splits only
#   --train-origins source_round3             -> training rows from the round 3 rollouts only (validation stays complete)
#   --train-manifests pilot pilot2 batch1a batch1b    -> training rows up to batch 1 (validation stays complete)
# bash 6.training-round-5/run_training_b2.sh  -> 27 runs of train_r3.py (MLP, GRU with history 8 and 16; three datasets;
#                                                seeds 0 to 2), then evaluate_v5.py on the v5b2 validation windows
# .venv/bin/python 6.training-round-5/checks/run_checks.py   -> the focused checks (unittest)
.venv/bin/python 6.training-round-5/build_dataset_v5.py --name v5b2 --manifests pilot pilot2 batch1a batch1b batch2 --splits train val
.venv/bin/python 6.training-round-5/build_dataset_v5.py --name v5b2_source --manifests pilot pilot2 batch1a batch1b batch2 --splits train val --train-origins source_round3
.venv/bin/python 6.training-round-5/build_dataset_v5.py --name v5b2_upto1 --manifests pilot pilot2 batch1a batch1b batch2 --splits train val --train-manifests pilot pilot2 batch1a batch1b
bash 6.training-round-5/run_training_b2.sh
.venv/bin/python 6.training-round-5/checks/run_checks.py
```

## Outputs

All outputs are git-ignored and recreated by the commands above: `templates/`, `runs/<manifest>/` (rollouts and
`generation.log`), `runs_dry/`, `coverage/`, `dataset_<name>.npz` with its summary and build log, `train_runs/`,
`evaluation/` and the `*.out` files. The checks need the regenerated round 3 rollouts and dataset
(`../4.training-round-3/runs/`, `../4.training-round-3/dataset_v3.npz`) and the templates of `mine_templates.py`.
Results of the round: [../RESULTS.md](../RESULTS.md).
