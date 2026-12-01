# Adaptive world-model reasoning for robotics

A world model lets a robot predict what its actions will do before taking them, but planning with it is slow, even
for simple moves. This project tests a cheaper approach: a fast language model chooses most actions on its own, and a
small learned network decides when a situation looks risky enough to call the slower world-model planner.

A hybrid controller for a simulated robot arm in the OGBench cube task (pick a cube and place it on a target; stacking
two cubes as an unseen configuration). **System 1** is a language-model router, OpenJev-4B in 4-bit, that reads a
situation text built from the robot state and picks the next action. A learned **confidence gate** scores every
router proposal; when it rejects one inside its scope, a **world model** (LeWM) with CEM planning takes over for a few
steps toward an expert goal frame. The adaptive reasoning system is compared with the router alone, an end-to-end continuous
policy trained by behaviour cloning, and LeWM or Fast-LeWM with CEM alone, all in the same closed loop.

![Four controllers on the same one-cube replay task: the adaptive reasoning system and the continuous policy reach the goal, LeWM + CEM and fast LeWM + CEM do not](model-comparison/figures/replay_comparison.gif)

<details>
<summary>short replay task (s1286@025)</summary>

*One short replay task (s1286@025): the four controllers start from the same state; the goal is the state of the
adaptive reasoning system's own run 25 steps later (so it reaches it by construction), with a 50-step budget. Here the
gate accepts every router step, so the world model is not called. Recorded actions are replayed in the simulator and
shown step by step, not in real time (a router decision takes about 1 s, a policy decision under 1 ms). Rates over all replay
tasks: [model-comparison/RESULTS.md](model-comparison/RESULTS.md).*

</details>

## Results in short

Stable success on 81 scenes of the comparison (57 with one cube, 24 with two stacked cubes; 3 scenes that start
already solved are left out), from [model-comparison/RESULTS.md](model-comparison/RESULTS.md):

| Controller | One cube | Two cubes | Mean time per step |
|---|---|---|---|
| Router alone (System 1) | 57/57 | 24/24 | 0.93 s |
| Adaptive reasoning system (router + gate + LeWM / CEM) | 52/57 | 21/24 | 1.03 s |
| Continuous policy (MLP) | 57/57 | 24/24 | 8.3 ms |
| LeWM + CEM | 0/57 | 0/24 | 0.42 s |
| Fast LeWM + CEM | 0/57 | 0/24 | 0.10 s |

The router alone and the continuous policy solve every scene; the adaptive reasoning system loses the 8 scenes where the
computed path took over, and the world models alone never lift a cube on the full task. Each folder's `RESULTS.md`
holds the findings behind its part.

## Repository layout

| Folder | Content |
|---|---|
| [experiments/1.system-1-model-router-laya](experiments/1.system-1-model-router-laya/README.md) | first router candidate (Laya), replaced by OpenJev |
| [experiments/2.system-1-model-router-openjev](experiments/2.system-1-model-router-openjev/README.md) | System 1: OpenJev-4B in 4-bit, fourteen tests up to the closed loop; owns the shared simulator venv |
| [experiments/3.system-1-model-router-semif](experiments/3.system-1-model-router-semif/README.md) | second router candidate (SemIf), replaced by OpenJev |
| [experiments/4.test-scripts](experiments/4.test-scripts/README.md) | dataset tools: structure report, episode-to-perception converter, web viewer |
| [experiments/5.router-confidence-network](experiments/5.router-confidence-network/README.md) | the confidence gate, nine training rounds; ships the round 9 gate |
| [model-leworld-model](model-leworld-model/README.md), [model-fast-leworld-model](model-fast-leworld-model/README.md) | setup of the upstream world models (clones, venvs, checkpoints) |
| [model-adaptive-world-model](model-adaptive-world-model/README.md) | the adaptive reasoning system |
| [model-continuous-policy-network](model-continuous-policy-network/README.md) | the end-to-end baseline |
| [model-comparison](model-comparison/README.md) | the five controllers on the same scenes, plus replay, CEM 300 and probe studies |
| [datasets](datasets/README.md) | where the dataset and checkpoints go and how to download them (the data itself is git-ignored) |

## Requirements

Linux, an NVIDIA GPU with 8 GB of memory and CUDA (the 4-bit router uses about 4.3 GB), [uv](https://docs.astral.sh/uv/)
for the Python 3.12 and 3.10 venvs, and well over 100 GB of free disk: 95 GB for the extracted dataset (plus its
archive while it is extracted), about 8.5 GB for the router model and several GB per venv. Simulation jobs need a few
GB of RAM each; the folder READMEs show an optional memory cap with `systemd-run`.

## Setup

1. Data and model files: [datasets/README.md](datasets/README.md) (`STABLEWM_HOME`, dataset, checkpoints, router model).
2. Router venv and OpenJev clone: Setup section of the [experiment 2 README](experiments/2.system-1-model-router-openjev/README.md).
3. Shared simulator venv (router, gate, LeWM, OGBench): [test 9 README](experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/README.md).
4. LeWM clone, imported by the adaptive reasoning system: [model-leworld-model](model-leworld-model/README.md); Fast-LeWM only
   for the comparison: [model-fast-leworld-model](model-fast-leworld-model/README.md).
5. Experiment 5 venv (gate training, calibration, figures) and the expert records of the router loop: Setup section of
   the [experiment 5 README](experiments/5.router-confidence-network/README.md); records of episodes 42 to 70:
   [test 8 README](experiments/2.system-1-model-router-openjev/tests/8.test_episode_replay/README.md).

## Quick start

One episode of the adaptive reasoning system on dataset episode 101:

```bash
# Command Breakdown:
# cd model-adaptive-world-model     -> the adaptive reasoning system's folder (from the repository root)
# export MUJOCO_GL=egl              -> off-screen MuJoCo rendering for this shell
# ../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python
#                                   -> the Python of the shared simulator venv
# run_adaptive.py --episode 101     -> one closed-loop episode: router, confidence gate and LeWM + CEM (design v3 defaults);
#                                      the run is written to runs/ (git-ignored)
cd model-adaptive-world-model
export MUJOCO_GL=egl
../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python run_adaptive.py --episode 101
```

The comparison of the five controllers: [model-comparison](model-comparison/README.md); retraining the gate:
[round 9 README](experiments/5.router-confidence-network/10.training-round-9/README.md).

## What is not in the repository

Generated outputs are not tracked: runs, logs, frames, training runs and intermediate datasets. The only model weights
in Git are the small ones the code loads directly: the round 9 confidence gate (experiment 5) and the continuous-policy
run used by the comparison. Each folder's `RESULTS.md` says what was removed, why, and the key findings; each folder's
`.gitignore` covers its regenerated outputs.

## License

The code, documentation and model files of this repository are released under the [MIT License](LICENSE), which
allows commercial use. The upstream projects, models and data that the setup steps download (OpenJev and OpenJev-4B,
LeWM, Fast-LeWM, SemIf, Laya, OGBench and the `lewm-cube` dataset) are not part of this repository and keep their own
licenses.

## Credits

### World models

The computed path and the two world-model baselines rely on the following projects. Their code is cloned during setup
and is not redistributed here.

- **LeWorldModel (LeWM)**: Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun and Randall Balestriero.
  *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.* arXiv:2603.19312, 2026.
  [Paper](https://arxiv.org/abs/2603.19312) · [Code](https://github.com/lucas-maes/le-wm) ·
  [Project page](https://le-wm.github.io/) · [Checkpoints and data](https://huggingface.co/collections/quentinll/lewm).
  Provides the world model and CEM planner of the adaptive reasoning system's computed path, and the LeWM + CEM
  baseline ([model-leworld-model](model-leworld-model/README.md)).
- **Fast LeWorldModel (Fast-LeWM)**: Yuntian Gao and Xiangyu Xu. *Fast LeWorldModel.* arXiv:2606.26217, 2026.
  [Paper](https://arxiv.org/abs/2606.26217) · [Code](https://github.com/Yuntian-Gao/Fast-LeWorldModel) ·
  [Project page](https://fast-lewm.github.io/). Provides the Fast LeWM + CEM baseline
  ([model-fast-leworld-model](model-fast-leworld-model/README.md)).

<details>
<summary>BibTeX</summary>

```bibtex
@article{maes_lelidec2026lewm,
  title={LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels},
  author={Maes, Lucas and Le Lidec, Quentin and Scieur, Damien and LeCun, Yann and Balestriero, Randall},
  journal={arXiv preprint arXiv:2603.19312},
  year={2026}
}

@article{gao2026fast,
  title={Fast LeWorldModel},
  author={Gao, Yuntian and Xu, Xiangyu},
  journal={arXiv preprint arXiv:2606.26217},
  year={2026}
}
```

</details>

### Inspiration from Minecraft projects

Two Minecraft projects built on Jev motivated the design of a fast System 1 router that selects each action in a single
forward pass and leaves slower planning for the cases that need it:

- **MCJev**: Minshen Zhang, Junda Chen, Yuanbo Yang, Yuxuan Zhang, Yi Sun, Shaoxiong Duan, Lanxiang Hu, Jiaqi Leng,
  Yulun Wu, Will Lin and Hao Zhang. *Real-time decisions with Jev: Self-evolution and a 24 ms engine on NVIDIA
  Blackwell.* Hao AI Lab, UC San Diego, technical blog, October 2026. [Blog post](https://haoailab.com/blogs/mcjev/).
  Selects Minecraft actions in one forward pass and improves its behaviour through prompt updates, without retraining.
- **Astra and JEV Minecraft Agent**: rmalde. GitHub repository, 2026.
  [Code](https://github.com/rmalde/minecraft-agent). Separates high-level planning from frequent tactical decisions.

### AI assistance

This codebase was developed with the assistance of [Claude Code](https://claude.com/claude-code), the AI coding
assistant by Anthropic, which supported implementation, debugging and documentation. The conception of the project,
the design of its experiments and the interpretation of its results remain my original work.
