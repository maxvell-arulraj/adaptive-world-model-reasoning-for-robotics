"""Locations of the reused components and the import set-up.

Nothing outside this folder is edited: the router loop of test 14 (experiment 5 round 3 ``rollout_loop.py`` on the stage
13 code of the OpenJev tests), the round 9 confidence network (``models_v9.py``, run folders), the shared feature and
history modules (``confidence_net.py``, ``history_net.py``, ``labels_v3.py``) and the LeWM blocks
(``original-lewm/jepa.py``, ``module.py``) are imported from where they live.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG_ROOT = HERE.parent                                   # model-adaptive-world-model/
ROOT = PKG_ROOT.parent                                   # repository root
EXP_ROUTER = ROOT / "experiments" / "2.system-1-model-router-openjev"
TESTS = EXP_ROUTER / "tests"
TEST9_VENV_PY = TESTS / "9.test_closed_loop" / ".venv" / "bin" / "python"
TEST14 = TESTS / "14.test_intervention_network"
NET = ROOT / "experiments" / "5.router-confidence-network"
R3 = NET / "4.training-round-3"
R6 = NET / "7.training-round-6"
R9 = NET / "10.training-round-9"
LEWM_CLONE = ROOT / "model-leworld-model" / "original-lewm"
STABLEWM_HOME = Path(os.environ.get("STABLEWM_HOME", ROOT / "datasets" / "stablewm-data"))
LEWM_CHECKPOINT = STABLEWM_HOME / "checkpoints" / "cube" / "lewm_object"          # weights.pt + config.json (HF mirror)
DATASET = STABLEWM_HOME / "datasets" / "ogbench" / "cube_single_expert.h5"
CONFIG_DIR = PKG_ROOT / "config"
RUNS_DIR = PKG_ROOT / "runs"

# Reference gate: the round 9 network called "most balanced" in the round 9 README (GRU history 16, decision 64-32,
# learning rate 3e-4, + the four hand-made summaries), seed 1 = the best validation AP of its five seeds.
DEFAULT_GATE_RUN = R9 / "train_runs" / "20261114-115854_F-gru-h16-dec64-lr3e4-sum_seed1"


def add_paths(router: bool = False) -> None:
    """Put the shared modules on ``sys.path``. ``router=True`` also imports ``rollout_loop`` (which adds the router
    test folders and points the Hugging Face cache at the one that holds OpenJev-4B)."""
    for p in (R9, R3, NET):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    if router:
        import rollout_loop  # noqa: F401


def load_by_path(name: str, path: Path):
    """Import one source file under a unique module name (the LeWM files are called ``module.py`` and ``jepa.py``)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
