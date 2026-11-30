#!/usr/bin/env python3
"""Action normalizer of LeWM: per-dimension mean and standard deviation of the ``action`` column of the training data.

LeWM training (``original-lewm/utils.get_column_normalizer``) z-scores the ``action`` column of
``cube_single_expert.h5`` with the mean and the (unbiased) standard deviation of every row without NaN (the last row of
every episode holds NaN); the evaluation (``original-lewm/eval.py``) refits the same statistics with scikit-learn's
``StandardScaler``. This script recomputes them and writes ``config/lewm_action_stats.json``.

    ../experiments/2.system-1-model-router-openjev/tests/9.test_closed_loop/.venv/bin/python prepare_action_stats.py
"""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (registers the compression filters of the dataset)
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from adaptive_wm import paths  # noqa: E402


def main() -> None:
    with h5py.File(paths.DATASET, "r") as f:
        a = f["action"][:]
    bad = np.isnan(a).any(axis=1)
    a = a[~bad].astype(np.float64)
    out = {"dataset": "$STABLEWM_HOME/" + paths.DATASET.relative_to(paths.STABLEWM_HOME).as_posix(), "rows": int(len(a)), "nan_rows_dropped": int(bad.sum()),
           "mean": a.mean(axis=0).tolist(), "std": a.std(axis=0, ddof=1).tolist(), "std_population": a.std(axis=0).tolist(),
           "note": "LeWM training normalizer (torch mean / unbiased std over the non-NaN rows); the population std of the evaluation "
                   "StandardScaler differs by a factor 1 + 2.5e-7",
           "written": datetime.datetime.now().isoformat(timespec="seconds")}
    paths.CONFIG_DIR.mkdir(exist_ok=True)
    (paths.CONFIG_DIR / "lewm_action_stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
