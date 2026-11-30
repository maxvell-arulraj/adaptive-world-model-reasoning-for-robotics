"""Train the round 4 network: the GRU memory plus the decision network of ``history_net.py``.

The recipe, the telemetry, the threshold choice and the calibration measurement are those of round 3
(``4.training-round-3/train_r3.py``); this entry point fixes the model to ``gru`` and writes its runs into
``5.training-round-4/train_runs/``. Every other option of the round 3 script applies (``--history-len``, ``--gru-hidden``,
``--target``, ``--seed``, ...).

    .venv/bin/python 5.training-round-4/train_gru.py --dataset 4.training-round-3/dataset_v3.npz --name r4 --seed 0
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "4.training-round-3"))
import train_r3 as round3  # noqa: E402


def main() -> None:
    argv = sys.argv[1:]
    if "--model" in argv:
        raise SystemExit("train_gru.py fixes --model gru; use 4.training-round-3/train_r3.py for the other models")
    round3.main(argv + ["--model", "gru"], default_out=HERE / "train_runs")


if __name__ == "__main__":
    main()
