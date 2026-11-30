#!/usr/bin/env python
"""Generate a Markdown report describing the structure of a trajectory HDF5 dataset.

The report contains:
  1. A dataset overview: every HDF5 dataset with shape, dtype, chunking,
     compression and its role (per-step, per-episode or other).
  2. Episode statistics (number of episodes, length distribution).
  3. Field relationships detected automatically on the first selected
     episode (e.g. `observation[0:6] == proprio_joint_pos`,
     `prev_qpos[t] == qpos[t-1]`).
  4. For each selected episode: a per-field summary over the step window
     and a step-by-step table with the rendered camera frame(s) inline.

Expected layout (stable-worldmodel / OGBench style, "flat" layout):
  - per-step arrays concatenated along axis 0 for all episodes,
  - `ep_offset` / `ep_len` (one entry per episode) to slice an episode,
    or, as a fallback, `ep_idx` (one entry per step).
Field names are discovered at runtime, so datasets with more objects
(e.g. `privileged_block_1_pos`, ...) or more cameras work unchanged.

Example:
  python analyze_dataset_structure.py \
      --dataset $STABLEWM_HOME/datasets/ogbench/cube_single_expert.h5 \
      --num-episodes 1 --episode-id 42 --start-step 0 --end-step 201
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

try:  # Registers extra HDF5 compression filters (needed for `pixels`).
    import hdf5plugin  # noqa: F401
except ImportError:
    print("WARNING: hdf5plugin not installed; compressed datasets may fail to open.", file=sys.stderr)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = SCRIPT_DIR / "outputs"


# --------------------------------------------------------------------------- #
# Dataset introspection
# --------------------------------------------------------------------------- #
@dataclass
class FieldInfo:
    name: str
    shape: tuple
    dtype: np.dtype
    chunks: tuple | None
    compression: str | None
    role: str  # "per-step", "per-episode" or "other"
    is_image: bool = False

    @property
    def step_shape(self) -> tuple:
        return self.shape[1:]

    @property
    def flat_dim(self) -> int:
        return int(np.prod(self.step_shape)) if self.step_shape else 1


def is_image_dataset(ds: h5py.Dataset) -> bool:
    """Heuristic: uint8 array of shape (N, H, W, C) with C in {1, 3, 4}."""
    return ds.dtype == np.uint8 and ds.ndim == 4 and ds.shape[-1] in (1, 3, 4)


def collect_fields(f: h5py.File) -> tuple[list[FieldInfo], int, int]:
    """Return field descriptions, total number of steps and number of episodes."""
    datasets: dict[str, h5py.Dataset] = {}
    f.visititems(lambda n, o: datasets.__setitem__(n, o) if isinstance(o, h5py.Dataset) else None)

    if "ep_idx" in datasets:
        n_steps = datasets["ep_idx"].shape[0]
    else:  # Longest first axis is assumed to be the step axis.
        n_steps = max(d.shape[0] for d in datasets.values() if d.ndim > 0)
    if "ep_len" in datasets:
        n_eps = datasets["ep_len"].shape[0]
    elif "ep_offset" in datasets:
        n_eps = datasets["ep_offset"].shape[0]
    else:
        n_eps = -1  # Resolved later from ep_idx.

    fields = []
    for name, d in sorted(datasets.items()):
        first = d.shape[0] if d.ndim > 0 else None
        if first == n_steps:
            role = "per-step"
        elif first == n_eps:
            role = "per-episode"
        else:
            role = "other"
        fields.append(FieldInfo(name, d.shape, d.dtype, d.chunks, d.compression, role,
                                is_image=role == "per-step" and is_image_dataset(d)))
    return fields, n_steps, n_eps


def episode_index(f: h5py.File, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (offsets, lengths) arrays, one entry per episode."""
    if "ep_offset" in f and "ep_len" in f:
        return f["ep_offset"][:].astype(np.int64), f["ep_len"][:].astype(np.int64)
    if "ep_idx" in f:
        ep_idx = f["ep_idx"][:]
        change = np.flatnonzero(np.diff(ep_idx)) + 1
        offsets = np.concatenate([[0], change]).astype(np.int64)
        lengths = np.diff(np.concatenate([offsets, [n_steps]])).astype(np.int64)
        return offsets, lengths
    print("WARNING: no episode index found; treating the whole file as one episode.", file=sys.stderr)
    return np.array([0], dtype=np.int64), np.array([n_steps], dtype=np.int64)


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def fmt_scalar(x, prec: int) -> str:
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode(errors="replace")
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (np.integer, int)):
        return str(int(x))
    if isinstance(x, (np.floating, float)):
        if math.isnan(x):
            return "nan"
        return f"{x:.{prec}f}"
    return str(x)


def fmt_value(v, prec: int) -> str:
    """Format a per-step value (scalar or small array) for a Markdown cell."""
    arr = np.asarray(v)
    if arr.ndim == 0:
        return fmt_scalar(arr.item() if arr.dtype != object else v, prec)
    flat = arr.reshape(-1)
    if flat.size == 1:
        return fmt_scalar(flat[0], prec)
    return "[" + ", ".join(fmt_scalar(x, prec) for x in flat) + "]"


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def md_escape(s: str) -> str:
    return s.replace("|", "\\|")


# --------------------------------------------------------------------------- #
# Analysis helpers
# --------------------------------------------------------------------------- #
def numeric(arr: np.ndarray) -> bool:
    return arr.dtype.kind in "biuf"


def field_summary_row(name: str, arr: np.ndarray, prec: int) -> list[str]:
    """Summary cells for one per-step field over the selected window."""
    step_shape = str(arr.shape[1:]) if arr.ndim > 1 else "scalar"
    if not numeric(arr):
        uniq = np.unique(arr.reshape(-1).astype(str) if arr.dtype != object
                         else [fmt_scalar(x, prec) for x in arr.reshape(-1)])
        return [name, step_shape, str(arr.dtype), "-", "-", "-",
                f"values: {', '.join(uniq[:5])}{' ...' if len(uniq) > 5 else ''}"]
    a = arr.reshape(arr.shape[0], -1).astype(np.float64)
    with np.errstate(all="ignore"):
        if arr.dtype.kind in "biu":  # Keep integer min/max exact (e.g. 64-bit ids).
            lo, hi = arr.min(), arr.max()
            lo, hi = (bool(lo), bool(hi)) if arr.dtype == np.bool_ else (int(lo), int(hi))
        else:
            lo, hi = np.nanmin(a), np.nanmax(a)
        mean = np.nanmean(a)
        span = np.nanmax(a, axis=0) - np.nanmin(a, axis=0)
    varying = np.flatnonzero(span > 1e-9)
    notes = []
    if np.isnan(a).any():
        notes.append(f"{int(np.isnan(a).any(axis=1).sum())} step(s) with NaN")
    if np.all(np.nan_to_num(a) == 0):
        notes.append("all zeros")
    elif varying.size == 0:
        notes.append("constant over window")
    elif a.shape[1] > 1 and varying.size < a.shape[1]:
        notes.append(f"varying dims: {varying.tolist()}")
    if arr.dtype == np.bool_:
        notes.append(f"True at steps: {np.flatnonzero(a[:, 0]).tolist()[:10]}"
                     if a.shape[1] == 1 and a.any() else "")
    return [name, step_shape, str(arr.dtype), fmt_scalar(lo, prec), fmt_scalar(hi, prec),
            fmt_scalar(mean, prec), "; ".join(n for n in notes if n)]


def find_relationships(data: dict[str, np.ndarray], atol: float = 1e-6) -> list[str]:
    """Detect slices, equalities and one-step shifts between per-step fields."""
    flat = {k: v.reshape(v.shape[0], -1).astype(np.float64)
            for k, v in data.items() if numeric(v)}
    # Skip trivially-matching fields (all zeros or constant) to avoid noise.
    informative = {k: v for k, v in flat.items()
                   if v.size and not np.all(np.isnan(v)) and np.nanmax(v) - np.nanmin(v) > 1e-9}
    rels = []
    names = sorted(informative)
    for wide in names:
        W = informative[wide]
        for narrow in names:
            if narrow == wide:
                continue
            N = informative[narrow]
            d, D = N.shape[1], W.shape[1]
            if d < D:
                for off in range(D - d + 1):
                    if np.allclose(W[:, off:off + d], N, atol=atol, equal_nan=True):
                        rels.append(f"`{wide}[{off}:{off + d}]` == `{narrow}`")
            elif d == D and wide < narrow and np.allclose(W, N, atol=atol, equal_nan=True):
                rels.append(f"`{wide}` == `{narrow}` (identical)")
            if d == D and W.shape[0] > 1 and np.allclose(W[1:], N[:-1], atol=atol, equal_nan=True) \
                    and not np.allclose(W, N, atol=atol, equal_nan=True):
                rels.append(f"`{wide}[t]` == `{narrow}[t-1]` (one-step shift)")
    return rels


def save_frame(img: np.ndarray, path: Path, size: int) -> None:
    if img.shape[-1] == 1:
        img = img[..., 0]
    im = Image.fromarray(img)
    if size and max(im.size) != size:
        im = im.resize((size, size) if im.size[0] == im.size[1]
                       else (size, int(size * im.size[1] / im.size[0])), Image.BILINEAR)
    im.save(path)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, type=Path, help="Path to the local .h5/.hdf5 file.")
    p.add_argument("--num-episodes", type=int, default=1, help="Number of episodes to report (default: 1).")
    p.add_argument("--episode-id", type=int, default=None,
                   help="Episode index to report; only used when --num-episodes is 1 "
                        "(default: chosen by --selection).")
    p.add_argument("--selection", choices=["first", "random"], default="first",
                   help="How episodes are picked when no id is given (default: first).")
    p.add_argument("--seed", type=int, default=0, help="Seed for --selection random (default: 0).")
    p.add_argument("--start-step", type=int, default=0, help="First step (inclusive, default: 0).")
    p.add_argument("--end-step", type=int, default=201,
                   help="Last step (exclusive, default: 201); clamped to the episode length.")
    p.add_argument("--step-stride", type=int, default=1, help="Show one row every N steps (default: 1).")
    p.add_argument("--image-size", type=int, default=128, help="Saved frame size in pixels (default: 128).")
    p.add_argument("--max-table-dim", type=int, default=8,
                   help="Fields with more values per step are only summarized, not shown per step "
                        "(default: 8). Ignored when --fields is given.")
    p.add_argument("--fields", nargs="+", default=None,
                   help="Explicit list of fields shown as step-table columns.")
    p.add_argument("--precision", type=int, default=3, help="Decimals for floats (default: 3).")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_ROOT,
                   help=f"Root output folder (default: {DEFAULT_OUTPUT_ROOT.relative_to(SCRIPT_DIR)}/ next to the script).")
    return p.parse_args()


def select_episodes(args, n_eps: int) -> list[int]:
    if args.num_episodes < 1:
        sys.exit("--num-episodes must be >= 1")
    if args.num_episodes > n_eps:
        sys.exit(f"--num-episodes={args.num_episodes} exceeds the {n_eps} available episodes")
    if args.episode_id is not None:
        if args.num_episodes != 1:
            print("WARNING: --episode-id ignored because --num-episodes > 1.", file=sys.stderr)
        else:
            if not 0 <= args.episode_id < n_eps:
                sys.exit(f"--episode-id must be in [0, {n_eps - 1}]")
            return [args.episode_id]
    if args.selection == "random":
        rng = np.random.default_rng(args.seed)
        return sorted(rng.choice(n_eps, size=args.num_episodes, replace=False).tolist())
    return list(range(args.num_episodes))


def main() -> None:
    args = parse_args()
    if not args.dataset.is_file():
        sys.exit(f"Dataset not found: {args.dataset}")
    if args.start_step < 0 or args.end_step <= args.start_step:
        sys.exit("--start-step must be >= 0 and --end-step must be > --start-step")
    prec = args.precision

    with h5py.File(args.dataset, "r") as f:
        fields, n_steps, n_eps = collect_fields(f)
        offsets, lengths = episode_index(f, n_steps)
        n_eps = len(offsets)
        episodes = select_episodes(args, n_eps)

        step_fields = [fi for fi in fields if fi.role == "per-step"]
        image_fields = [fi for fi in step_fields if fi.is_image]
        value_fields = [fi for fi in step_fields if not fi.is_image]
        episode_fields = [fi for fi in fields if fi.role == "per-episode"]
        if args.fields:
            unknown = set(args.fields) - {fi.name for fi in value_fields}
            if unknown:
                sys.exit(f"Unknown/non-tabular fields in --fields: {sorted(unknown)}")
            table_fields = [fi for fi in value_fields if fi.name in args.fields]
        else:
            table_fields = [fi for fi in value_fields if fi.flat_dim <= args.max_table_dim]
        hidden_fields = [fi for fi in value_fields if fi not in table_fields]

        run_name = (f"ep-{episodes[0]}" if len(episodes) == 1 else f"n{len(episodes)}-{args.selection}") \
            + f"_steps-{args.start_step}-{args.end_step}"
        out_dir = args.output_dir / args.dataset.stem / run_name
        img_root = out_dir / "images"
        img_root.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "report.md"

        L = []  # Markdown lines.
        L += [f"# Dataset structure report: `{args.dataset.name}`", "",
              f"- **File:** `{args.dataset.resolve()}`",
              f"- **File size:** {fmt_bytes(os.path.getsize(args.dataset))}",
              f"- **Generated:** {dt.datetime.now():%Y-%m-%d %H:%M:%S}",
              f"- **Command:** `{' '.join([Path(sys.argv[0]).name] + sys.argv[1:])}`",
              f"- **Episodes reported:** {episodes}",
              f"- **Step window:** `[{args.start_step}, {args.end_step})` (end exclusive, clamped to episode length), "
              f"stride {args.step_stride}", ""]

        # ---- Overview ------------------------------------------------------
        L += ["## 1. Layout overview", "",
              f"- **Total steps (rows of per-step arrays):** {n_steps:,}",
              f"- **Episodes:** {n_eps:,}",
              f"- **Episode length:** min {lengths.min()}, max {lengths.max()}, "
              f"mean {lengths.mean():.1f}, median {int(np.median(lengths))}",
              f"- **Image fields:** {', '.join(f'`{fi.name}`' for fi in image_fields) or 'none'}",
              f"- **Root attributes:** {dict(f.attrs) or 'none'}", "",
              "Each per-step array stores all episodes back to back along axis 0. "
              "Episode `e` occupies rows `ep_offset[e] : ep_offset[e] + ep_len[e]`.", "",
              "| Field | Role | Full shape | Per-step shape | Dtype | Chunks | Compression | Attrs |",
              "|---|---|---|---|---|---|---|---|"]
        for fi in fields:
            attrs = dict(f[fi.name].attrs)
            L.append(f"| `{fi.name}`{' (image)' if fi.is_image else ''} | {fi.role} | `{fi.shape}` | "
                     f"`{fi.step_shape if fi.role != 'other' else '-'}` | {fi.dtype} | `{fi.chunks}` | "
                     f"{fi.compression or 'none'} | {md_escape(str(attrs)) if attrs else ''} |")
        L.append("")

        # ---- Per-episode ------------------------------------------------
        relationships_done = False
        for k, ep in enumerate(episodes):
            off, ln = int(offsets[ep]), int(lengths[ep])
            s, e = min(args.start_step, ln), min(args.end_step, ln)
            if s >= e:
                print(f"WARNING: episode {ep} has length {ln}; empty window, skipped.", file=sys.stderr)
                continue
            rows = slice(off + s, off + e)
            print(f"[{k + 1}/{len(episodes)}] episode {ep}: rows {rows.start}..{rows.stop - 1}", file=sys.stderr)
            data = {fi.name: f[fi.name][rows] for fi in value_fields}

            if not relationships_done:
                rels = find_relationships(data)
                L += ["## 2. Field relationships (auto-detected)", "",
                      f"Computed on episode {ep}, steps `[{s}, {e})`. A slice match means the "
                      "narrow field is literally embedded in the wide one; a one-step shift means "
                      "`A[t] == B[t-1]`. Constant/all-zero fields are excluded.", ""]
                L += [f"- {r}" for r in rels] or ["- none found"]
                L.append("")
                L += ["## 3. Episodes", ""]
                relationships_done = True

            L += [f"### Episode {ep}", "",
                  f"- **Rows in file:** `{off}` .. `{off + ln - 1}` (length {ln})",
                  f"- **Window shown:** steps `[{s}, {e})` -> rows `{rows.start}` .. `{rows.stop - 1}`"]
            for fi in episode_fields:
                L.append(f"- **`{fi.name}[{ep}]`:** {fmt_value(f[fi.name][ep], prec)}")
            L.append("")

            L += ["#### Field summary over window", "",
                  "| Field | Per-step shape | Dtype | Min | Max | Mean | Notes |",
                  "|---|---|---|---|---|---|---|"]
            for fi in value_fields:
                L.append("| " + " | ".join(md_escape(c) for c in
                                            field_summary_row(f"`{fi.name}`", data[fi.name], prec)) + " |")
            L.append("")
            if hidden_fields:
                L += [f"Fields summarized above but not shown per step (more than {args.max_table_dim} "
                      f"values per step; pass `--fields` to force them): "
                      + ", ".join(f"`{fi.name}` ({fi.flat_dim})" for fi in hidden_fields), ""]

            # Step table with images.
            ep_img_dir = img_root / f"ep_{ep:06d}"
            ep_img_dir.mkdir(exist_ok=True)
            step_ids = list(range(s, e, args.step_stride))
            frames = {fi.name: f[fi.name][rows][::args.step_stride] for fi in image_fields}
            L += ["#### Steps", "",
                  "| step | row | " + " | ".join(f"`{fi.name}`" for fi in image_fields + table_fields) + " |",
                  "|---|---|" + "---|" * (len(image_fields) + len(table_fields))]
            for j, t in enumerate(step_ids):
                cells = [str(t), str(off + t)]
                for fi in image_fields:
                    fname = f"{fi.name}_step_{t:04d}.png"
                    save_frame(frames[fi.name][j], ep_img_dir / fname, args.image_size)
                    rel = (ep_img_dir / fname).relative_to(out_dir).as_posix()
                    cells.append(f'<img src="{rel}" width="{args.image_size}">')
                for fi in table_fields:
                    cells.append(md_escape(fmt_value(data[fi.name][t - s], prec)))
                L.append("| " + " | ".join(cells) + " |")
            L.append("")

    report_path.write_text("\n".join(L), encoding="utf-8")
    print(f"Report written to: {report_path}")


if __name__ == "__main__":
    main()
