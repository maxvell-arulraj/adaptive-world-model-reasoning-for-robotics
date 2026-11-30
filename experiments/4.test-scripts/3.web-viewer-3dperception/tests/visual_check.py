#!/usr/bin/env python
"""Screenshot the viewer on one state of a run folder with headless Chromium (no clicking needed).

The page is loaded programmatically through ``window.__PERCEPTION_TEST_RUN__`` (see index.html);
the run folder itself is only read. Standard library only.

Example:
  python tests/visual_check.py ../2.episode-to-3dperception-convertion/outputs/cube_single_expert/<run> \\
      --index 65 --out /tmp/viewer_step65.png
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VIEWER_DIR = HERE.parent
CHROMIUMS = ("chromium-browser", "chromium", "google-chrome", "google-chrome-stable")


def screenshot(page: Path, out: Path, window: str, work: Path, browser: str | None) -> str:
    """Render `page` to `out` with the first working browser; returns the browser used."""
    candidates = [browser] if browser else [*CHROMIUMS, "firefox"]
    errors = []
    for name in candidates:
        exe = shutil.which(name)
        if not exe:
            continue
        if "firefox" in name:
            # --no-remote and a private profile avoid the lock of an already running Firefox.
            profile = work / "firefox-profile"
            profile.mkdir(exist_ok=True)
            cmd = [exe, "--headless", "--no-remote", "--profile", str(profile), f"--window-size={window.replace(',', ',')}",
                   "--screenshot", str(out), page.as_uri()]
        else:
            cmd = [exe, "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars", f"--window-size={window}",
                   "--virtual-time-budget=5000", f"--screenshot={out}", page.as_uri()]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as ex:
            errors.append(f"{name}: {ex}")
            continue
        if out.is_file():
            return name
        errors.append(f"{name}: no screenshot written")
    sys.exit("No browser managed to render the page:\n  " + "\n  ".join(errors or ["none of chromium / chrome / firefox found on PATH"]))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_folder", type=Path, help="Run folder holding the perception JSON and images/")
    p.add_argument("--index", type=int, default=0, help="State index to display (default: 0)")
    p.add_argument("--out", type=Path, default=Path("viewer_check.png"), help="Screenshot path")
    p.add_argument("--window", default="1500,1000", help="Browser window size WIDTH,HEIGHT (default 1500,1000)")
    p.add_argument("--keep", action="store_true", help="Keep the generated test page and print its path")
    p.add_argument("--browser", default=None, help="Browser executable to use (default: chromium/chrome, then firefox)")
    args = p.parse_args()

    run_folder = args.run_folder.resolve()
    jsons = sorted(run_folder.glob("*.json"))
    if not jsons:
        sys.exit(f"No JSON file in {run_folder}")
    doc = json.loads(jsons[0].read_text(encoding="utf-8"))
    if not isinstance(doc.get("states"), list):
        sys.exit(f"{jsons[0]} has no `states` array")

    work = Path(tempfile.mkdtemp(prefix="perception-viewer-check-"))
    shutil.copy(VIEWER_DIR / "viewer-core.js", work / "viewer-core.js")
    (work / "test_run.js").write_text(
        "window.__PERCEPTION_TEST_RUN__ = " + json.dumps({
            "doc": doc, "imageBase": run_folder.as_uri() + "/", "index": args.index, "label": run_folder.name}) + ";\n",
        encoding="utf-8")
    html = (VIEWER_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace('<script src="viewer-core.js"></script>', '<script src="test_run.js"></script>\n<script src="viewer-core.js"></script>', 1)
    page = work / "index.html"
    page.write_text(html, encoding="utf-8")

    out = args.out.resolve()
    used = screenshot(page, out, args.window, work, args.browser)
    print(f"screenshot -> {out}  (browser: {used})")
    if args.keep:
        print(f"test page  -> {page}")
    else:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
