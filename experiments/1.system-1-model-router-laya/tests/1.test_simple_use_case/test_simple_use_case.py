#!/usr/bin/env python3
"""Simple use case of the README (section 4): can Laya judge a gripper-cube distance?

The state is one-dimensional: the gripper is straight above the cube, so only
its height matters. The script sends many variants of the same question to a
running `laya-serve` and checks the answers against the ground truth:

- noul   : yes/no question "is the cube within T cm?" (and the negated
           "farther than T cm?"), over several heights, thresholds, state
           phrasings and question phrasings.
- choice : the same decision as a two-label choice (near / far).
- score  : the height as one of five distance bins.

Every request and answer is written to a log file next to this script
(`test_simple_use_case_<timestamp>.log`), followed by a summary per variant.

Only the Python standard library is used. Start the server first (README,
section 3), then run:

    python3 tests/1.test_simple_use_case/test_simple_use_case.py [--url http://127.0.0.1:8000]
"""

import argparse
import datetime
import json
import statistics
import sys
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

HEIGHTS_CM = [2, 5, 8, 10, 12, 15, 20, 30, 50]
THRESHOLDS_CM = [11, 20]

# State phrasings, from the README sentence to more compact or numeric forms.
STATES = {
    "readme": "The cube rests on the table directly below the robot gripper. The gripper is {h} cm above the cube.",
    "short": "The gripper is {h} cm above the cube.",
    "distance": "The distance between the robot gripper and the cube is {h} cm.",
    "numeric": "gripper_to_cube_distance_cm = {h}",
    "meters": "The gripper is {m} m above the cube.",
}

# noul question phrasings. `positive` is True when "yes" means "within the threshold".
NOUL_QUESTIONS = {
    "within": ("Is the cube within {t} cm of the gripper?", True),
    "less_than": ("Is the gripper less than {t} cm away from the cube?", True),
    "reachable": ("The gripper can grasp the cube only if it is closer than {t} cm. Can it grasp the cube now?", True),
    "farther": ("Is the gripper more than {t} cm away from the cube?", False),
}

SCORE_BINS = [(0, 5, "0-5 cm"), (5, 10, "5-10 cm"), (10, 20, "10-20 cm"), (20, 40, "20-40 cm"), (40, 1e9, "more than 40 cm")]


def ask(url, state, questions):
    """Send one request to /v1/systemone and return the parsed JSON response."""
    body = json.dumps({"state": state, "questions": questions}).encode()
    req = urllib.request.Request(f"{url}/v1/systemone", data=body, headers={"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def score_bin(h):
    for i, (lo, hi, _) in enumerate(SCORE_BINS):
        if lo <= h < hi:
            return i
    raise ValueError(h)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="base URL of laya-serve")
    args = parser.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = Path(__file__).resolve().parent / f"test_simple_use_case_{stamp}.log"
    log_file = log_path.open("w")

    def log(line=""):
        print(line)
        log_file.write(line + "\n")

    try:
        with urllib.request.urlopen(f"{args.url}/health", timeout=10) as resp:
            health = json.load(resp)
    except (urllib.error.URLError, OSError) as exc:
        sys.exit(f"laya-serve is not reachable at {args.url} ({exc}). Start it first (README, section 3).")

    log(f"Laya simple use case, {datetime.datetime.now().isoformat(timespec='seconds')}")
    log(f"server: {args.url}, loaded: {health.get('loaded')}, device: {health.get('device')}, "
        f"revisions: {health.get('revisions')}")
    log(f"heights (cm): {HEIGHTS_CM}, thresholds (cm): {THRESHOLDS_CM}")
    log()

    # results[(family, variant)] -> list of (height, correct, value)
    results = defaultdict(list)

    # 1. noul: heights x thresholds x states x questions
    log("=" * 100)
    log("1. noul (yes/no) questions")
    log("=" * 100)
    for t in THRESHOLDS_CM:
        for state_key, state_tpl in STATES.items():
            for q_key, (q_tpl, positive) in NOUL_QUESTIONS.items():
                question = q_tpl.format(t=t)
                log(f"\n[noul] threshold={t} cm  state={state_key}  question={q_key}")
                log(f"  Q: {question}")
                log(f"  {'height':>7} {'expected':>8} {'noul':>7} {'conf':>7} {'answer':>6}  ok")
                for h in HEIGHTS_CM:
                    state = state_tpl.format(h=h, m=h / 100)
                    ans = ask(args.url, state, {"q": {"type": "noul", "instructions": question}})["answers"]["q"]
                    expected_yes = (h < t) if positive else (h > t)
                    got_yes = ans["noul"] >= 0.5
                    ok = got_yes == expected_yes
                    for key in (("noul", f"state={state_key}"), ("noul", f"question={q_key}"), ("noul", f"threshold={t}"), ("noul", "all")):
                        results[key].append((h, ok, ans["noul"]))
                    results[("noul-curve", f"t={t} {state_key}/{q_key}")].append((h, ok, ans["noul"]))
                    log(f"  {h:>5} cm {'yes' if expected_yes else 'no':>8} {ans['noul']:>7.3f} {ans['confidence']:>7.3f} "
                        f"{'yes' if got_yes else 'no':>6}  {'OK' if ok else 'WRONG'}")

    # 2. choice: near / far
    log()
    log("=" * 100)
    log("2. choice questions (near / far)")
    log("=" * 100)
    for t in THRESHOLDS_CM:
        for state_key, state_tpl in STATES.items():
            criteria = {"near": f"closer than {t} cm", "far": f"farther than {t} cm"}
            question = "How far is the cube from the gripper?"
            log(f"\n[choice] threshold={t} cm  state={state_key}  criteria={criteria}")
            log(f"  {'height':>7} {'expected':>8} {'p(near)':>8} {'choice':>7}  ok")
            for h in HEIGHTS_CM:
                state = state_tpl.format(h=h, m=h / 100)
                ans = ask(args.url, state, {"q": {"type": "choice", "instructions": question, "criteria": criteria}})["answers"]["q"]
                expected = "near" if h < t else "far"
                ok = ans["choice"] == expected
                p_near = ans["probabilities"]["near"]
                for key in (("choice", f"state={state_key}"), ("choice", f"threshold={t}"), ("choice", "all")):
                    results[key].append((h, ok, p_near))
                log(f"  {h:>5} cm {expected:>8} {p_near:>8.3f} {ans['choice']:>7}  {'OK' if ok else 'WRONG'}")

    # 3. score: distance bins
    log()
    log("=" * 100)
    log("3. score questions (distance bins)")
    log("=" * 100)
    criteria = [label for _, _, label in SCORE_BINS]
    question = "How far is the gripper from the cube?"
    for state_key, state_tpl in STATES.items():
        log(f"\n[score] state={state_key}  bins={criteria}")
        log(f"  {'height':>7} {'exp. bin':>8} {'score':>7} {'argmax':>7}  ok")
        for h in HEIGHTS_CM:
            state = state_tpl.format(h=h, m=h / 100)
            ans = ask(args.url, state, {"q": {"type": "score", "instructions": question, "criteria": criteria}})["answers"]["q"]
            expected = score_bin(h)
            argmax = int(max(ans["probabilities"], key=ans["probabilities"].get))
            ok = argmax == expected
            for key in (("score", f"state={state_key}"), ("score", "all")):
                results[key].append((h, ok, ans["score"]))
            log(f"  {h:>5} cm {expected:>8} {ans['score']:>7.3f} {argmax:>7}  {'OK' if ok else 'WRONG'}")

    # Summary
    log()
    log("=" * 100)
    log("SUMMARY")
    log("=" * 100)
    log("accuracy = share of correct answers; spread = max - min of the returned value over all heights")
    log("(a spread close to 0 means the answer does not depend on the distance at all)")
    log("chance level: 50 % for noul/choice, 20 % for score")
    log()
    log(f"  {'family':<8} {'variant':<22} {'n':>4} {'accuracy':>9} {'spread':>7}")
    for (family, variant), rows in results.items():
        if family == "noul-curve":
            continue
        acc = 100 * sum(ok for _, ok, _ in rows) / len(rows)
        values = [v for _, _, v in rows]
        log(f"  {family:<8} {variant:<22} {len(rows):>4} {acc:>8.1f}% {max(values) - min(values):>7.3f}")

    # Monotonicity check on each noul curve: "within/less/reachable" should decrease with height,
    # "farther" should increase. Correlation sign over the heights tells if the trend is right.
    log()
    log("noul trend with height (Pearson r between height and noul; expected sign in brackets)")
    right_sign = 0
    curves = [(k, v) for k, v in results.items() if k[0] == "noul-curve"]
    for (_, name), rows in curves:
        hs = [h for h, _, _ in rows]
        vs = [v for _, _, v in rows]
        r = statistics.correlation(hs, vs) if len(set(vs)) > 1 else 0.0
        expected_sign = 1 if "/farther" in name else -1
        right_sign += (r * expected_sign) > 0
        log(f"  {name:<34} r={r:+.2f} [{'+' if expected_sign > 0 else '-'}]")
    log(f"  curves with the expected trend: {right_sign}/{len(curves)}")

    log()
    log(f"log saved to {log_path}")
    log_file.close()


if __name__ == "__main__":
    main()
