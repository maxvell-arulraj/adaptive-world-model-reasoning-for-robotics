# Test 8: replay of real dataset episodes

Tests 5 to 7 scored the router on generated cases. This test replays recorded expert episodes of the OGBench dataset
`cube_single_expert.h5`, read through the perception JSON of
[episode_to_perception.py](../../../4.test-scripts/2.episode-to-3dperception-convertion/episode_to_perception.py), and
asks at every step whether OpenJev-4B gives the next action that the goal rules expect and, for a move, the right axes,
signs and step sizes. It also compares a flat nine-option question with a two-level one and tunes the wording of the
goal and the situation one change at a time. [Test 9](../9.test_closed_loop/README.md) closes the loop.

[Results](../../RESULTS.md) · [Tests](../README.md) · Previous: [test 7](../7.test_pick_place_path/README.md)

## Test design

- **Episodes.** Episode 42 tunes the wording, 43 to 50 choose between the two best combinations, 51 to 70 give the
  held-out score. The dataset's plan oracle chains several pick-and-place cycles on one target and the later cycles
  re-grasp a cube already on the target, so only **cycle 1** is in scope (73 to 77 steps of 0.05 s).
- **Records** ([extract_episode.py](extract_episode.py), standard library only). Per step: offsets in whole centimetres
  (the JSON is in metres; 0 cm components are left out of the text), finger state, cycle, phase label, expected move,
  the full `Goal: ... Current situation: ...` text and the expert action. A cycle ends when the fingers are open again
  after the held cube was released; `--all-cycles` keeps every cycle in scope.
- **Finger state**, first rule that applies: a held block is `holding`; shut fingers (closure ≥ 0.35) are `closing` or
  `opening` while moving (closure velocity beyond ±0.3), else `holding` with the cube between them, `closed_empty`
  without; half-closed fingers (0.12 to 0.35) are `open` (jitter) unless the cube is between them, then they follow the
  velocity or a commanded close (command ≥ 0.5); below 0.12 the gripper is `open` unless a close is commanded.
- **Phase label** (the expected next action, rules in the order of the goal). Holding: "release the cube" when the cube
  rests on the target, "lower the cube onto the target" above the target, "lift the cube" below 10 cm, else "move above
  the target". `opening`: "release the cube" at the target, else "open the gripper". `closed_empty`: "open the gripper".
  `closing`: "close the gripper on the cube". Open: "nothing, the task is finished" with the cube at the target (4 cm),
  "close the gripper on the cube" within 1 cm on every axis, "lower the gripper onto the cube" directly above it
  (within 2 cm sideways, over 1 cm to go down), else "move above the cube".
- **Expected move**: X, Y or XY for the two "move above" phases, Z for lowering and lifting; per axis, the largest step
  of 1, 2, 5, 10 and 20 cm that does not go past the remaining distance; yaw is not asked. As a check of the labels, a
  saturated expert component (magnitude 0.5 or more) on an axis the phase constrains must have the implied sign.
- **Replay** ([test_episode_replay.py](test_episode_replay.py)). `flat`: "What should the robot do next?" with the nine
  labels as described options. `two_levels`: a gripper question (four gripper actions or "keep the gripper as it is, it
  must move") and a move question (five moves) in one request; `two_requests` sends the second only when needed. After
  a move, one movement request: axes (X, Y or XY), sign and step of X and Y, or the step alone on a vertical move.
  Movement answers count only where the next action is right; a move is entirely right when axes, signs and steps are.
- **Wording** ([test_wording_flat.py](test_wording_flat.py)): variants that each change one thing in the first-draft
  goal, situation or option descriptions, then four combinations; next action only, plus a check group of cycle 2
  steps labelled "open the gripper" or "finished". The winner, `combo_directly_words`, is the default (`tuned`) wording.
  The scripts hold the final rules and options, so the two-level and wording comparisons do not come back exactly.

## How to run

All commands run from the experiment folder; the replay needs the experiment venv and a CUDA GPU (setup in the
[experiment README](../../README.md)). The git-ignored records are rebuilt first with the test 9 venv (it has `h5py`,
`hdf5plugin`, `numpy` and `Pillow`) from the dataset in `datasets/stablewm-data/datasets/ogbench/` of the repository.

```bash
# Command Breakdown:
# tests/9.test_closed_loop/.venv/bin/python -> the Python of the test 9 venv
# ../5.router-confidence-network/4.training-round-3/prepare_episodes.py
#                     -> per episode: episode_to_perception.py (steps 0 to 201, no images) on the dataset under the
#                        repository root (--dataset for another path), then extract_episode.py with the default wording
#   --episodes 42-70  -> the episodes to prepare (inclusive range)
#   --out-dir /tmp/stage8 -> work folder: perception JSON in perception/, records and extraction logs in records/
# mkdir -p, mv        -> create holdout/ (-p: no error if it exists), then move the records to where the replay, tests
#                        9 to 13 and experiment 5 read them: episode 42 into the test folder, 43 to 70 into holdout/
#                        ({43..70} is expanded by the shell into 28 file names)
tests/9.test_closed_loop/.venv/bin/python ../5.router-confidence-network/4.training-round-3/prepare_episodes.py --episodes 42-70 --out-dir /tmp/stage8
mkdir -p tests/8.test_episode_replay/holdout
mv /tmp/stage8/records/episode-42_steps.json tests/8.test_episode_replay/
mv /tmp/stage8/records/episode-{43..70}_steps.json tests/8.test_episode_replay/holdout/
```

```bash
# Command Breakdown:
# .venv/bin/python    -> the Python of the experiment venv, on all three lines
# tests/8.test_episode_replay/test_episode_replay.py -> loads the 4-bit engine; at every step in scope asks the next
#                        action, then the movement request after a move; writes test_episode_replay_<timestamp>.log/.json
#   --records <files> -> records to replay (default episode-42_steps.json); {51..70} expands to the held-out episodes.
#                        Other options: --designs flat two_levels two_requests (default flat), --execution-mode
#                        (default shared_prefix), --microbatch (OpenJev branch microbatch size, default 8)
# extract_episode.py --json <file> --wording first_draft --out-dir /tmp/stage8-first-draft -> episode 42 from the
#                        perception JSON that the first block wrote to /tmp/stage8/perception/ (the * patterns match
#                        its timestamped folder and file), with the first-draft text that the variants edit, kept apart
# test_wording_flat.py -> next action only, each variant on every step in scope; writes test_wording_flat_<timestamp>.log
#   --records <files> -> required: first-draft records (tuned records are refused)
#   --variants <names> -> here the first draft, the "directly above" change and the kept combination (default: every
#                        variant of VARIANTS in the script); --microbatch defaults to 16
.venv/bin/python tests/8.test_episode_replay/test_episode_replay.py --records tests/8.test_episode_replay/holdout/episode-{51..70}_steps.json
.venv/bin/python tests/8.test_episode_replay/extract_episode.py --json /tmp/stage8/perception/cube_single_expert/*_episode-42_steps-0-201/*.json --wording first_draft --out-dir /tmp/stage8-first-draft
.venv/bin/python tests/8.test_episode_replay/test_wording_flat.py --records /tmp/stage8-first-draft/episode-42_steps.json --variants base move_directly combo_directly_words
```

## Outputs

All git-ignored: the records (`episode-42_steps.json`, `holdout/episode-<id>_steps.json`), the extraction logs
`extract_episode_<id>_<timestamp>.log` (per-step table, cycles, agreement with the expert), `test_episode_replay_<timestamp>.log`
with a `.json` of per-step answers and probabilities, and `test_wording_flat_<timestamp>.log` (right answers per phase).
