# Experiment 2: results and omitted outputs

Key findings of the fourteen router tests. The logs, runs and frames behind them are not in the repository; the test
READMEs give the commands that recreate them.

## What is not in the repository, and why

| Omitted output | Size | How it is recreated |
|---|---|---|
| Closed-loop runs of tests 9 to 14 (`runs/`: per-step JSON) | 226 MB, 164 files | the run scripts of each test (simulator venv, router on the GPU) |
| Frames of those runs (PNG) | 153 MB, 8,463 files | the same scripts |
| Logs of every test (`*.log`, `*.out`) | 19 MB, 414 files | written by every test script |
| Replay results of test 8 (`test_episode_replay_*.json`), simulator check outputs, a hand-written comparison of the test 14 runs | 7 MB | `test_episode_replay.py`, `check_simulator.py`; the comparison numbers are kept below |
| Expert records of episodes 42 to 70 (test 8) | 16 MB, 29 files | `extract_episode.py` through `prepare_episodes.py` of experiment 5 (identical apart from the timestamp; git-ignored, kept locally) |

## Main conclusions

* **The model reads, it does not compute.** Subtracting coordinates, comparing offsets or computing a distance fails
  (tests 3 and 4); the same decisions reach 95 to 100 % once the code writes the offsets as "the gripper must move
  13 cm in the +Z direction", and consequences ("the gripper must not move in the +X direction") rather than bare
  facts.
* **Rules in the goal turn it into a policy.** Perception questions score 88.7 % but "what should the robot do next?"
  is at chance (32.2 %) in test 3; with ordered rules in the goal the next action is right in every phase from test 5
  on.
* **Close calls and unclear cases need checks in code.** Below a 2 cm gap between the deciding offsets the accuracy
  falls to 67 to 80 %; on unclear situations the model is confidently wrong, so an "ask the planner" option or a
  probability threshold does not catch them, while a yes/no gate or a code rule does.
* **On real episodes it is accurate.** After the wording and rule fixes, the next action is right on 99.9 % of 1,489
  unseen dataset steps (test 8), and in the simulator the router finishes the single-cube task in 66 steps against 73
  for the expert and stacks two cubes in 5 of 5 scenes (test 9).
* **Latency**: 0.1 to 0.4 s per question; a full decision (next action plus movement) takes about 0.73 s per case
  with `shared_prefix` and a fixed movement request, against 1.0 to 1.3 s question by question (test 7).

## Results by test

**1. 4-bit loading.** The backbone loads in 4-bit NF4 with 2.905 GiB allocated; in bf16 it would need 7.83 GiB, more
than the 7.62 GiB of the GPU. A 25-token forward pass takes 132.6 to 142.5 ms after the warm-up.

**2. Engine through the patch.** The unmodified OpenJev `DecisionEngine` runs through `patch_openjev()` (248
`Linear4bit` layers, none left unquantized), answers the upstream example correctly at p = 0.99997, takes 145 ms per
call and peaks at 3.10 GiB.

**3. Simple use cases.** OpenJev-4B scores higher than Laya on every question family (yes/no 95.6 % against 61.7 %;
five distance bins 68.9 % against 26.7 %). Its errors are threshold and unit errors ("within 20 cm" is read as
inclusive; every off-edge yes/no error uses metres). Planning answers skip the current step (finger command 25 %),
and latency grows with the number of options and the length of the state.

**4. 3-D distance.** Raw coordinates work on one axis (88 to 90 %) and fail on two or three (42 to 55 %); signed
wordings such as "dX = +13 cm" invert the sign (0 %, mean p 0.93 on the wrong answers), while "the gripper must move
..." has no sign inversion in 852 answers. One small decision per call works (axis, sign and step 100 % in the chain
of stage 6), and obstacles must be written as their consequence (the per-axis check misses all 22 blocking cases;
the consequence sentence catches 40 of 40).

**5. Pick and place.** The first round reaches 64.9 %, and confidence does not flag the errors (45.5 % of the wrong
answers have p of at least 0.9). Ordered rules plus a situation that states consequences (`rules_first`,
`affordance_v2`) reach 100 %, and the whole chain gets 119 of 120 cases right end to end.

**6. Diagonal moves and escalation.** Escalation only works as a yes/no gate whose question uses the words of the
situation (an extra "ask the planner" option caught at most 4 of 12, a 0.7 probability threshold 0 of 12). Final
design: next action 144 / 144, escalation 54 / 54 with 0 false escalations, 98.0 % end to end on 198 cases; listing
the displacements largest first raised the axis pair from 83.3 % to 91.7 %.

**7. Path computer for unclear moves.** The next action is right on 60 of 60 cases in every run. Letting the model
choose a "path computer" option fails; a code rule (pair margin of 2 cm or less, then top probability below 0.5)
hands every unclear move over and leaves 24 of 26 kept moves entirely right (92.3 %, against 78.3 % when the model
answers every move). `shared_prefix` with one fixed movement request gives the same answers 1.8 times faster.

**8. Replay of dataset episodes.** One flat question beats two levels (71.6 % against 58.1 % on episode 42). Three
wording fixes take episode 42 to 74 / 74 and episodes 43 to 50 to 587 / 589. On the held-out episodes 51 to 70 (1,489
steps): next action 99.2 %, axes 99.8 %, signs 100 %, step sizes 94.2 %; 11 of the 12 errors send the same gripper
command as the label. The weak point is a 1 cm residual (56.9 % with 2 cm as the smallest step); a 1 cm step and two
rule fixes raise the next action to 99.9 %.

**9. Closed loop in the simulator.** The simulator replays the expert's actions with 0.00 mm of error. With the first
rules the router does not finish (19 grasp attempts, step cap at 219); after two rule fixes it finishes episode 42 in
66 steps (expert 73), 1.6 cm from the target, with answers agreeing with the rules on 65 of 66 steps. With two cubes it
stacks both on 5 of 5 scenes in 104 to 137 steps; 27 of its 31 wrong next actions on unseen scenes are dips near the
10 cm "high" line.

**10. Confidence network in the loop.** A yaw command aligns the first close to 0.0 to 1.7 degrees (43 to 44 degrees
without). The round 1 flag never fires; the round 2 flag makes 10 escalations on one cube, all on real mistakes, and
15 on two cubes, all false alarms. On episode 99 every router run ends at the step cap, alternating lift and lower.

**11. Step options of 0.5, 1 and 2 cm.** 11 of 11 scenes finish (10 of 11 before), and episode 99 succeeds, but runs
take a median of 30 % more steps because, with 10 cm or more to go, the router answers 1 cm on 526 of 569 steps.

**12. Step and axes wording.** The `two_options` wording makes the long-range step answers right 75 % of the time
(7.6 % in test 11) and moves entirely right 84 to 88 % (37 to 46 %); every scene finishes. Two-cube runs get slower
(median 194 steps) because the lift loops at the edge of "high".

**13. Rule margin.** A margin at the edge of "high" removes the rule policy's flips between carrying and lifting
(episode 99: from the step cap to 89 steps). On scene 42-43 the router goes from 198 to 107 steps, the lowest of any
test; the 2 cm "above the target" band remains a second line without margin.

**14. Round 3 and round 4 networks.** On the four scenes the router completes stably, no network intervenes (390
judged steps each). All three detect the loop on episode 99: the GRU networks from step 74, 4 steps after the first
post-hoc positive, the MLP from step 132; against the post-hoc labels the MLP has 56 true and 2 false positives, the
GRU networks 141 to 149 true and 3 false. Applied mode changes nothing there, because the rule stand-in returns the
router's own proposal at every intervened step. A judgement takes 0.5 ms (MLP) to 1.6 ms (GRU).
