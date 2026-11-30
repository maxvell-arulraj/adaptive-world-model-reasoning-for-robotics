# Test 4: rewording test 3 for SemIf

Test 3 used the wording tuned for OpenJev. This test asks its questions, with the same ground truth, under several
wordings, to see how far SemIf gets once the prompts are written for it. Each type of question ("family") keeps one
question text and one set of options for all its cases, the option descriptions saying when each option applies; states
never reorder objects or axes, and SemIf's system text, prompt layout and readout stay unchanged. A wording is chosen on
the cases of test 3, then scored on hold-out cases with other values (heights, thresholds, positions).

[All tests](../README.md) · [Experiment README](../../README.md) · Previous: [test 3](../3.test_simple_use_case/README.md) ·
Next: [test 7](../7.test_pick_place_path/README.md)

## How to run

```bash
# Command Breakdown:
# .venv/bin/python -> the venv's Python (setup in the experiment README); run from the experiment folder
#   tests/4.test_simple_use_case_wording_tuning/test_wording_tuning.py -> the sweep script; it imports the cases of test
#                    3 and writes test_wording_tuning_<timestamp>.log in its own folder (full sweep: about 18 minutes)
#   --one-state      -> instead of the sweep, score one state style for all the questions of a section
# Optional: --families closer next_action (only these families, default all 15), --model <Hugging Face id or local
#   folder>, --revision <commit>, --device <device> (default cuda)
.venv/bin/python tests/4.test_simple_use_case_wording_tuning/test_wording_tuning.py
.venv/bin/python tests/4.test_simple_use_case_wording_tuning/test_wording_tuning.py --one-state
```

## Results and omitted logs

- With one state style for all the questions, as a router needs, the rail goes from 62.6 % to 76.9 % on hold-out cases
  by rewording alone, and to 86.3 % when the state also gives the distances. The 3-D section goes from 51.4 % to 78.6 %.
- The 1-D distance section does not gain (91.8 % against 92.7 % on the hold-out), so the wording of test 3 stays.
- On the tuning cases, reworded SemIf scores 77.6 % on the rail against 74.4 % for OpenJev, and 74.3 % in 3-D, the same
  as OpenJev; OpenJev was not reworded, so this sets tuned SemIf against untuned OpenJev.
- Conditions in the options are the strongest lever. Comparisons need the number from the code (rewording helps little
  on them, while giving the distance takes them above 90 %), and text states score above JSON.

The run logs are not in the repository; the script recreates them.
