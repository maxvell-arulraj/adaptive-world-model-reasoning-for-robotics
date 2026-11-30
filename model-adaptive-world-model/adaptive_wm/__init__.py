"""Adaptive reasoning system: System 1 router + confidence gate + LeWM/CEM computed path.

Modules:

* ``paths``: locations of the reused components (router experiment, experiment 5, LeWM clone, data) and the
  ``sys.path`` set-up that imports them unchanged;
* ``gate``: the round 9 confidence network of experiment 5 as an on-line gate (features, history window, causal
  summaries, threshold, scope);
* ``world_model``: the LeWM checkpoint rebuilt from the blocks of ``model-leworld-model/original-lewm`` (``jepa.py``,
  ``module.py``) plus the action normalizer and the image transform of its training;
* ``cem``: the cross-entropy-method solver of ``stable_worldmodel`` 0.1.1, ported line by line;
* ``goals``: goal images for the planner (the expert frames of the scene's own dataset episode);
* ``planner``: the world-model branch (goal, plan, executed block, warm start, records);
* ``loop``: the closed loop of test 14 (stage 13 code) with the gate and the two branches.
"""
