# Experiment 4: dataset tools

Three tools around the OGBench cube dataset `cube_single_expert.h5` (download steps in the
[root README](../../README.md)). Each tool writes its outputs to an `outputs/` folder next to its script, which is
git-ignored.

| Folder | Tool | Used by |
|---|---|---|
| [1.dataset-structure-analysis](1.dataset-structure-analysis/README.md) | Markdown report of an HDF5 trajectory file: layout, field relationships, per-episode tables with frames | exploring a dataset |
| [2.episode-to-3dperception-convertion](2.episode-to-3dperception-convertion/README.md) | one episode to a "perception" JSON: numbers and discrete states per step, the expert action, the camera model | the expert records of experiments 2 and 5, the round 1 dataset of experiment 5 |
| [3.web-viewer-3dperception](3.web-viewer-3dperception/README.md) | single-page browser viewer of the perception JSON, with 3D overlays projected on the dataset frames | inspecting converted episodes |

The converter has unit tests (`2.episode-to-3dperception-convertion/tests/`, the dataset tests skip when the dataset is
absent); the viewer has browser tests (`3.web-viewer-3dperception/tests/`).
