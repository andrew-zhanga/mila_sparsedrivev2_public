# MiLa SparseDriveV2 — public core

This repository is a public release of my work adapting SparseDriveV2 for end-to-end autonomous driving on MiLa's autonomous vehicle. The implementation is a migration from MiLa's original SparseDriveV1 implementation, preserving the calibrated image projection, detection, online mapping and six-point controller interface. SparseDriveV2 improves the system with factorized path and velocity candidates and trajectory scoring. The full lab perception stack, rig integration, trained weights and recorded data are intentionally not distributed.

## Project pipeline

![Seven-camera perception feeds a coarse-to-fine planner that returns a six-point XY trajectory.](assets/execution-pipeline.svg)

The diagram shows the wider project architecture. This public repository covers the reusable core below; it is not a complete camera-to-control deployment.

## Code to explore

| File | What it demonstrates |
| --- | --- |
| [mila_v2/geometry.py](mila_v2/geometry.py) | Factorizing recorded displacement into path/speed labels, composing candidates and masked clustering. |
| [mila_v2/blocks.py](mila_v2/blocks.py) | Upstream-adapted neural blocks for motion, path/velocity filtering and trajectory scoring. |
| [mila_v2/planning.py](mila_v2/planning.py) | Masked supervision, focal/BCE losses, collision labels and batch-safe final selection. |
| [mila_v2/data.py](mila_v2/data.py) | Scene-aware preprocessing, validity masks, navigation provenance and sequence resets. |
| [mila_v2/route.py](mila_v2/route.py) | Projecting an externally supplied world-frame route into a local lookahead target. |
| [configs/mila_v2_spec.json](configs/mila_v2_spec.json) | Example interface dimensions and explicitly synthetic geometry. |
| [tools/](tools/) | Preparation, training-only vocabulary construction and offline comparison utilities. |
| [tests/](tests/) | Synthetic numerical, data-contract and optional PyTorch tests. |

Model-frame coordinates are **x right, y forward, metres**. The example contract uses six plan points at 0.5-second intervals and 10 Hz observations. Spec dimensions are illustrative, not measurements of a real vehicle.

## Run the synthetic example

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/synthetic_demo.py
python -m unittest discover -s tests -v
```

The example creates three artificial paths and four speed profiles, composes 12 six-point candidate trajectories, and projects a synthetic route target. It runs without private files, model weights, camera images, CUDA or MMDetection. It demonstrates the geometry/interface code; it does not run a trained planner.

PyTorch-specific scoring/loss tests are explicitly skipped when PyTorch is absent. To run them:

```sh
python -m pip install -r requirements-torch.txt
python -m unittest discover -s tests -p test_planning.py -v
```

CI has separate NumPy and PyTorch jobs. A passing core test suite does not validate the excluded full perception/planning graph.

## Data and navigation contracts

Preprocessing tools accept locally supplied trusted info pickles and a per-token navigation sidecar. A genuine target has this shape:

```json
{"example_frame":{"target_point":[0.0,30.0],"source":"route"}}
```

Use genuine route/manual/external navigation provenance when supplying real inputs. `[0,0]` means a target at the current origin, not missing navigation. Keep training and validation scenes separate; the vocabulary builder only clusters the training split.

`tools/build_hindsight_navigation.py` is included to make the offline research condition explicit: it derives targets from future recorded poses, requires an opt-in downstream, and cannot establish independent navigation performance. No generated targets or recorded poses are included. Only load pickle files from sources you trust.

`RouteTarget` accepts a polyline and current rigid pose in the same world frame. It checks projection, progress, heading and remaining coverage; it is not a map service, localization system or live route planner.

## What is intentionally excluded

- Model checkpoints, optimizer states and other binary training artifacts.
- Recorded images, LiDAR clouds, annotations, prepared datasets and replay files.
- Actual vehicle dimensions, calibration, transforms and control settings.
- Lab baseline/perception/runtime code and rig-specific model/dataset adapters.
- Machine-specific experiment launchers, per-recording results and frame identifiers.
- The private development repository's Git history.

This public snapshot is independent of the private development history. Real-system integration requires approved local components and verified data/calibration. No vehicle-control readiness or real-world safety claim is made.

## Attribution

The factorized scoring blocks are adapted from [SparseDriveV2](https://github.com/swc-17/SparseDriveV2/tree/bench2drive), using its V13 planner reference. The project work centers on integration, data/coordinate contracts, supervision, candidate handling, evaluation and debugging—not inventing the upstream architecture.

See [NOTICE.md](NOTICE.md) and the [upstream MIT notice](LICENSES/sparsedrivev2-mit.txt) for source attribution and release scope.
