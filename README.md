# MiLa SparseDriveV2

This repository is a public release of my work adapting SparseDriveV2 for end-to-end autonomous driving on MiLa's autonomous vehicle. The implementation is a migration from MiLa's original SparseDriveV1 implementation, preserving the calibrated image projection, detection, online mapping and six-point controller interface. SparseDriveV2 improves the system with factorized path and velocity candidates and trajectory scoring. The full lab perception stack, rig integration, trained weights and recorded data are intentionally not distributed.

## Contents

- [Implementation and repository layout](#implementation-and-repository-layout)
- [Environment and local assets](#environment-and-local-assets)
- [Navigation interface](#navigation-interface)
- [Data preparation and training](#data-preparation-and-training)
- [Results and current findings](#results-and-current-findings)
- [Remaining work](#remaining-work)
- [Sources and licensing](#sources-and-licensing)

## Implementation and repository layout

The implementation is based on MiLa's existing SparseDriveV1 system and the public SparseDriveV2 planner reference. The original lab source and rig-specific integration are kept private.

![Execution pipeline: seven calibrated camera images pass through the MiLa backbone and FPN, sparse detection and mapping, V2 motion and planning, path and velocity filtering, trajectory scoring, and a six-point XY plan.](assets/execution-pipeline.svg)

The pipeline shows the wider project architecture. This public release contains the reusable core below.

| Location | Purpose |
| --- | --- |
| [mila_v2/](mila_v2/) | Preprocessing, geometry, scoring blocks, losses and routing helpers. |
| [configs/](configs/) | Shared planner specifications with synthetic example geometry. |
| [tools/](tools/) | Data preparation, vocabulary construction and offline comparison utilities. |
| [tests/](tests/) | Synthetic numerical and interface checks, including optional PyTorch tests. |
| [examples/](examples/) | A runnable synthetic demonstration and example route. |

Full model configurations, registered rig adapters, CUDA/runtime code, experiment artifacts and trained checkpoints are not distributed in this public copy.

## Environment and local assets

The full model requires Linux, an NVIDIA GPU, compatible PyTorch/MMCV/MMDetection/FlashAttention versions and the compiled deformable-aggregation extension. That rig-dependent stack remains in the private implementation.

The public core can run independently with NumPy. PyTorch dependencies are separate in [requirements-torch.txt](requirements-torch.txt).

From the repository root:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/synthetic_demo.py
python -m unittest discover -s tests -v
```

To run the neural scoring and loss tests:

```sh
python -m pip install -r requirements-torch.txt
python -m unittest discover -s tests -p test_planning.py -v
```

Recorded images, LiDAR point clouds, prepared info pickles, vocabularies, calibration/session files and replay outputs must be supplied locally for real-data work. Expected working locations include `data/infos/`, `data/kmeans_mila_v2/` and `outputs/`; these are ignored by Git.

The example spec uses synthetic geometry rather than the vehicle's measurements. No checkpoints, calibration files or private development history are included.

## Navigation interface

[RouteTarget](mila_v2/route.py) converts an externally supplied world-frame XYZ polyline and current rigid LiDAR pose into a local lookahead target. It checks route projection, direction, progress jumps and remaining coverage.

Route JSON shape (illustrative coordinates only):

```json
{"frame":"T_global","source":"independent navigation system","points":[[0,0,0],[0,100,0]],"lookahead_m":30}
```

The route and pose must share the same world frame. Looping/intersecting routes may require `initial_progress_m`; off-route or insufficient-coverage cases raise errors rather than generating substitute targets.

To exercise the route interface without a private frame runner:

```python
import numpy as np
from mila_v2.route import RouteTarget

route = RouteTarget([[0, 0, 0], [0, 100, 0]], lookahead_m=30)
target, diagnostics = route.target(np.eye(4))
print(target)  # [0, 30]: synthetic target 30 metres forward
```

The full runner consumes seven calibrated cameras, current pose/timestamp, ego state and navigation. It remains private; this release provides the route-to-target interface and synthetic checks.

## Data preparation and training

The full training workflow initializes compatible V1 perception weights and detection/map/motion anchors. Those weights, rig adapters and model-training launcher are not included here.

Navigation is a per-token JSON sidecar:

```json
{"frame_token":{"target_point":[2.0,20.0],"source":"route"}}
```

`target_point` is `[x_right, y_forward]` in the current model frame. Normal accepted provenance is `route`, `manual_navigation` or `external_navigation`; the caller must supply real targets. Missing targets are errors. `[0,0]` means a target at the car.

Prepare train and validation separately, then build vocabularies using **training data only**:

```sh
python tools/prepare_mila_v2_data.py --infos /path/to/train.pkl \
  --navigation /path/to/train_navigation.json --split train \
  --spec configs/mila_v2_spec.json --out data/infos/mila_v2/train.pkl
python tools/prepare_mila_v2_data.py --infos /path/to/val.pkl \
  --navigation /path/to/val_navigation.json --split val \
  --spec configs/mila_v2_spec.json --out data/infos/mila_v2/val.pkl
python tools/build_mila_v2_vocab.py --train-infos data/infos/mila_v2/train.pkl \
  --validation-infos data/infos/mila_v2/val.pkl --spec configs/mila_v2_spec.json
```

### Retrospective navigation targets

[build_hindsight_navigation.py](tools/build_hindsight_navigation.py) derives a coarse 5 m-spaced polyline from future recorded LiDAR poses and selects a 30 m lookahead. It omits frames without enough observed route.

```sh
python tools/build_hindsight_navigation.py --infos /path/to/train.pkl \
  --out /path/to/train_hindsight.json --report /path/to/train_report.json
```

To prepare those targets, add `--allow-retrospective-navigation --drop-missing-navigation` to the preparation command and pass that sidecar. Generate validation independently. These inputs use future recorded poses and cannot establish independent navigation performance.

Model training additionally requires an explicit retrospective-data opt-in in the private dataset integration. The public tools prepare labels and training-only vocabularies; they do not include a complete camera-to-plan training stack.

## Results and current findings

### Training and continuation

The wider project evaluated an initial V1-initialized V2 model and a longer continuation run. The continuation loaded the initial V2 checkpoint and reset the optimizer.

The longer continuation improved aggregate imitation error while worsening near-stationary behavior. That tradeoff motivated further stop-frame coverage and candidate-filter investigations.

Recorded endpoint error measures agreement with the recorded driver, not driving safety. The V1 comparator received a different future-derived maneuver input and had a different training history, so the comparison does not isolate architecture.

Detailed benchmark tables, per-recording results and trained checkpoints remain in the private experiment records.

### Evaluation and replay

The public comparison utilities operate on locally supplied trusted replay files. Slim replay uses `DRIVE_ID_infos.pkl` and `DRIVE_ID_results.pkl`; `DRIVE_ID` is a generic placeholder here. For matching outputs under `outputs/v1/` and `outputs/v2/`, compare with:

```sh
python tools/compare_planning_replays.py outputs DRIVE_ID --out outputs/metrics.json
```

The private model runner produces those replays. The public synthetic demo instead creates three artificial paths and four speed profiles and composes 12 six-point candidate trajectories without weights or recorded data.

The synthetic tests exercise masking, scene boundaries, path/velocity pairing, navigation checks and decoding. CI runs NumPy and PyTorch jobs separately; PyTorch-specific tests are skipped locally if that optional dependency is absent.

## Remaining work

- Replace future-derived ego state with timestamp-aligned causal estimates.
- Complete V2 runtime integration and evaluate full-system numerical parity and timing.
- Establish scenario-based behavior and safety criteria before controlled supervised vehicle testing.

## Sources and licensing

- Planner reference: [SparseDriveV2, bench2drive](https://github.com/swc-17/SparseDriveV2/tree/bench2drive), using the V13 reference at `e42ea59dd4946238dc65097495a9aa0708121fae`.
- [SparseDriveV2 paper](https://arxiv.org/abs/2603.29163).
- The original MiLa SparseDriveV1 implementation, lab data and rig integration are not included in this release.
- See [NOTICE.md](NOTICE.md) and the [upstream MIT notice](LICENSES/sparsedrivev2-mit.txt) for attribution and release scope.
