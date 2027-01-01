# Attribution and release scope

The factorized-scoring blocks in `mila_v2/blocks.py` are adapted from the public SparseDriveV2 V13 planner on the `bench2drive` branch, reference commit `e42ea59dd4946238dc65097495a9aa0708121fae`. The upstream copyright and MIT notice are preserved in `LICENSES/sparsedrivev2-mit.txt`.

Upstream project: https://github.com/swc-17/SparseDriveV2/tree/bench2drive

This public source snapshot demonstrates the reusable preprocessing, planner-core and route-interface work developed during a SparseDrive V1-to-V2 integration project.

Excluded: the lab baseline and perception/runtime source, rig-specific adapters and calibrations, actual vehicle measurements, weights and optimizer states, raw recordings, generated data, recording identifiers, machine-specific experiment scripts and private Git history.

All bundled examples and test fixtures are synthetic. Geometry in the example spec is illustrative. No lab benchmark numbers or deployment claims are made by this release.

Upstream SparseDriveV2 code retains its MIT license. Lab-specific code, data and assets are not included in this release.
