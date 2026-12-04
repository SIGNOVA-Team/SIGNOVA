# Global-position-v1 feature experiment

## Status

This is a controlled experiment definition only. No training has been run and
no checkpoint or SI Test report has been changed.

The experiment starts from the existing preprocessing contract and enables the
versioned `global_position_v1` representation. The default `raw_63` path and
all existing checkpoints remain unchanged.

## Feature schema

The raw extraction format is `(T, 2, 63)`: two fixed left/right hand slots,
21 landmarks per hand, and MediaPipe `(x, y, z)` coordinates. The experiment
uses `--coordinate-normalization hand_centric`, so the first 63 channels retain
the existing wrist-centered, palm-scaled hand features. The appended global
channels are computed from finite interpolated coordinates before that local
normalization, so wrist location is not lost.

For each hand, nine channels are appended:

| Channels | Meaning |
|---|---|
| 63:66 | Own wrist `(x, y, z)` in native MediaPipe coordinates |
| 66:69 | Other wrist minus own wrist |
| 69:72 | Frame-to-frame own-wrist velocity |

The model input is therefore `(B, T, 2, 72)`. The original `(T, 2)` hand
detection mask remains unchanged. Global channels are zeroed when the required
hand observations are unavailable. Velocity is zeroed unless both adjacent
frames have a valid observation for that hand. All outputs are finite.

`global_coordinate_scale` defaults to `1.0` and is serialized in the
preprocessing configuration. This keeps the native coordinate convention
explicit while allowing a controlled scale comparison later.

## Controlled protocol

- Training split: SI Train only.
- Model-selection split: SI Dev only.
- New output directory: `isharah500/checkpoints/experiments/si_global_position_v1_15ep`.
- Keep seed, optimizer, batch size, learning rate, weight decay, gradient clip,
  and early stopping equal to the frozen baseline unless the experiment record
  explicitly changes one setting.
- Do not use SI Test for tuning or evaluation.

## Windows smoke command

Run from the project root. This command uses real data and writes only to the
new experiment directory:

```powershell
& "python" .\isharah500\src\isharah_training.py --project-root "." --data-root "<DATA_ROOT>" --output-dir ".\isharah500\checkpoints\experiments\si_global_position_v1_smoke" --feature-representation global_position_v1 --coordinate-normalization hand_centric --global-coordinate-scale 1.0 --batch-size 2 --smoke-samples 2 --epochs 1 --device cuda --smoke
```

## Windows full-training command

Do not run until the smoke test and focused tests are reviewed:

```powershell
& "python" .\isharah500\src\isharah_training.py --project-root "." --data-root "<DATA_ROOT>" --output-dir ".\isharah500\checkpoints\experiments\si_global_position_v1_15ep" --feature-representation global_position_v1 --coordinate-normalization hand_centric --global-coordinate-scale 1.0 --batch-size 8 --epochs 15 --learning-rate 0.001 --weight-decay 0.0001 --gradient-clip 5.0 --seed 42 --early-stopping-patience 5 --device cuda --train
```

Evaluation should report SI Dev GER, Exact Match, substitutions, deletions,
insertions, blank fraction, predicted lengths, and the target-length `>=5`
deletion bucket using the existing canonical utilities. No held-out result is
part of this experiment definition.
