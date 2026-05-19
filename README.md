# XCalibAD

Public release scaffold for the pairwise Doppler experiments `08` and `09` from
`motionGuidedAnomalyDetection`.

This repository intentionally contains only the code path used by:

- `scripts/pairwiseDoppler/08.transB2DBiLevelWithBloodFlow.yaml`
- `scripts/pairwiseDoppler/09.transB2DBiLevelDirect.yaml`

## Environment

The original project was run with the conda environment `motionGuide`.

```bash
conda activate motionGuide
pip install -r requirements.txt
```

PyTorch and TorchVision installation is platform/CUDA-specific, so install the
matching builds for your machine if they are not already present in the conda
environment.

## Training

Edit the data paths in the YAML config to point at your prepared pairwise
Doppler pickle/video/mask folders, then run:

```bash
python train.py -c scripts/pairwiseDoppler/08.transB2DBiLevelWithBloodFlow.yaml
python train.py -c scripts/pairwiseDoppler/09.transB2DBiLevelDirect.yaml
```

Use `-g x` for all visible GPUs, `-g <id>` for a single GPU override, or set
`gpu_ids: [-1]` in a config for CPU smoke tests.

## Inference

After training, point `test.py` at an experiment folder containing `config.yaml`
and checkpoints:

```bash
python test.py -p logs/pairwiseDoppler/08.transB2DBiLevelWithBloodFlow -c best
python test.py -p logs/pairwiseDoppler/09.transB2DBiLevelDirect -c best
```

## Data Notes

The public scaffold includes empty bad-case exclude-list placeholders at:

- `src/preprocessing/pairwiseDoppler/bad_quality_cases_train.json`
- `src/preprocessing/pairwiseDoppler/bad_quality_cases_val.json`

Replace these with your local quality-control lists if needed.

## Tests

```bash
pytest
```

The included tests generate tiny synthetic inputs and verify that both released
architectures can be constructed and produce finite losses.
