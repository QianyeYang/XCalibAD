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

## Data Folder Structure

The YAML configs use three dataset roots:

- `data_root`: pickle metadata files, one `.pkl` per sequence
- `video_root`: extracted RGB video frames as `.jpg`
- `mask_root`: precomputed Doppler color-region masks as `.png`

Each pickle file should contain a `video_path` value. That value is used as the
relative folder name under both `video_root` and `mask_root`.

Example:

```text
data/
└── pairwiseDoppler/
    ├── metadata/                         # data_root
    │   ├── 01-10001+01-100010.pkl
    │   ├── 01-10002+01-100020.pkl
    │   └── 02-20001+02-200010.pkl
    ├── frames-fps16/                     # video_root
    │   ├── 01-10001+01-100010/
    │   │   ├── 000000.jpg
    │   │   ├── 000001.jpg
    │   │   └── ...
    │   ├── 01-10002+01-100020/
    │   │   ├── 000000.jpg
    │   │   └── ...
    │   └── 02-20001+02-200010/
    │       ├── 000000.jpg
    │       └── ...
    └── diffmask-fps16/                   # mask_root
        ├── 01-10001+01-100010/
        │   ├── 000000.png
        │   ├── 000001.png
        │   └── ...
        ├── 01-10002+01-100020/
        │   ├── 000000.png
        │   └── ...
        └── 02-20001+02-200010/
            ├── 000000.png
            └── ...
```

For this example, set the config paths as:

```yaml
data_root: data/pairwiseDoppler/metadata
video_root: data/pairwiseDoppler/frames-fps16
mask_root: data/pairwiseDoppler/diffmask-fps16
```
