import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from src.arch.transB2DBiLevelDirect import transB2DBiLevelDirect
from src.arch.transB2DBiLevelWithBloodFlow import transB2DBiLevelWithBloodFlow


def _write_rgb_frame(path: Path, frame: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(path), bgr)


def _make_synthetic_dataset(root: Path) -> dict:
    data_root = root / "pkls"
    video_root = root / "videos"
    mask_root = root / "masks"
    data_root.mkdir(parents=True)

    fanshape_mask = np.ones((24, 24), dtype=np.uint8)

    for idx in range(3):
        sequence_name = f"01-{10000 + idx}+01-{10000 + idx}0"
        frame_dir = video_root / sequence_name
        mask_dir = mask_root / sequence_name
        frame_dir.mkdir(parents=True)
        mask_dir.mkdir(parents=True)

        for frame_idx in range(4):
            frame = np.zeros((24, 48, 3), dtype=np.uint8)
            frame[:, :24, :] = 80 + idx
            frame[:, 24:, 0] = 160
            frame[:, 24:, 1] = 40 + frame_idx
            frame[:, 24:, 2] = 20
            _write_rgb_frame(frame_dir / f"{frame_idx:04d}.jpg", frame)

            mask = np.zeros((24, 24), dtype=np.uint8)
            mask[6:18, 6:18] = 255
            assert cv2.imwrite(str(mask_dir / f"{frame_idx:04d}.png"), mask)

        data_dict = {
            "video_path": sequence_name,
            "b-mode-bbox": [0, 0, 24, 24],
            "doppler-bbox": [24, 0, 24, 24],
            "fanshape_bbox": [0, 0, 24, 24],
            "fanshape_mask": fanshape_mask,
            "CHD": "normal",
            "site": "01",
            "vendor": "synthetic",
            "diagnosis": {},
        }
        with open(data_root / f"{sequence_name}.pkl", "wb") as f:
            pickle.dump(data_dict, f)

    empty_exclude = root / "empty_exclude.json"
    empty_exclude.write_text('{"bad_cases": []}\n')

    return {
        "exp_name": "smoke",
        "experiment_group": "pytest",
        "lr": 1e-4,
        "lower_lr": 1e-4,
        "upper_lr": 1e-4,
        "batch_size": 1,
        "upper_batch_size": 1,
        "inference_batch_size": 1,
        "num_epochs": 1,
        "num_cpus": 0,
        "gpu_ids": [-1],
        "save_frequency": 10,
        "val_warmup": 100,
        "overwrite": True,
        "data_root": str(data_root),
        "video_root": str(video_root),
        "mask_root": str(mask_root),
        "exclude_list_train": str(empty_exclude),
        "exclude_list_val": str(empty_exclude),
        "leaveout_site": "05",
        "input_shape": [32, 32],
        "sample_time": 1.0,
        "fps": 4,
        "init_channels": 2,
        "unet_depth": 1,
        "upper_split_ratio": 0.5,
        "split_seed": 42,
        "gamma": 1.0,
        "k": 8.0,
        "lambda_dice": 1.0,
        "lambda_smooth": 0.2,
        "lambda_in": 1.0,
        "lambda_out": 0.25,
        "out_mix_alpha": 0.5,
        "eps": 1e-6,
        "sigma_min": 1e-3,
        "tau": 1.0,
        "alpha": 1.0,
    }


def _first_lower_batch(arch):
    batch = next(iter(arch.lower_train_loader))
    return (
        batch["bmode"].to(arch.device),
        batch["doppler"].to(arch.device),
        batch["color_region_mask"].to(arch.device),
    )


def test_direct_architecture_forward_loss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _make_synthetic_dataset(tmp_path)
    config["arch"] = ["transB2DBiLevelDirect", "transB2DBiLevelDirect"]

    arch = transB2DBiLevelDirect(config)
    bmode, doppler, mask = _first_lower_batch(arch)
    pred = arch.lower_net(bmode)
    loss = arch.loss(bmode, doppler, mask, pred)

    assert pred.shape == doppler.shape
    assert torch.isfinite(loss)


def test_blood_flow_architecture_forward_loss(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _make_synthetic_dataset(tmp_path)
    config["arch"] = [
        "transB2DBiLevelWithBloodFlow",
        "transB2DBiLevelWithBloodFlow",
    ]

    arch = transB2DBiLevelWithBloodFlow(config)
    bmode, doppler, mask = _first_lower_batch(arch)
    flow = arch.lower_net(bmode)
    loss = arch.loss(bmode, doppler, mask, flow)

    assert flow.shape[:2] == (bmode.shape[0], 1)
    assert flow.shape[2:] == bmode.shape[2:]
    assert torch.isfinite(loss)
