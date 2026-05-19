import os
import json
from glob import glob
from itertools import cycle

import pickle
import imageio.v3 as iio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.models.video import r3d_18
from tqdm import tqdm
import numpy as np

from src.arch.baseArch import BaseArch
from src.model.unet import UNet3D
from src.dataloader.pairwiseDoppler_v2 import (
    BModeDopplerDatasetV2,
    BModeDopplerHealthyDatasetV2,
    BModeDopplerAnomalyDatasetV2,
    filter_healthy_samples,
    split_healthy_data_by_siteNvendor,
    load_exclude_list,
    restore_from_sliding_windows_1d,
)


class BMode2DBloodFlowUNet(nn.Module):
    """UNet-based model for B-mode to blood-flow map translation."""

    def __init__(self, input_channels=3, output_channels=1, init_channels=16, depth=4):
        super().__init__()
        self.unet = UNet3D(
            in_channels=input_channels,
            out_channels=output_channels,
            init_channels=init_channels,
            depth=depth,
            downsample_temporal=True
        )

    def forward(self, bmode_clip: torch.Tensor) -> torch.Tensor:
        return self.unet(bmode_clip)


class UpperErrorPredictor(nn.Module):
    """Predicts (mu_in, s_in_raw, mu_out, s_out_raw) from B-mode clips."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.backbone = r3d_18(pretrained=False)
        self.backbone.stem[0] = nn.Conv3d(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=(3, 7, 7),
            stride=(1, 2, 2),
            padding=(1, 3, 3),
            bias=False
        )
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, 4)

    def forward(self, bmode_clip: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.backbone(bmode_clip)  # (N, 4)
        mu_in = out[:, 0]
        s_in_raw = out[:, 1]
        mu_out = out[:, 2]
        s_out_raw = out[:, 3]
        return mu_in, s_in_raw, mu_out, s_out_raw


class transB2DBiLevelWithBloodFlow(BaseArch):
    def __init__(self, config):
        super().__init__(config)
        self.parse_config(self.config)

        self.lower_net = BMode2DBloodFlowUNet(
            input_channels=3,
            output_channels=1,
            init_channels=self.config.get('init_channels', 64),
            depth=self.config.get('unet_depth', 4)
        ).to(self.device)
        self.net = self.lower_net  # BaseArch uses self.net for logging/modes

        self.upper_net = UpperErrorPredictor(in_channels=3).to(self.device)

        self.enable_multi_gpu()

        self.opt_lower = torch.optim.Adam(self.lower_net.parameters(), lr=self.lower_lr)
        self.opt_upper = torch.optim.Adam(self.upper_net.parameters(), lr=self.upper_lr)

        self.set_dataloader()

    def parse_config(self, config: dict) -> None:
        super().parse_config(config)

        self.lower_lr = float(config.get('lower_lr', config.get('lr', 1e-4)))
        self.upper_lr = float(config.get('upper_lr', config.get('lr', 1e-4)))
        self.upper_batch_size = int(config.get('upper_batch_size', self.batch_size))
        self.inference_batch_size = int(config.get('inference_batch_size', 4))
        self.upper_split_ratio = float(config.get('upper_split_ratio', 0.5))
        self.split_seed = int(config.get('split_seed', 42))
        self.leaveout_site = config.get('leaveout_site', "05")

        self.gamma = float(config.get('gamma', 1.0))
        self.k = float(config.get('k', 8.0))
        self.lambda_in = float(config.get('lambda_in', 1.0))
        self.lambda_out = float(config.get('lambda_out', 0.25))
        self.lambda_dice = float(config.get('lambda_dice', 1.0))
        self.lambda_smooth = float(config.get('lambda_smooth', 0.05))
        self.out_mix_alpha = float(config.get('out_mix_alpha', 0.5))
        self.tau = float(config.get('tau', 1.0))
        self.alpha = float(config.get('alpha', 1.0))
        self.sigma_min = float(config.get('sigma_min', 1e-3))
        self.eps = float(config.get('eps', 1e-6))

        self.exclude_list_train = config.get('exclude_list_train', None)
        self.exclude_list_val = config.get('exclude_list_val', None)

        self.logger.info(
            "Task: Bi-level B-mode to Doppler translation "
            f"| lower_lr={self.lower_lr}, upper_lr={self.upper_lr}, "
            f"upper_split_ratio={self.upper_split_ratio}, split_seed={self.split_seed}, "
            f"gamma={self.gamma}, k={self.k}, lambda_in={self.lambda_in}, "
            f"lambda_out={self.lambda_out}, out_mix_alpha={self.out_mix_alpha}, "
            f"lambda_dice={self.lambda_dice}, "
            f"lambda_smooth={self.lambda_smooth}, tau={self.tau}, alpha={self.alpha}"
        )

    def _custom_collate(self, batch):
        if len(batch) == 1:
            return batch[0]
        return torch.utils.data.dataloader.default_collate(batch)

    def _split_train_upper_lower(self, train_pkls: list[str]) -> tuple[list[str], list[str]]:
        rng = torch.Generator()
        rng.manual_seed(self.split_seed)

        # Group by participant id (before '+') to prevent leakage
        participant_to_files = {}
        for pkl_file in train_pkls:
            participant_id = os.path.basename(pkl_file).split('+')[0]
            participant_to_files.setdefault(participant_id, []).append(pkl_file)

        participant_ids = list(participant_to_files.keys())
        perm = torch.randperm(len(participant_ids), generator=rng).tolist()
        participant_ids = [participant_ids[i] for i in perm]

        n_upper = int(round(len(participant_ids) * self.upper_split_ratio))
        n_upper = max(1, min(n_upper, len(participant_ids) - 1))
        upper_ids = set(participant_ids[:n_upper])
        lower_ids = set(participant_ids[n_upper:])

        upper_pkls = [p for pid in upper_ids for p in participant_to_files[pid]]
        lower_pkls = [p for pid in lower_ids for p in participant_to_files[pid]]

        return lower_pkls, upper_pkls

    def _apply_exclude(self, pkl_files: list[str], exclude_list_path: str | None) -> list[str]:
        exclude_cases = load_exclude_list(exclude_list_path)
        if not exclude_cases:
            return pkl_files
        return [
            pkl_file for pkl_file in pkl_files
            if os.path.basename(pkl_file) not in exclude_cases
        ]

    def set_dataloader(self) -> None:
        all_pkls = sorted(glob(os.path.join(self.config['data_root'], '*.pkl')))
        healthy_pkls = filter_healthy_samples(all_pkls)
        splits = split_healthy_data_by_siteNvendor(healthy_pkls, leaveout_site=self.leaveout_site)

        train_pkls = self._apply_exclude(splits['train'], self.exclude_list_train)
        val_pkls = self._apply_exclude(splits['val'], self.exclude_list_val)

        lower_pkls, upper_pkls = self._split_train_upper_lower(train_pkls)

        lower_dataset = BModeDopplerDatasetV2(self.config, phase="train")
        upper_dataset = BModeDopplerDatasetV2(self.config, phase="train")
        val_dataset = BModeDopplerDatasetV2(self.config, phase="val")

        lower_dataset.pkl_files = lower_pkls
        upper_dataset.pkl_files = upper_pkls
        val_dataset.pkl_files = val_pkls

        self.lower_train_loader = DataLoader(
            dataset=lower_dataset,
            batch_size=self.batch_size,
            num_workers=self.num_cpus,
            shuffle=True,
            drop_last=True
        )
        self.upper_train_loader = DataLoader(
            dataset=upper_dataset,
            batch_size=self.upper_batch_size,
            num_workers=self.num_cpus,
            shuffle=True,
            drop_last=True
        )
        self.val_loader = DataLoader(
            dataset=val_dataset,
            batch_size=1,
            num_workers=self.num_cpus,
            shuffle=False,
            drop_last=False,
            collate_fn=self._custom_collate
        )

        self.logger.info(
            f"Lower train samples: {len(lower_pkls)} | Upper train samples: {len(upper_pkls)} | "
            f"Val samples: {len(val_pkls)}"
        )

    def _render_r1_from_v(self, bmode: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m = v.abs().pow(self.gamma).clamp(0.0, 1.0)
        p = 0.5 * (torch.tanh(self.k * v) + 1.0)

        red = torch.tensor([1.0, 0.2, 0.0], device=v.device, dtype=v.dtype).view(1, 3, 1, 1, 1)
        blue = torch.tensor([0.0, 0.2, 1.0], device=v.device, dtype=v.dtype).view(1, 3, 1, 1, 1)
        c_rb = p * red + (1.0 - p) * blue
        d_hat = m * c_rb + (1.0 - m) * bmode
        return d_hat, m, c_rb

    def _masked_l1_in_per_sample(self, d_hat, d_clip, m_clip) -> torch.Tensor:
        diff = (d_hat - d_clip).abs().sum(dim=1, keepdim=True)
        num = (m_clip * diff).flatten(1).sum(dim=1)
        den = m_clip.flatten(1).sum(dim=1).clamp_min(self.eps)
        return num / den

    def _masked_l1_out_per_sample(self, d_hat, d_clip, b_clip, m_clip) -> torch.Tensor:
        inv = 1.0 - m_clip
        target = self.out_mix_alpha * d_clip + (1.0 - self.out_mix_alpha) * b_clip
        diff = (d_hat - target).abs().sum(dim=1, keepdim=True)
        num = (inv * diff).flatten(1).sum(dim=1)
        den = inv.flatten(1).sum(dim=1).clamp_min(self.eps)
        return num / den

    def _soft_dice_loss_from_v_per_sample(self, v, m_clip) -> torch.Tensor:
        m = v.abs().pow(self.gamma).clamp(0.0, 1.0)
        m_flat = m.flatten(1)
        t_flat = m_clip.to(dtype=v.dtype).flatten(1)
        inter = (m_flat * t_flat).sum(dim=1)
        denom = (m_flat.sum(dim=1) + t_flat.sum(dim=1)).clamp_min(self.eps)
        dice = (2.0 * inter + self.eps) / (denom + self.eps)
        return 1.0 - dice

    def _smooth_l2_3d_per_sample(self, v) -> torch.Tensor:
        dt = v[:, :, 1:, :, :] - v[:, :, :-1, :, :]
        dy = v[:, :, :, 1:, :] - v[:, :, :, :-1, :]
        dx = v[:, :, :, :, 1:] - v[:, :, :, :, :-1]

        def mean_per_sample(x):
            return x.flatten(1).pow(2).mean(dim=1)

        return mean_per_sample(dt) + mean_per_sample(dy) + mean_per_sample(dx)

    def _lower_loss_per_sample(self, b_clip, d_clip, m_clip, v_raw):
        v = torch.tanh(v_raw)
        d_hat, _, _ = self._render_r1_from_v(b_clip, v)
        l_in = self._masked_l1_in_per_sample(d_hat, d_clip, m_clip)
        l_out = self._masked_l1_out_per_sample(d_hat, d_clip, b_clip, m_clip)
        l_dice = self._soft_dice_loss_from_v_per_sample(v, m_clip)
        l_smooth = self._smooth_l2_3d_per_sample(v)
        l_total = (
            self.lambda_in * l_in
            + self.lambda_out * l_out
            + self.lambda_dice * l_dice
            + self.lambda_smooth * l_smooth
        )
        return l_total, {"L_in": l_in, "L_out": l_out, "L_dice": l_dice, "L_smooth": l_smooth}, d_hat

    def _upper_loss(self, y_in, y_out, mu_in, s_in_raw, mu_out, s_out_raw):
        sig_in = F.softplus(s_in_raw) + self.sigma_min
        sig_out = F.softplus(s_out_raw) + self.sigma_min
        nll_in = 0.5 * ((y_in - mu_in) / sig_in).pow(2) + torch.log(sig_in)
        nll_out = 0.5 * ((y_out - mu_out) / sig_out).pow(2) + torch.log(sig_out)
        return (nll_in + nll_out).mean()

    def _batch_weights_from_mu(self, mu_in, mu_out) -> torch.Tensor:
        d = mu_in + self.alpha * mu_out
        w = torch.softmax(d / self.tau, dim=0)
        w = w * d.shape[0]
        return w

    def loss(self, b_clip, d_clip, m_clip, v_raw) -> torch.Tensor:
        l_vec, _, _ = self._lower_loss_per_sample(b_clip, d_clip, m_clip, v_raw)
        return l_vec.mean()

    def train(self) -> None:
        super().train()
        upper_iter = cycle(self.upper_train_loader)

        for self.epoch in range(self.num_epochs):
            self.to_train_mode()
            self.upper_net.train()
            last_batch = None

            for self.iteration, lower_batch in enumerate(self.lower_train_loader):
                b_l = lower_batch['bmode'].to(self.device)
                d_l = lower_batch['doppler'].to(self.device)
                m_l = lower_batch['color_region_mask'].to(self.device)

                # Upper update
                upper_batch = next(upper_iter)
                b_u = upper_batch['bmode'].to(self.device)
                d_u = upper_batch['doppler'].to(self.device)
                m_u = upper_batch['color_region_mask'].to(self.device)

                self.lower_net.eval()
                with torch.no_grad():
                    v_raw_u = self.lower_net(b_u)
                    v_u = torch.tanh(v_raw_u)
                    d_hat_u, _, _ = self._render_r1_from_v(b_u, v_u)
                    a_in_u = self._masked_l1_in_per_sample(d_hat_u, d_u, m_u)
                    a_out_u = self._masked_l1_out_per_sample(d_hat_u, d_u, b_u, m_u)
                    y_in_u = torch.log(a_in_u + self.eps)
                    y_out_u = torch.log(a_out_u + self.eps)

                self.upper_net.train()
                mu_in_u, s_in_u, mu_out_u, s_out_u = self.upper_net(b_u)
                l_upper = self._upper_loss(y_in_u, y_out_u, mu_in_u, s_in_u, mu_out_u, s_out_u)

                self.opt_upper.zero_grad()
                l_upper.backward()
                self.opt_upper.step()

                # Lower update
                self.upper_net.eval()
                with torch.no_grad():
                    mu_in_l, _, mu_out_l, _ = self.upper_net(b_l)
                    w = self._batch_weights_from_mu(mu_in_l, mu_out_l).detach()

                self.lower_net.train()
                v_raw_l = self.lower_net(b_l)
                l_vec, metrics, _ = self._lower_loss_per_sample(b_l, d_l, m_l, v_raw_l)
                l_lower = (w * l_vec).sum() / (w.sum() + self.eps)

                self.opt_lower.zero_grad()
                l_lower.backward()
                self.opt_lower.step()

                last_batch = {
                    'bmode': b_l.detach(),
                    'doppler': d_l.detach(),
                    'v_raw': v_raw_l.detach()
                }

                if self.writer is not None:
                    self.writer.add_scalar('Loss/Upper', l_upper.item(), self.global_iteration)
                    self.writer.add_scalar('Loss/Lower', l_lower.item(), self.global_iteration)
                    self.writer.add_scalar('Loss/L_in', metrics['L_in'].mean().item(), self.global_iteration)
                    self.writer.add_scalar('Loss/L_out', metrics['L_out'].mean().item(), self.global_iteration)
                    self.writer.add_scalar('Loss/L_dice', metrics['L_dice'].mean().item(), self.global_iteration)
                    self.writer.add_scalar('Loss/L_smooth', metrics['L_smooth'].mean().item(), self.global_iteration)
                    self.writer.add_scalar('Weights/Mean', w.mean().item(), self.global_iteration)
                    self.writer.add_scalar('Weights/Max', w.max().item(), self.global_iteration)

                if not self.iteration % 20:
                    self.logger.info(
                        f"Ep.: {self.epoch}, Iter: {self.iteration}, "
                        f"L_upper: {l_upper.item():.4f}, L_lower: {l_lower.item():.4f}, "
                        f"L_in: {metrics['L_in'].mean().item():.4f}, "
                        f"L_out: {metrics['L_out'].mean().item():.4f}, "
                        f"L_dice: {metrics['L_dice'].mean().item():.4f}, "
                        f"L_smooth: {metrics['L_smooth'].mean().item():.4f}"
                    )

                self.global_iteration += 1

            if self.writer is not None and last_batch is not None:
                self._log_training_video_to_tensorboard(last_batch, tag='Train/LastBatch-BMode-GT-FlowMapRGB-Blended')

    @torch.no_grad()
    def validate(self) -> None:
        super().validate()

        self.lower_net.eval()
        self.upper_net.eval()

        total_l_in = 0.0
        total_l_out = 0.0
        total_l_dice = 0.0
        total_l_smooth = 0.0
        total_upper_nll = 0.0
        num_samples = 0

        for input_dict in tqdm(self.val_loader, desc="Validation"):
            b_windows = input_dict['bmode']  # (N, C, T, H, W)
            d_windows = input_dict['doppler']
            m_windows = input_dict['color_region_mask']

            num_windows = b_windows.shape[0]
            sample_l_in = 0.0
            sample_l_out = 0.0
            sample_l_dice = 0.0
            sample_l_smooth = 0.0
            sample_upper_nll = 0.0
            sample_batches = 0

            for i in range(0, num_windows, self.inference_batch_size):
                end_idx = min(i + self.inference_batch_size, num_windows)
                b = b_windows[i:end_idx].to(self.device)
                d = d_windows[i:end_idx].to(self.device)
                m = m_windows[i:end_idx].to(self.device)

                v_raw = self.lower_net(b)
                l_vec, metrics, d_hat = self._lower_loss_per_sample(b, d, m, v_raw)

                a_in = self._masked_l1_in_per_sample(d_hat, d, m)
                a_out = self._masked_l1_out_per_sample(d_hat, d, b, m)
                y_in = torch.log(a_in + self.eps)
                y_out = torch.log(a_out + self.eps)

                mu_in, s_in, mu_out, s_out = self.upper_net(b)
                l_upper = self._upper_loss(y_in, y_out, mu_in, s_in, mu_out, s_out)

                sample_l_in += metrics['L_in'].mean().item()
                sample_l_out += metrics['L_out'].mean().item()
                sample_l_dice += metrics['L_dice'].mean().item()
                sample_l_smooth += metrics['L_smooth'].mean().item()
                sample_upper_nll += l_upper.item()
                sample_batches += 1

            if sample_batches == 0:
                continue

            total_l_in += sample_l_in / sample_batches
            total_l_out += sample_l_out / sample_batches
            total_l_dice += sample_l_dice / sample_batches
            total_l_smooth += sample_l_smooth / sample_batches
            total_upper_nll += sample_upper_nll / sample_batches
            num_samples += 1

        if num_samples == 0:
            self.logger.warning("Validation skipped: no samples.")
            return

        avg_l_in = total_l_in / num_samples
        avg_l_out = total_l_out / num_samples
        avg_l_dice = total_l_dice / num_samples
        avg_l_smooth = total_l_smooth / num_samples
        avg_upper_nll = total_upper_nll / num_samples

        self.logger.info(
            f"Validation - Epoch: {self.epoch}, "
            f"A_in: {avg_l_in:.4f}, A_out: {avg_l_out:.4f}, "
            f"L_dice: {avg_l_dice:.4f}, "
            f"L_smooth: {avg_l_smooth:.4f}, Upper_NLL: {avg_upper_nll:.4f}"
        )

        if self.writer is not None:
            self.writer.add_scalar('Val/A_in', avg_l_in, self.epoch)
            self.writer.add_scalar('Val/A_out', avg_l_out, self.epoch)
            self.writer.add_scalar('Val/L_dice', avg_l_dice, self.epoch)
            self.writer.add_scalar('Val/L_smooth', avg_l_smooth, self.epoch)
            self.writer.add_scalar('Val/Upper_NLL', avg_upper_nll, self.epoch)

        if not hasattr(self, 'best_val_score'):
            self.best_val_score = float('inf')

        val_score = avg_upper_nll + avg_l_in + avg_l_out + avg_l_dice + avg_l_smooth
        if val_score < self.best_val_score:
            self.best_val_score = val_score
            self.save_state(type='best')
            self.logger.info(f"New best model saved with score: {val_score:.4f}")

        self.to_train_mode()

    def _extract_metadata_from_pickle(self, pkl_path: str) -> dict:
        with open(pkl_path, 'rb') as f:
            data_dict = pickle.load(f)

        participant_id = os.path.basename(pkl_path).split('+')[0]
        sequence_id = os.path.basename(pkl_path).replace('.pkl', '')
        site = data_dict.get('site', 'unknown')
        vendor = data_dict.get('vendor', 'unknown')

        diagnosis_dict = data_dict.get('diagnosis', {})
        if isinstance(diagnosis_dict, dict):
            diagnosis_list = [
                v for k, v in sorted(diagnosis_dict.items())
                if k.startswith('diagnosis_') and v is not None
            ]
        else:
            diagnosis_list = []

        chd_status = data_dict.get('CHD', 'unknown')
        if chd_status is None:
            chd_status = 'unknown'

        return {
            'participant_id': participant_id,
            'sequence_id': sequence_id,
            'site': site,
            'vendor': vendor,
            'diagnosis': diagnosis_list,
            'chd': chd_status
        }

    def _masked_l1_np(self, pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
        num = np.abs(pred - target) * mask
        den = np.maximum(mask.sum(), self.eps)
        return float(num.sum() / den)

    def _dice_np(self, pred: np.ndarray, target: np.ndarray) -> float:
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1)
        inter = float((pred_flat * target_flat).sum())
        denom = float(pred_flat.sum() + target_flat.sum())
        return float((2.0 * inter + self.eps) / (denom + self.eps))

    @torch.no_grad()
    def inference(self) -> None:
        super().inference()
        self.lower_net.eval()
        self.upper_net.eval()

        test_loader = DataLoader(
            dataset=BModeDopplerHealthyDatasetV2(self.config, phase="test"),
            batch_size=1,
            num_workers=self.num_cpus,
            shuffle=False,
            drop_last=False,
            collate_fn=self._custom_collate,
        )
        anomaly_loader = DataLoader(
            dataset=BModeDopplerAnomalyDatasetV2(self.config, phase="test"),
            batch_size=1,
            num_workers=self.num_cpus,
            shuffle=False,
            drop_last=False,
            collate_fn=self._custom_collate,
        )

        results = {'test': [], 'anomaly': []}

        for loader_name, loader in [('test', test_loader), ('anomaly', anomaly_loader)]:
            self.logger.info(f"\n{'='*80}")
            self.logger.info(f"Processing {loader_name} set...")
            self.logger.info(f"{'='*80}\n")

            for idx, input_dict in enumerate(tqdm(loader, desc=f"Processing {loader_name}")):
                bmode_windows = input_dict['bmode']  # (N, C, T, H, W)
                doppler_windows = input_dict['doppler']
                mask_windows = input_dict['color_region_mask']
                bmode_restore_info = input_dict['bmode_restore_info']
                doppler_restore_info = input_dict['doppler_restore_info']
                pkl_path = input_dict['pkl_path']

                num_windows = bmode_windows.shape[0]
                batch_results = []

                d_hat_list = []
                flowmap_list = []
                m_pred_list = []

                for i in range(0, num_windows, self.inference_batch_size):
                    end_idx = min(i + self.inference_batch_size, num_windows)

                    b = bmode_windows[i:end_idx].to(self.device)
                    d = doppler_windows[i:end_idx].to(self.device)
                    m = mask_windows[i:end_idx].to(self.device)

                    v_raw = self.lower_net(b)
                    v = torch.tanh(v_raw)
                    d_hat, m_pred, c_rb = self._render_r1_from_v(b, v)

                    a_in = self._masked_l1_in_per_sample(d_hat, d, m)
                    a_out = self._masked_l1_out_per_sample(d_hat, d, b, m)
                    y_in = torch.log(a_in + self.eps)
                    y_out = torch.log(a_out + self.eps)

                    mu_in, s_in_raw, mu_out, s_out_raw = self.upper_net(b)
                    sig_in = F.softplus(s_in_raw) + self.sigma_min
                    sig_out = F.softplus(s_out_raw) + self.sigma_min
                    log_sig_in = torch.log(sig_in)
                    log_sig_out = torch.log(sig_out)
                    z_in = (mu_in - y_in) / sig_in
                    z_out = (mu_out - y_out) / sig_out
                    dice_clip = 1.0 - self._soft_dice_loss_from_v_per_sample(v, m)
                    nll_in = 0.5 * ((y_in - mu_in) / sig_in).pow(2) + log_sig_in
                    nll_out = 0.5 * ((y_out - mu_out) / sig_out).pow(2) + log_sig_out

                    d_hat_list.append(d_hat.cpu())
                    flowmap_list.append(c_rb.cpu())
                    m_pred_list.append(m_pred.cpu())

                    for local_idx in range(b.shape[0]):
                        win_idx = i + local_idx
                        idx_info = bmode_restore_info['window_indices'][win_idx]
                        batch_results.append({
                            'start_idx': int(idx_info['t_start']),
                            'end_idx': int(idx_info['t_end']),
                            'mu_in': float(mu_in[local_idx].item()),
                            'mu_out': float(mu_out[local_idx].item()),
                            's_in_raw': float(s_in_raw[local_idx].item()),
                            's_out_raw': float(s_out_raw[local_idx].item()),
                            'log_sigma_in': float(log_sig_in[local_idx].item()),
                            'log_sigma_out': float(log_sig_out[local_idx].item()),
                            'y_in': float(y_in[local_idx].item()),
                            'y_out': float(y_out[local_idx].item()),
                            'a_in': float(a_in[local_idx].item()),
                            'a_out': float(a_out[local_idx].item()),
                            'dice_clip': float(dice_clip[local_idx].item()),
                            'z_in': float(z_in[local_idx].item()),
                            'z_out': float(z_out[local_idx].item()),
                            'nll_in': float(nll_in[local_idx].item()),
                            'nll_out': float(nll_out[local_idx].item()),
                        })

                d_hat_windows = torch.cat(d_hat_list, dim=0)
                flowmap_windows = torch.cat(flowmap_list, dim=0)
                m_pred_windows = torch.cat(m_pred_list, dim=0)

                vbmode_np = bmode_windows.numpy().transpose(0, 2, 3, 4, 1)
                doppler_np = doppler_windows.numpy().transpose(0, 2, 3, 4, 1)
                mask_np = mask_windows.numpy().transpose(0, 2, 3, 4, 1)
                d_hat_np = d_hat_windows.numpy().transpose(0, 2, 3, 4, 1)
                flowmap_np = flowmap_windows.numpy().transpose(0, 2, 3, 4, 1)
                m_pred_np = m_pred_windows.numpy().transpose(0, 2, 3, 4, 1)

                bmode_full = restore_from_sliding_windows_1d(vbmode_np, bmode_restore_info, aggregation='mean')
                doppler_full = restore_from_sliding_windows_1d(doppler_np, doppler_restore_info, aggregation='mean')
                d_hat_full = restore_from_sliding_windows_1d(d_hat_np, doppler_restore_info, aggregation='mean')
                flowmap_full = restore_from_sliding_windows_1d(flowmap_np, doppler_restore_info, aggregation='mean')
                mask_full = restore_from_sliding_windows_1d(mask_np, bmode_restore_info, aggregation='mean')
                m_pred_full = restore_from_sliding_windows_1d(m_pred_np, doppler_restore_info, aggregation='mean')

                in_mask_error = self._masked_l1_np(d_hat_full, doppler_full, mask_full)
                out_target_full = self.out_mix_alpha * doppler_full + (1.0 - self.out_mix_alpha) * bmode_full
                out_mask_error = self._masked_l1_np(d_hat_full, out_target_full, 1.0 - mask_full)
                dice_full = self._dice_np(m_pred_full, mask_full)

                metadata = self._extract_metadata_from_pickle(pkl_path)
                base_name = os.path.basename(pkl_path).replace('.pkl', '')
                chd_status = str(metadata.get('chd', 'unknown')).lower().replace(' ', '_')
                video_name = f"{base_name}_{chd_status}.mp4"

                self._save_inference_video(
                    bmode_full,
                    doppler_full,
                    flowmap_full,
                    d_hat_full,
                    video_name,
                    fps=self.config.get('fps', 16),
                )

                results[loader_name].append({
                    'participant_id': metadata['participant_id'],
                    'sequence_id': metadata['sequence_id'],
                    'site': metadata['site'],
                    'vendor': metadata['vendor'],
                    'diagnosis': metadata['diagnosis'],
                    'chd': metadata['chd'],
                    'video': {
                        'in_mask_error': in_mask_error,
                        'out_mask_error': out_mask_error,
                        'dice': dice_full,
                    },
                    'batch_results': batch_results,
                    'vis_path': os.path.join(self.vis_dir, video_name),
                })

                self.logger.info(
                    f"{loader_name} - Sample {idx} ({metadata['sequence_id']}) - "
                    f"In-mask L1: {in_mask_error:.6f}, Out-mask L1: {out_mask_error:.6f}, "
                    f"Dice: {dice_full:.4f}"
                )

        results_path = os.path.join(self.res_dir, 'inference_results.pkl')
        with open(results_path, 'wb') as f:
            pickle.dump(results, f)

        total_sequences = sum(len(v) for v in results.values())
        self.logger.info(f"\n{'='*80}")
        self.logger.info(f"Results saved to: {results_path}")
        self.logger.info(
            f"Total sequences processed: {total_sequences} "
            f"(test={len(results['test'])}, anomaly={len(results['anomaly'])})"
        )
        self.logger.info(f"{'='*80}\n")


    def _log_training_video_to_tensorboard(self, batch_dict: dict, tag: str) -> None:
        with torch.no_grad():
            bmode = batch_dict['bmode']
            doppler = batch_dict['doppler']
            v_raw = batch_dict['v_raw']

            batch_size = bmode.shape[0]
            rand_idx = torch.randint(0, batch_size, (1,), device=bmode.device).item()

            bmode = bmode[rand_idx:rand_idx + 1]
            doppler = doppler[rand_idx:rand_idx + 1]
            v = torch.tanh(v_raw[rand_idx:rand_idx + 1])

            d_hat, _, c_rb = self._render_r1_from_v(bmode, v)

            bmode_np = bmode[0].permute(1, 2, 3, 0).cpu().numpy()
            doppler_np = doppler[0].permute(1, 2, 3, 0).cpu().numpy()
            flowmap_rgb_np = c_rb[0].permute(1, 2, 3, 0).cpu().numpy()
            d_hat_np = d_hat[0].permute(1, 2, 3, 0).cpu().numpy()

            frames = []
            for t in range(bmode_np.shape[0]):
                frame = torch.from_numpy(
                    np.concatenate([bmode_np[t], doppler_np[t], flowmap_rgb_np[t], d_hat_np[t]], axis=1)
                )
                frames.append(frame)

            video_tensor = torch.stack(frames, dim=0)
            video_tensor = video_tensor.permute(3, 0, 1, 2).unsqueeze(0)
            video_tensor = video_tensor.permute(0, 2, 1, 3, 4)
            video_tensor = torch.clamp(video_tensor, 0, 1)

            self.writer.add_video(tag, video_tensor, self.epoch, fps=self.config.get('fps', 16))

    def _save_inference_video(
        self,
        bmode: np.ndarray,
        doppler: np.ndarray,
        flowmap_rgb: np.ndarray,
        blended: np.ndarray,
        video_name: str,
        fps: int = 16,
    ) -> None:
        os.makedirs(self.vis_dir, exist_ok=True)
        T, H, W, C = bmode.shape
        output_path = os.path.join(self.vis_dir, video_name)

        frames = []
        for t in range(T):
            frame_bmode = (np.clip(bmode[t], 0, 1) * 255).astype(np.uint8)
            frame_doppler = (np.clip(doppler[t], 0, 1) * 255).astype(np.uint8)
            frame_flow = (np.clip(flowmap_rgb[t], 0, 1) * 255).astype(np.uint8)
            frame_blend = (np.clip(blended[t], 0, 1) * 255).astype(np.uint8)

            frame_combined = np.concatenate(
                [frame_bmode, frame_doppler, frame_flow, frame_blend],
                axis=1,
            )
            frames.append(frame_combined)

        iio.imwrite(output_path, frames, fps=fps)
        self.logger.info(f"Visualization video saved: {output_path}")

    def load_state(self, num_epoch: int | str = 'best', load_optim: bool = False) -> None:
        """
        Override to support bi-level checkpoints that store lower/upper state dicts.
        """
        # Resolve checkpoint path (mirrors BaseArch logic)
        if isinstance(num_epoch, int):
            num_epoch = str(num_epoch)

        if isinstance(num_epoch, str) and os.path.isfile(num_epoch):
            checkpoint_path = num_epoch
        elif num_epoch == 'best':
            checkpoint_path = glob(os.path.join(self.log_dir, 'checkpoints', 'best*'))
            assert len(checkpoint_path) != 0, f"no best ckpt found in {self.log_dir}..."
            assert len(checkpoint_path) == 1, f"multiple best ckpt found in {self.log_dir}..."
            checkpoint_path = checkpoint_path[0]
        elif num_epoch == 'latest':
            checkpoint_path = glob(os.path.join(self.log_dir, 'checkpoints', 'epoch*.pt'))
            checkpoint_path = [i for i in checkpoint_path if 'best' not in i]
            assert len(checkpoint_path) > 0, f"no ckpt found in {self.log_dir}..."
            checkpoint_path.sort(key=lambda x: int(x.split('-')[-1].split('.')[0]))
            checkpoint_path = checkpoint_path[-1]
        else:
            checkpoint_path = os.path.join(self.log_dir, 'checkpoints', f'epoch-{num_epoch}.pt')
            assert os.path.exists(checkpoint_path), f"{checkpoint_path} not exists..."

        state = torch.load(checkpoint_path, map_location=self.device)

        if 'lower_state_dict' in state and 'upper_state_dict' in state:
            lower_target = self.lower_net.module if hasattr(self.lower_net, 'module') else self.lower_net
            lower_target.load_state_dict(state['lower_state_dict'])
            upper_target = self.upper_net.module if hasattr(self.upper_net, 'module') else self.upper_net
            upper_target.load_state_dict(state['upper_state_dict'])

            if load_optim:
                if 'opt_lower_state_dict' in state:
                    self.opt_lower.load_state_dict(state['opt_lower_state_dict'])
                if 'opt_upper_state_dict' in state:
                    self.opt_upper.load_state_dict(state['opt_upper_state_dict'])

            # Set phase to test before assigning epoch to avoid triggering validation
            self.to_test_mode()
            self.epoch = state.get('epoch', 0)
            self.logger.info(f'>>> Loaded bi-level checkpoint from {checkpoint_path}')
            return

        if 'model_state_dict' in state:
            target = self.net.module if hasattr(self.net, 'module') else self.net
            target.load_state_dict(state['model_state_dict'])
            if load_optim and 'optimizer_state_dict' in state:
                self.optimizer.load_state_dict(state['optimizer_state_dict'])
            self.to_test_mode()
            self.epoch = state.get('epoch', 0)
            self.logger.info(f'>>> Loaded checkpoint from {checkpoint_path}')
            return

        raise KeyError(f"Unexpected checkpoint format in {checkpoint_path}: keys={list(state.keys())}")

    def save_state(self, type: None | str = None) -> None:
        ckpt_path = os.path.join(self.log_dir, 'checkpoints')
        os.makedirs(ckpt_path, exist_ok=True)

        if type is None:
            ckpt_name = f'epoch-{self.epoch}.pt'
        elif type == 'best':
            ckpt_name = f'best-epoch-{self.epoch}.pt'
        else:
            raise NotImplementedError

        state = {
            'lower_state_dict': self.lower_net.module.state_dict() if hasattr(self.lower_net, 'module') else self.lower_net.state_dict(),
            'upper_state_dict': self.upper_net.state_dict(),
            'opt_lower_state_dict': self.opt_lower.state_dict(),
            'opt_upper_state_dict': self.opt_upper.state_dict(),
            'epoch': self.epoch
        }

        torch.save(state, os.path.join(ckpt_path, ckpt_name))
        self.logger.info(f"Saved checkpoint: {ckpt_name}")
