"""
Version 2 of pairwise Doppler dataloader with the following changes:
- Videos already have normalized FPS (16 fps), no FPS resampling needed
- No multi-scale cropping
- Pad video to square (H=W) before resizing to input_shape
- Only resize spatial dimensions (H, W), not time
- Training: always crop 32 frames (2 seconds at 16 fps)
- Val/Test: sliding window only on time dimension
"""

import torch
import torch.utils.data as data
import numpy as np
import os
import pickle
from glob import glob
import cv2
from random import randint
from tqdm import tqdm
import json


def filter_healthy_samples(pkl_files: list[str]) -> list[str]:
    healthy_samples = []
    for pkl_file in tqdm(pkl_files, desc="Filtering healthy samples"):
        with open(pkl_file, 'rb') as f:
            data_dict = pickle.load(f)
        if data_dict.get('CHD', 'unknown') == 'normal':
            healthy_samples.append(pkl_file)
    return healthy_samples


def filter_anomaly_samples(pkl_files: list[str]) -> list[str]:
    '''
    Filter the anomaly cases from the pkl files
    Args:
        pkl_files: list of pkl files
    Returns:
        list of pkl files that are anomaly cases
    '''
    anomaly_samples = []
    for pkl_file in tqdm(pkl_files, desc="Filtering anomaly samples"):
        with open(pkl_file, 'rb') as f:
            data_dict = pickle.load(f)
        chd_status = data_dict.get('CHD', 'unknown')
        if chd_status != 'normal' and chd_status != 'unknown':
            anomaly_samples.append(pkl_file)
    return anomaly_samples


def load_exclude_list(exclude_list_path: str | None) -> set[str]:
    """
    Load exclude list from a JSON file. Expected format:
    { "bad_cases": ["xx.pkl", ...] }
    """
    if exclude_list_path is None:
        return set()
    if not os.path.exists(exclude_list_path):
        raise FileNotFoundError(f"Exclude list not found: {exclude_list_path}")
    with open(exclude_list_path, 'r') as f:
        data = json.load(f)
    return set(data.get('bad_cases', []))


def restore_from_sliding_windows_1d(
    windows: np.ndarray,
    restore_info: dict,
    aggregation: str = 'mean'
) -> np.ndarray:
    """
    Restore the original video from 1D temporal sliding windows.
    
    Args:
        windows: np.ndarray of shape (N, T, H, W, C) where N is number of windows
        restore_info: dict containing restoration information
        aggregation: str, method to aggregate overlapping regions ('mean' or 'max')
        
    Returns:
        restored_video: np.ndarray of shape (T, H, W, C) - original video shape
    """
    orig_T, H, W, C = restore_info['original_shape']
    T = restore_info['padded_T']
    window_indices = restore_info['window_indices']
    
    restored = np.zeros((T, H, W, C), dtype=np.float32)
    counts = np.zeros((T, H, W, C), dtype=np.float32)
    
    for idx, window in enumerate(windows):
        indices = window_indices[idx]
        t_start = indices['t_start']
        t_end = indices['t_end']
        
        if aggregation == 'mean':
            restored[t_start:t_end, :, :, :] += window
            counts[t_start:t_end, :, :, :] += 1
        elif aggregation == 'max':
            restored[t_start:t_end, :, :, :] = np.maximum(
                restored[t_start:t_end, :, :, :],
                window
            )
    
    if aggregation == 'mean':
        counts = np.maximum(counts, 1)
        restored = restored / counts
    
    return restored[:orig_T, :, :, :]


def split_healthy_data_by_siteNvendor(pkl_files: list[str], leaveout_site: str | None = None) -> dict[str, list[str]]:
    """Split data into train/val/test by participant ID within each site (70/10/20).
    
    Groups files by site (first 2 chars of filename) and participant ID (before '+').
    All files from same participant go to same split.
    
    Args:
        pkl_files: List of pickle file paths
        leaveout_site: Optional 2-char site code to exclude (e.g., '05')
    
    Returns:
        Dict with 'train', 'val', 'test' keys containing file lists
    """
    import random

    # Save external random state to restore later
    state = random.getstate()
    # Set fixed seed for reproducible train/val/test splits
    random.seed(42)

    print(f">>> Splitting healthy data by site and vendor, leaveout site: {leaveout_site}")
    
    if leaveout_site is not None:
        before = len(pkl_files)
        pkl_files = [pkl_file for pkl_file in pkl_files if os.path.basename(pkl_file).split('/')[0][:2] != leaveout_site]
        after = len(pkl_files)
        print(f">>> leave out {before - after} pkl files from site {leaveout_site}...")
    
    site_participant_files = {}
    
    for pkl_file in pkl_files:
        basename = os.path.basename(pkl_file)
        site = basename[:2]
        participant_id = basename.split('+')[0]
        
        if site not in site_participant_files:
            site_participant_files[site] = {}
        
        if participant_id not in site_participant_files[site]:
            site_participant_files[site][participant_id] = []
        
        site_participant_files[site][participant_id].append(pkl_file)
    
    train_files = []
    val_files = []
    test_files = []
    
    for site, participants in site_participant_files.items():
        participant_ids = list(participants.keys())
        random.shuffle(participant_ids)
        
        n_participants = len(participant_ids)
        n_train = int(0.7 * n_participants)
        n_val = int(0.1 * n_participants)
        
        train_participants = participant_ids[:n_train]
        val_participants = participant_ids[n_train:n_train + n_val]
        test_participants = participant_ids[n_train + n_val:]
        
        for p_id in train_participants:
            train_files.extend(participants[p_id])
        
        for p_id in val_participants:
            val_files.extend(participants[p_id])
        
        for p_id in test_participants:
            test_files.extend(participants[p_id])
    
    random.setstate(state)
    
    return {
        'train': train_files,
        'val': val_files,
        'test': test_files
    }


class BModeDopplerDatasetV2(data.Dataset):
    def __init__(self, config, phase) -> None:
        """
        Args:
            config: dict with keys:
                - data_root: path to directory containing pkl files
                - video_root: path to directory containing video files (optional, defaults to data_root)
                - mask_root: path to directory containing preprocessed mask files (optional)
                - input_shape: tuple (H, W) for final resized shape
                - sample_time: float, seconds to sample from video (default 2.0)
                - fps: int, fps of the normalized videos (default 16)
                - use_gaussian_filled: bool, whether to use Gaussian-filled bmode (default False)
                - gaussian_noise_std: float, standard deviation of Gaussian noise (default 0.1)
            phase: str, one of 'train', 'val', 'test'
        """
        super().__init__()
        self.config = config
        self.phase = phase
        assert self.phase in ['train', 'val', 'test'], "phase should be one of train/val/test"
        
        self.data_root = config['data_root']
        self.video_root = config.get('video_root', None)
        self.mask_root = config.get('mask_root', None)
        self.input_shape = config['input_shape']
        self.sample_time = config.get('sample_time', 2.0)
        self.fps = config.get('fps', 16)
        self.use_gaussian_filled = config.get('use_gaussian_filled', False)
        self.gaussian_noise_std = config.get('gaussian_noise_std', 0.1)
        
        # Calculate clip length based on fixed fps
        self.clip_length = int(self.sample_time * self.fps)  # 2 seconds * 16 fps = 32 frames
        
        self.pkl_files = sorted(glob(os.path.join(self.data_root, '*.pkl')))
        assert len(self.pkl_files) > 0, f"No pickle files found in {self.data_root}"
        
        print(f"Loaded {len(self.pkl_files)} pickle files (phase: {self.phase})")
        print(f"Clip length: {self.clip_length} frames ({self.sample_time}s at {self.fps} fps)")
        if self.use_gaussian_filled:
            print(f"Using Gaussian-filled bmode with noise std: {self.gaussian_noise_std}")

    
    def __getitem__(self, index: int) -> dict:
        with open(self.pkl_files[index], 'rb') as f:
            data_dict = pickle.load(f)
        
        video_path = data_dict['video_path']
        if self.video_root is not None:
            video_path = os.path.join(self.video_root, video_path)
        
        bmode_bbox = data_dict['b-mode-bbox']
        doppler_bbox = data_dict['doppler-bbox']
        fanshape_bbox = data_dict['fanshape_bbox']
        fanshape_mask = data_dict['fanshape_mask']
        
        total_frames = self.__get_video_frame_number(video_path)
        
        # Handle videos shorter than clip_length
        if self.clip_length > total_frames:
            pre_padding = self.clip_length - total_frames
        else:
            pre_padding = 0
        
        if self.phase == 'train' and pre_padding == 0:
            # Random temporal crop for training
            start_frame_index = randint(0, total_frames - self.clip_length)
            end_frame_index = start_frame_index + self.clip_length
        else:
            # Load entire video for val/test or if video is too short
            start_frame_index, end_frame_index = 0, total_frames
        
        # Load video clip
        video_clip = self.__load_video_clip(video_path, [start_frame_index, end_frame_index])

        if pre_padding > 0:
            video_clip = np.concatenate([video_clip, np.zeros((pre_padding, *video_clip.shape[1:]))], axis=0)

        # Extract b-mode and doppler regions
        b_mode_video_clip, doppler_video_clip = self.__get_bmode_N_doppler_video_clip(
            video_clip, bmode_bbox, doppler_bbox, fanshape_bbox, fanshape_mask
        )

        # Load preprocessed mask if mask_root is provided
        if self.mask_root is not None:
            mask_path = data_dict['video_path']
            if self.mask_root is not None:
                mask_path = os.path.join(self.mask_root, mask_path)
            mask_clip = self.__load_mask_clip(mask_path, [start_frame_index, end_frame_index])
            if pre_padding > 0:
                mask_clip = np.concatenate([mask_clip, np.zeros((pre_padding, *mask_clip.shape[1:]))], axis=0)

        if self.phase == 'train':  
            # Pad to square and resize spatial dimensions only
            b_mode_video_clip = self.__pad_and_resize(b_mode_video_clip, self.input_shape, is_mask=False)
            b_mode_video_clip = torch.from_numpy(b_mode_video_clip).permute(3, 0, 1, 2).float() / 255.0

            doppler_video_clip = self.__pad_and_resize(doppler_video_clip, self.input_shape, is_mask=False)
            doppler_video_clip = torch.from_numpy(doppler_video_clip).permute(3, 0, 1, 2).float() / 255.0

            # Load or calculate color region mask
            if self.mask_root is not None:
                # Load preprocessed mask
                mask_clip = self.__pad_and_resize(mask_clip, self.input_shape, is_mask=True)
                color_region_mask = torch.from_numpy(mask_clip).permute(3, 0, 1, 2).float() / 255.0
            else:
                # Calculate mask from difference
                difference_video_clip = doppler_video_clip - b_mode_video_clip
                color_region_mask = (difference_video_clip > 0.01).any(dim=0, keepdim=True).float()

            # Create Gaussian-filled bmode if enabled
            result_dict = {
                'bmode': b_mode_video_clip,
                'doppler': doppler_video_clip,
                'video_path': video_path,
                'pkl_path': self.pkl_files[index],
                'color_region_mask': color_region_mask,
            }
            
            if self.use_gaussian_filled:
                bmode_masked, bmode_gaussian_filled = self.__create_bmode_gaussian_filled(
                    b_mode_video_clip, color_region_mask, self.gaussian_noise_std
                )
                result_dict['bmode_masked'] = bmode_masked
                result_dict['bmode_gaussian_filled'] = bmode_gaussian_filled

            return result_dict

        elif self.phase in ['val', 'test']:
            # Pad to square and resize spatial dimensions
            b_mode_video_clip = self.__pad_and_resize(b_mode_video_clip, self.input_shape, is_mask=False)
            doppler_video_clip = self.__pad_and_resize(doppler_video_clip, self.input_shape, is_mask=False)

            # Apply sliding window only on time dimension
            bmode_windows, bmode_restore_info = self.__sliding_window_temporal(
                b_mode_video_clip, 
                window_size=self.clip_length
            )
            doppler_windows, doppler_restore_info = self.__sliding_window_temporal(
                doppler_video_clip, 
                window_size=self.clip_length
            )
            
            # Convert windows from (N, T, H, W, C) to (N, C, T, H, W) and normalize
            bmode_windows = torch.from_numpy(bmode_windows).permute(0, 4, 1, 2, 3).float() / 255.0
            doppler_windows = torch.from_numpy(doppler_windows).permute(0, 4, 1, 2, 3).float() / 255.0

            # Load or calculate color region mask
            if self.mask_root is not None:
                mask_clip = self.__pad_and_resize(mask_clip, self.input_shape, is_mask=True)
                mask_windows, mask_restore_info = self.__sliding_window_temporal(
                    mask_clip,
                    window_size=self.clip_length
                )
                color_region_mask = torch.from_numpy(mask_windows).permute(0, 4, 1, 2, 3).float() / 255.0
            else:
                difference_windows = doppler_windows - bmode_windows
                color_region_mask = (difference_windows > 0.01).any(dim=1, keepdim=True).float()
            
            # Create Gaussian-filled bmode if enabled
            result_dict = {
                'bmode': bmode_windows,  # (N, C, T, H, W)
                'doppler': doppler_windows,  # (N, C, T, H, W)
                'bmode_restore_info': bmode_restore_info,
                'doppler_restore_info': doppler_restore_info,
                'video_path': video_path,
                'pkl_path': self.pkl_files[index],
                'color_region_mask': color_region_mask,  # (N, 1, T, H, W)
            }
            
            if self.use_gaussian_filled:
                bmode_masked, bmode_gaussian_filled = self.__create_bmode_gaussian_filled(
                    bmode_windows, color_region_mask, self.gaussian_noise_std
                )
                result_dict['bmode_masked'] = bmode_masked  # (N, C, T, H, W)
                result_dict['bmode_gaussian_filled'] = bmode_gaussian_filled  # (N, C, T, H, W)
            
            return result_dict


    def __load_video_clip(
        self,
        video_path: str,
        range_indices: list[int],
    ) -> np.ndarray:
        jpg_files = sorted(glob(os.path.join(video_path, '*.jpg')))
        start_idx, end_idx = int(range_indices[0]), int(range_indices[1])
        
        frames = []
        for idx in range(start_idx, end_idx):
            frame = cv2.imread(jpg_files[idx], cv2.IMREAD_COLOR)
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convert to RGB
            frames.append(frame)
        return np.stack(frames, axis=0)


    def __load_mask_clip(
        self,
        mask_path: str,
        range_indices: list[int],
    ) -> np.ndarray:
        """
        Load mask frames from the preprocessed mask directory.
        Masks are stored as PNG files with the same naming structure as video frames.
        """
        png_files = sorted(glob(os.path.join(mask_path, '*.png')))
        start_idx, end_idx = int(range_indices[0]), int(range_indices[1])
        
        frames = []
        for idx in range(start_idx, end_idx):
            # Load mask as grayscale
            mask_frame = cv2.imread(png_files[idx], cv2.IMREAD_GRAYSCALE)
            # Add channel dimension to make it (H, W, 1)
            mask_frame = mask_frame[:, :, np.newaxis]
            frames.append(mask_frame)
        return np.stack(frames, axis=0)


    def __pad_and_resize(
        self,
        video: np.ndarray,
        target_size: tuple[int, int],
        is_mask: bool = False,
    ) -> np.ndarray:
        """
        Pad video to square (H=W) and then resize to target spatial size.
        Time dimension is NOT changed.
        
        Args:
            video: np.ndarray of shape (T, H, W, C)
            target_size: tuple (target_H, target_W)
            is_mask: bool, if True, use nearest neighbor interpolation for resizing
            
        Returns:
            resized_video: np.ndarray of shape (T, target_H, target_W, C)
        """
        T, H, W, C = video.shape
        
        # Pad to square
        max_dim = max(H, W)
        pad_h = max_dim - H
        pad_w = max_dim - W
        
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        
        if pad_h > 0 or pad_w > 0:
            video = np.pad(video, ((0, 0), (pad_top, pad_bottom), (pad_left, pad_right), (0, 0)), 
                          mode='constant', constant_values=0)
        
        # Resize spatial dimensions only
        # Use nearest neighbor for masks, bilinear for images
        interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
        target_h, target_w = target_size
        resized_frames = []
        for t in range(T):
            frame = cv2.resize(video[t], (target_w, target_h), interpolation=interpolation)
            # cv2.resize might remove the channel dimension if C=1, so we need to add it back
            if C == 1 and len(frame.shape) == 2:
                frame = frame[:, :, np.newaxis]
            resized_frames.append(frame)
        
        return np.stack(resized_frames, axis=0)

    
    def __get_video_frame_number(self, video_path: str) -> int:
        """
        Get the total number of frames by counting .jpg files in the directory
        """
        if not os.path.isdir(video_path):
            raise ValueError(f"Video path is not a directory: {video_path}")
        
        jpg_files = sorted(glob(os.path.join(video_path, '*.jpg')))
        
        if len(jpg_files) == 0:
            raise ValueError(f"No .jpg files found in: {video_path}")
        
        return len(jpg_files)


    def __get_bmode_N_doppler_video_clip(
        self,
        video_clip: np.ndarray,
        bmode_bbox: list[int],
        doppler_bbox: list[int],
        fanshape_bbox: list[int],
        fanshape_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the b-mode and doppler image pairs from a video clip.
        """
        b_mode_video_clip = []
        doppler_video_clip = []

        for frame in video_clip:
            bmode_region, doppler_region = self.__get_bmode_N_doppler_pairs_from_single_frame(
                frame, bmode_bbox, doppler_bbox, fanshape_bbox, fanshape_mask
            )
            b_mode_video_clip.append(bmode_region)
            doppler_video_clip.append(doppler_region)

        return np.stack(b_mode_video_clip, axis=0), np.stack(doppler_video_clip, axis=0)


    def __get_bmode_N_doppler_pairs_from_single_frame(
        self, 
        original_image_frame: np.ndarray,
        bmode_bbox: list[int],
        doppler_bbox: list[int],
        fanshape_bbox: list[int],
        fanshape_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Get the b-mode and doppler image pairs from a single frame.
        """
        bx, by, bw, bh = bmode_bbox
        bmode_region = original_image_frame[by:by+bh, bx:bx+bw, :].copy()
        
        dx, dy, dw, dh = doppler_bbox
        doppler_region = original_image_frame[dy:dy+dh, dx:dx+dw, :].copy()

        fx, fy, fw, fh = fanshape_bbox
        
        mask_3d = fanshape_mask[:, :, None]
        bmode_region = bmode_region * (mask_3d > 0)
        bmode_region = bmode_region[fy:fy+fh, fx:fx+fw, :]
        doppler_region = doppler_region * (mask_3d > 0)
        doppler_region = doppler_region[fy:fy+fh, fx:fx+fw, :]
        
        return bmode_region, doppler_region


    def __sliding_window_temporal(
        self,
        video: np.ndarray,
        window_size: int,
    ) -> tuple[np.ndarray, dict]:
        """
        Apply sliding window only on temporal dimension (not spatial).
        
        Args:
            video: np.ndarray of shape (T, H, W, C)
            window_size: int, temporal window size
            
        Returns:
            windows: np.ndarray of shape (N, window_size, H, W, C)
            restore_info: dict containing restoration information
        """
        T, H, W, C = video.shape
        stride = window_size // 2
        
        original_shape = (T, H, W, C)
        
        # Pad if video is shorter than window
        pad_t = max(0, window_size - T)
        if pad_t > 0:
            video = np.pad(video, ((0, pad_t), (0, 0), (0, 0), (0, 0)), mode='constant', constant_values=0)
            T = video.shape[0]
        
        # Calculate window positions for time dimension
        t_positions = []
        t_start = 0
        while t_start < T:
            t_end = t_start + window_size
            if t_end <= T:
                t_positions.append((t_start, t_end))
                t_start += stride
            else:
                # Remaining part is less than stride, take a full window containing the end
                t_positions.append((T - window_size, T))
                break
        
        # Extract all windows
        windows = []
        window_indices = []
        
        for t_start, t_end in t_positions:
            window = video[t_start:t_end, :, :, :]
            windows.append(window)
            window_indices.append({
                't_start': t_start,
                't_end': t_end,
            })
        
        windows = np.stack(windows, axis=0)
        
        restore_info = {
            'original_shape': original_shape,
            'padded_T': T,
            'window_size': window_size,
            'stride': stride,
            'window_indices': window_indices,
            't_positions': t_positions,
        }
        
        return windows, restore_info


    def __create_bmode_gaussian_filled(
        self,
        bmode: torch.Tensor,
        color_region_mask: torch.Tensor,
        noise_std: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Create Gaussian-filled bmode by replacing masked color regions with Gaussian noise.
        
        Args:
            bmode: B-mode tensor of shape (C, T, H, W) or (N, C, T, H, W)
            color_region_mask: Binary mask of shape (1, T, H, W) or (N, 1, T, H, W)
                             where 1 indicates color regions
            noise_std: Standard deviation of Gaussian noise
            
        Returns:
            bmode_masked: B-mode with color regions removed (masked out to 0)
            bmode_gaussian_filled: B-mode with color regions filled with Gaussian noise
        """
        # Mask out color regions from bmode (keep only non-color regions)
        bmode_masked = bmode * (1 - color_region_mask)
        
        # Create Gaussian noise with same shape as bmode
        gaussian_noise = torch.randn_like(bmode) * noise_std
        
        # Clip noise to [0, 1] range
        gaussian_noise = torch.clamp(gaussian_noise, 0.0, 1.0)
        
        # Mask the noise to keep only color regions
        gaussian_masked = gaussian_noise * color_region_mask
        
        # Combine: masked bmode + masked noise
        bmode_gaussian_filled = bmode_masked + gaussian_masked
        
        return bmode_masked, bmode_gaussian_filled

    def __len__(self) -> int:
        return len(self.pkl_files)


class BModeDopplerHealthyDatasetV2(BModeDopplerDatasetV2):
    def __init__(self, config, phase) -> None:
        super().__init__(config, phase)
        print(f">>> Filtering healthy samples for {phase} set ...")
        self.pkl_files = filter_healthy_samples(self.pkl_files)
        self.pkl_files = split_healthy_data_by_siteNvendor(self.pkl_files, leaveout_site="05")[phase]

        exclude_key = f"exclude_list_{phase}"
        exclude_list_path = self.config.get(exclude_key, None)
        exclude_cases = load_exclude_list(exclude_list_path)
        if exclude_cases:
            before = len(self.pkl_files)
            self.pkl_files = [
                pkl_file for pkl_file in self.pkl_files
                if os.path.basename(pkl_file) not in exclude_cases
            ]
            after = len(self.pkl_files)
            print(f">>> Excluded {before - after} samples using {exclude_key}")
        print(f"Filtered {len(self.pkl_files)} healthy samples for {phase} set")


class BModeDopplerAnomalyDatasetV2(BModeDopplerDatasetV2):
    def __init__(self, config, phase) -> None:
        super().__init__(config, phase)
        print(f">>> Filtering anomaly samples for {phase} set ...")
        self.pkl_files = filter_anomaly_samples(self.pkl_files)
        print(f"Filtered {len(self.pkl_files)} anomaly samples for {phase} set")


def main():
    """
    Calculate statistics for the average green channel value in the diffmask area.
    Also saves pickle file names to txt files.
    """
    import json
    
    config = {
        'data_root': '../dopplerFanExtractor/temp/BModeDoppler-v1',
        'video_root': '../dopplerFanExtractor/temp/BModeDoppler-v1-jpg',
        'mask_root': '../dopplerFanExtractor/temp/BModeDoppler-v1-diffmask',
        'input_shape': (256, 256),
        'sample_time': 2.0,
        'fps': 16,
    }
    
    # Load bad quality cases
    bad_cases_train_path = 'src/preprocessing/pairwiseDoppler/bad_quality_cases_train.json'
    bad_cases_val_path = 'src/preprocessing/pairwiseDoppler/bad_quality_cases_val.json'
    
    with open(bad_cases_train_path, 'r') as f:
        bad_cases_train = set(json.load(f)['bad_cases'])
    
    with open(bad_cases_val_path, 'r') as f:
        bad_cases_val = set(json.load(f)['bad_cases'])
    
    print("\n" + "="*80)
    print("CALCULATING GREEN CHANNEL STATISTICS IN DIFFMASK AREA")
    print("="*80 + "\n")
    print(f"Loaded {len(bad_cases_train)} bad cases for train set")
    print(f"Loaded {len(bad_cases_val)} bad cases for val set\n")
    
    # Process train dataset
    print("-" * 80)
    print("Processing TRAIN dataset...")
    print("-" * 80)
    train_dataset = BModeDopplerHealthyDatasetV2(config, phase='train')
    print(f"Total healthy train samples: {len(train_dataset)}\n")
    
    train_green_values = []
    train_processed = 0
    train_skipped = 0
    
    for pkl_file in tqdm(train_dataset.pkl_files, desc="Processing train samples"):
        basename = os.path.basename(pkl_file)
        
        # Skip bad quality cases
        if basename in bad_cases_train:
            train_skipped += 1
            continue
        
        try:
            # Load pickle file
            with open(pkl_file, 'rb') as f:
                data_dict = pickle.load(f)
            
            video_path = data_dict['video_path']
            if config['video_root'] is not None:
                video_path = os.path.join(config['video_root'], video_path)
            
            mask_path = data_dict['video_path']
            if config['mask_root'] is not None:
                mask_path = os.path.join(config['mask_root'], mask_path)
            
            # Get bboxes for extracting Doppler region
            doppler_bbox = data_dict['doppler-bbox']
            fanshape_bbox = data_dict['fanshape_bbox']
            fanshape_mask = data_dict['fanshape_mask']
            
            # Load video frames (all frames)
            jpg_files = sorted(glob(os.path.join(video_path, '*.jpg')))
            png_files = sorted(glob(os.path.join(mask_path, '*.png')))
            
            # Process each frame
            for jpg_file, png_file in zip(jpg_files, png_files):
                # Load original frame (RGB)
                original_frame = cv2.imread(jpg_file, cv2.IMREAD_COLOR)
                original_frame = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
                
                # Extract Doppler region (same as in __get_bmode_N_doppler_pairs_from_single_frame)
                dx, dy, dw, dh = doppler_bbox
                doppler_region = original_frame[dy:dy+dh, dx:dx+dw, :].copy()
                
                # Apply fanshape mask
                fx, fy, fw, fh = fanshape_bbox
                mask_3d = fanshape_mask[:, :, None]
                doppler_region = doppler_region * (mask_3d > 0)
                doppler_region = doppler_region[fy:fy+fh, fx:fx+fw, :]
                
                # Load diffmask (grayscale)
                diffmask = cv2.imread(png_file, cv2.IMREAD_GRAYSCALE)
                
                # Extract green channel from Doppler region
                green_channel = doppler_region[:, :, 1]  # Green is channel 1 in RGB
                
                # Calculate average green value in diffmask area (where mask > 0)
                mask_pixels = diffmask > 0
                if mask_pixels.sum() > 0:
                    avg_green = green_channel[mask_pixels].mean()
                    train_green_values.append(avg_green)
            
            train_processed += 1
            
        except Exception as e:
            print(f"Error processing {basename}: {e}")
            train_skipped += 1
            continue
    
    train_avg_green = np.mean(train_green_values) if len(train_green_values) > 0 else 0
    train_std_green = np.std(train_green_values) if len(train_green_values) > 0 else 0
    
    print(f"\nTrain statistics:")
    print(f"  Processed samples: {train_processed}")
    print(f"  Skipped samples: {train_skipped}")
    print(f"  Total pixels analyzed: {len(train_green_values)}")
    print(f"  Average green channel value: {train_avg_green:.2f}")
    print(f"  Std green channel value: {train_std_green:.2f}\n")
    
    # Process validation dataset
    print("-" * 80)
    print("Processing VALIDATION dataset...")
    print("-" * 80)
    val_dataset = BModeDopplerHealthyDatasetV2(config, phase='val')
    print(f"Total healthy validation samples: {len(val_dataset)}\n")
    
    val_green_values = []
    val_processed = 0
    val_skipped = 0
    
    for pkl_file in tqdm(val_dataset.pkl_files, desc="Processing val samples"):
        basename = os.path.basename(pkl_file)
        
        # Skip bad quality cases
        if basename in bad_cases_val:
            val_skipped += 1
            continue
        
        try:
            # Load pickle file
            with open(pkl_file, 'rb') as f:
                data_dict = pickle.load(f)
            
            video_path = data_dict['video_path']
            if config['video_root'] is not None:
                video_path = os.path.join(config['video_root'], video_path)
            
            mask_path = data_dict['video_path']
            if config['mask_root'] is not None:
                mask_path = os.path.join(config['mask_root'], mask_path)
            
            # Get bboxes for extracting Doppler region
            doppler_bbox = data_dict['doppler-bbox']
            fanshape_bbox = data_dict['fanshape_bbox']
            fanshape_mask = data_dict['fanshape_mask']
            
            # Load video frames (all frames)
            jpg_files = sorted(glob(os.path.join(video_path, '*.jpg')))
            png_files = sorted(glob(os.path.join(mask_path, '*.png')))
            
            # Process each frame
            for jpg_file, png_file in zip(jpg_files, png_files):
                # Load original frame (RGB)
                original_frame = cv2.imread(jpg_file, cv2.IMREAD_COLOR)
                original_frame = cv2.cvtColor(original_frame, cv2.COLOR_BGR2RGB)
                
                # Extract Doppler region (same as in __get_bmode_N_doppler_pairs_from_single_frame)
                dx, dy, dw, dh = doppler_bbox
                doppler_region = original_frame[dy:dy+dh, dx:dx+dw, :].copy()
                
                # Apply fanshape mask
                fx, fy, fw, fh = fanshape_bbox
                mask_3d = fanshape_mask[:, :, None]
                doppler_region = doppler_region * (mask_3d > 0)
                doppler_region = doppler_region[fy:fy+fh, fx:fx+fw, :]
                
                # Load diffmask (grayscale)
                diffmask = cv2.imread(png_file, cv2.IMREAD_GRAYSCALE)
                
                # Extract green channel from Doppler region
                green_channel = doppler_region[:, :, 1]  # Green is channel 1 in RGB
                
                # Calculate average green value in diffmask area (where mask > 0)
                mask_pixels = diffmask > 0
                if mask_pixels.sum() > 0:
                    avg_green = green_channel[mask_pixels].mean()
                    val_green_values.append(avg_green)
            
            val_processed += 1
            
        except Exception as e:
            print(f"Error processing {basename}: {e}")
            val_skipped += 1
            continue
    
    val_avg_green = np.mean(val_green_values) if len(val_green_values) > 0 else 0
    val_std_green = np.std(val_green_values) if len(val_green_values) > 0 else 0
    
    print(f"\nValidation statistics:")
    print(f"  Processed samples: {val_processed}")
    print(f"  Skipped samples: {val_skipped}")
    print(f"  Total pixels analyzed: {len(val_green_values)}")
    print(f"  Average green channel value: {val_avg_green:.2f}")
    print(f"  Std green channel value: {val_std_green:.2f}\n")
    
    # Combined statistics
    print("="*80)
    print("COMBINED STATISTICS (Train + Val)")
    print("="*80)
    all_green_values = train_green_values + val_green_values
    combined_avg_green = np.mean(all_green_values) if len(all_green_values) > 0 else 0
    combined_std_green = np.std(all_green_values) if len(all_green_values) > 0 else 0
    
    print(f"Total pixels analyzed: {len(all_green_values)}")
    print(f"Average green channel value: {combined_avg_green:.2f}")
    print(f"Std green channel value: {combined_std_green:.2f}\n")
    
    print("="*80)
    print("COMPLETE!")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
