"""Utilities for organizing processed data with parameter-based subdirectories."""

import os
import yaml
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional


def generate_clean_folder_name(keep_calibration: bool) -> str:
    """
    Generate folder name for cleaned data based on calibration setting.

    Args:
        keep_calibration: Whether calibration data was kept

    Returns:
        Folder name like 'cleaned_cal_yes' or 'cleaned_cal_no'
    """
    cal_status = "yes" if keep_calibration else "no"
    return f"cleaned_cal_{cal_status}"


def generate_wear_time_folder_name(min_period_len: int,
                                   spike_tolerance: int,
                                   spike_stim_max: int,
                                   spike_surround_min: int) -> str:
    """
    Generate folder name for wear time data based on parameters.

    Args:
        min_period_len: Minimum period length parameter
        spike_tolerance: Spike tolerance parameter
        spike_stim_max: Maximum spike stimulus parameter
        spike_surround_min: Minimum spike surround parameter

    Returns:
        Folder name like 'wear_time_len90_tol2_stim100_surr30'
    """
    return f"wear_time_len{min_period_len}_tol{spike_tolerance}_stim{spike_stim_max}_surr{spike_surround_min}"


def generate_downsample_folder_name(interval: int, threshold: float) -> str:
    """
    Generate folder name for downsampled data based on parameters.

    Args:
        interval: Downsampling interval in minutes
        threshold: Wear time threshold

    Returns:
        Folder name like 'downsampled_5min_thresh0.2'
    """
    return f"downsampled_{interval}min_thresh{threshold}"


def create_output_directory(base_dir: str, folder_name: str) -> str:
    """
    Create output directory if it doesn't exist.

    Args:
        base_dir: Base directory path (e.g., 'data/processed')
        folder_name: Subfolder name to create

    Returns:
        Full path to the created directory
    """
    output_dir = os.path.join(base_dir, folder_name)
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    return output_dir


def save_metadata(output_dir: str,
                 stage: str,
                 params: Dict[str, Any],
                 parent_data: Optional[str] = None,
                 additional_info: Optional[Dict[str, Any]] = None) -> str:
    """
    Save metadata YAML file alongside processed data.

    Args:
        output_dir: Directory where metadata will be saved
        stage: Processing stage (e.g., 'cleaned', 'wear_time', 'downsampled')
        params: Parameters used for this processing stage
        parent_data: Path to the parent data file this was derived from
        additional_info: Additional information to include in metadata

    Returns:
        Path to the saved metadata file
    """
    metadata = {
        'created': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'stage': stage,
        'params': params
    }

    if parent_data:
        metadata['parent_data'] = parent_data

    if additional_info:
        metadata.update(additional_info)

    metadata_path = os.path.join(output_dir, 'metadata.yaml')
    with open(metadata_path, 'w') as f:
        yaml.dump(metadata, f, default_flow_style=False, sort_keys=False)

    return metadata_path


def get_output_path(base_dir: str,
                   folder_name: str,
                   filename: str,
                   parent_dir: Optional[str] = None) -> tuple[str, str]:
    """
    Create directory and return full output path for data file.
    Supports nested structure where child folders are created inside parent directories.

    Args:
        base_dir: Base directory path (e.g., 'data/processed')
        folder_name: Subfolder name for this stage
        filename: Data filename
        parent_dir: Optional parent directory to nest this folder inside

    Returns:
        Tuple of (directory_path, full_file_path)

    Examples:
        # Flat structure (no parent)
        get_output_path('data/processed', 'cleaned_cal_no', 'data.parquet')
        # Returns: ('data/processed/cleaned_cal_no', 'data/processed/cleaned_cal_no/data.parquet')

        # Nested structure (with parent)
        get_output_path('data/processed', 'wear_time_len90', 'data.parquet',
                       parent_dir='data/processed/cleaned_cal_no')
        # Returns: ('data/processed/cleaned_cal_no/wear_time_len90',
        #           'data/processed/cleaned_cal_no/wear_time_len90/data.parquet')
    """
    if parent_dir:
        # Create nested folder inside parent directory
        output_dir = create_output_directory(parent_dir, folder_name)
    else:
        # Create folder directly under base_dir
        output_dir = create_output_directory(base_dir, folder_name)

    output_path = os.path.join(output_dir, filename)
    return output_dir, output_path
