"""Preprocess raw Fitbit data into cleaned, wear-time, and downsampled artifacts."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import yaml
from src.preprocessing.load_data import load_fitbit_data
from src.preprocessing.clean_data import clean_fitbit_data, downsample_fitbit_data, generate_wear_time_mask
from src.preprocessing.constant import FitBitColumns
from src.utils.logger import get_logger
from src.utils.data_path import (
    generate_clean_folder_name,
    generate_wear_time_folder_name,
    generate_downsample_folder_name,
    get_output_path,
    save_metadata
)
from datetime import datetime

def preprocess_fitbit_data(config_path: str):
    """
    Preprocess Fitbit data: load, clean, generate wear time mask, downsample, and save.

    Args:
        config_path: Path to the YAML configuration file
    """
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Setup logger with log file with yymmdd_hhmmss format
    log_file = f"{config['data']['log_dir']}/fitbit_preprocessing_{datetime.now().strftime('%y%m%d_%H%M%S')}.log"
    logger = get_logger('fitbit_preprocessing', log_file=log_file)

    # add yaml to log
    logger.info('Configuration:')
    for key, value in config.items():
        logger.info(f'{key}: {value}')

    logger.info('Starting Fitbit data preprocessing...')

    # Step 1: Load raw Fitbit data
    logger.info('Loading raw Fitbit data...')
    df = load_fitbit_data()
    logger.info(f'Loaded {len(df)} records for {df[FitBitColumns.ID].nunique()} participants')

    # Step 2: Clean the data
    logger.info('Cleaning Fitbit data...')
    df_cleaned = clean_fitbit_data(
        df,
        keep_calibration=config['clean']['keep_calibration']
    )
    logger.info(f'After cleaning: {len(df_cleaned)} records remaining')

    # Save cleaned data with organized folder structure
    clean_folder = generate_clean_folder_name(config['clean']['keep_calibration'])
    clean_dir, clean_path = get_output_path(
        config['data']['processed_dir'],
        clean_folder,
        'fitbit_cleaned.parquet'
    )
    df_cleaned.to_parquet(clean_path, index=False)
    logger.info(f'Cleaned data saved to {clean_path}')

    # Save metadata for cleaned data
    save_metadata(
        clean_dir,
        stage='cleaned',
        params={'keep_calibration': config['clean']['keep_calibration']},
        parent_data='raw data',
        additional_info={
            'n_records': len(df_cleaned),
            'n_participants': df_cleaned[FitBitColumns.ID].nunique()
        }
    )

    # Step 3: Generate wear time mask (optional)
    wear_dir = None
    wear_path = None
    if config['wear_time']['enable']:
        logger.info('Generating wear time mask...')
        df_cleaned = generate_wear_time_mask(
            df_cleaned,
            min_period_len=config['wear_time']['min_period_len'],
            spike_tolerance=config['wear_time']['spike_tolerance'],
            spike_stim_min=config['wear_time']['spike_stim_min'],
            spike_stim_max=config['wear_time']['spike_stim_max'],
            spike_surround_min=config['wear_time']['spike_surround_min'],
            n_jobs=config['wear_time']['n_jobs'],
            verbose=config['wear_time']['verbose'],
            show_progress=config['wear_time']['show_progress']
        )
        wear_rate = df_cleaned[FitBitColumns.WEAR_FLAG].mean()
        logger.info(f'Wear time mask generated. Overall wear rate: {wear_rate:.2%}')

        # Save wear time data NESTED inside cleaned folder
        wear_folder = generate_wear_time_folder_name(
            config['wear_time']['min_period_len'],
            config['wear_time']['spike_tolerance'],
            config['wear_time']['spike_stim_max'],
            config['wear_time']['spike_surround_min']
        )
        wear_dir, wear_path = get_output_path(
            config['data']['processed_dir'],
            wear_folder,
            'fitbit_with_wear_mask.parquet',
            parent_dir=clean_dir  # Nest inside cleaned folder
        )
        df_cleaned.to_parquet(wear_path, index=False)
        logger.info(f'Wear time mask data saved to {wear_path}')

        # Save metadata for wear time data
        save_metadata(
            wear_dir,
            stage='wear_time',
            params={
                'min_period_len': config['wear_time']['min_period_len'],
                'spike_tolerance': config['wear_time']['spike_tolerance'],
                'spike_stim_min': config['wear_time']['spike_stim_min'],
                'spike_stim_max': config['wear_time']['spike_stim_max'],
                'spike_surround_min': config['wear_time']['spike_surround_min']
            },
            parent_data=clean_path,
            additional_info={
                'n_records': len(df_cleaned),
                'n_participants': df_cleaned[FitBitColumns.ID].nunique(),
                'wear_rate': float(wear_rate)
            }
        )

    # Step 4: Downsample the data (optional)
    if config['downsample']['enable']:
        logger.info(f"Downsampling data to {config['downsample']['interval']}-minute intervals...")
        df_downsampled = downsample_fitbit_data(
            df_cleaned,
            interval=config['downsample']['interval'],
            threshold=config['downsample']['threshold']
        )
        logger.info(f'After downsampling: {len(df_downsampled)} records')

        # Save downsampled data NESTED inside wear_time folder (or cleaned if no wear_time)
        downsample_folder = generate_downsample_folder_name(
            config['downsample']['interval'],
            config['downsample']['threshold']
        )
        # Nest inside wear_time dir if it exists, otherwise inside cleaned dir
        parent_for_downsample_dir = wear_dir if wear_dir else clean_dir
        parent_for_downsample_path = wear_path if wear_path else clean_path

        downsample_dir, downsample_path = get_output_path(
            config['data']['processed_dir'],
            downsample_folder,
            'fitbit_downsampled.parquet',
            parent_dir=parent_for_downsample_dir  # Nest inside parent folder
        )
        df_downsampled.to_parquet(downsample_path, index=False)
        logger.info(f'Downsampled data saved to {downsample_path}')

        # Save metadata for downsampled data
        save_metadata(
            downsample_dir,
            stage='downsampled',
            params={
                'interval': config['downsample']['interval'],
                'threshold': config['downsample']['threshold']
            },
            parent_data=parent_for_downsample_path,
            additional_info={
                'n_records': len(df_downsampled),
                'n_participants': df_downsampled[FitBitColumns.ID].nunique()
            }
        )
    else:
        df_downsampled = df_cleaned

    # Log summary statistics
    logger.info('=== Processing Summary ===')
    logger.info(f'Initial records: {len(df)}')
    logger.info(f'After cleaning: {len(df_cleaned)}')
    if config['downsample']['enable']:
        logger.info(f'After downsampling: {len(df_downsampled)}')
    logger.info(f'Final participants: {df_downsampled[FitBitColumns.ID].nunique()}')
    logger.info('Preprocessing complete!')

    return df_downsampled


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Preprocess Fitbit data')
    parser.add_argument(
        '--config',
        type=str,
        default='configs/fitbit_preprocess.yaml',
        help='Path to configuration file'
    )

    args = parser.parse_args()
    preprocess_fitbit_data(args.config)
