import pandas as pd
import numpy as np
from joblib import Parallel, delayed, cpu_count
from src.preprocessing.constant import FitBitColumns
from tqdm import tqdm
import time

def clean_fitbit_data(df: pd.DataFrame,
                      keep_calibration: bool=False) -> pd.DataFrame:
    
    # step 1: Remove unreliable data
    n_records_before = df.shape[0]
    print(f'Initial number of records: {n_records_before}')
    df = df[df[FitBitColumns.RELIABILITY] == 1]
    n_records_after = df.shape[0]
    print(f'removed unreliable records: {n_records_before - n_records_after}, {round((n_records_before - n_records_after)/n_records_before*100,2)}%')

    # step 2: Optionally remove uncalibrated data
    if not keep_calibration:
        n_records_before = df.shape[0]
        df = df[df[FitBitColumns.CALIBRATION] == 1]
        n_records_after = df.shape[0]
        print(f'removed uncalibrated records: {n_records_before - n_records_after}, {round((n_records_before - n_records_after)/n_records_before*100,2)}%')

    return df

def _process_participant(seqn_data: tuple,
                        min_period_len: int,
                        spike_tolerance: int,
                        spike_stim_min: int,
                        spike_stim_max: int,
                        spike_surround_min: int,
                        verbose: bool = False) -> tuple:
    """
    Process a single participant's data for wear time detection.

    Args:
        seqn_data: Tuple of (seqn, intensity_array, indices_in_original_df)
        Other args: Parameters for the Choi algorithm
        verbose: Print processing time for this participant

    Returns:
        Tuple of (seqn, wear_mask, indices_in_original_df)
    """
    seqn, intensity, indices = seqn_data

    if verbose:
        start = time.time()

    # Detect non-wear intervals
    nonwear_mask = _detect_nonwear_choi(
        intensity,
        min_period_len=min_period_len,
        spike_tolerance=spike_tolerance,
        spike_stim_min=spike_stim_min,
        spike_stim_max=spike_stim_max,
        spike_surround_min=spike_surround_min
    )

    wear_mask = (~nonwear_mask).astype(int)

    if verbose:
        elapsed = time.time() - start
        print(f"Participant {seqn}: {len(intensity)} records processed in {elapsed:.3f}s")

    return (seqn, wear_mask, indices)


def generate_wear_time_mask(df: pd.DataFrame,
                           min_period_len: int = 90,
                           spike_tolerance: int = 2,
                           spike_stim_min: int = 0,
                           spike_stim_max: int = 100,
                           spike_surround_min: int = 30,
                           n_jobs: int = -1,
                           chunksize: int = None,
                           verbose: bool = True,
                           show_progress: bool = True) -> pd.DataFrame:
    """
    Generate wear time mask using Choi et al. 2011 non-wear algorithm.
    Uses parallel processing for faster computation on large datasets.

    Algorithm: Find maximal intervals [a,b] where:
      1. Length ≥ 90 minutes
      2. At most 2 minutes with counts in (0, 100] (spikes)
      3. No two spike minutes are consecutive
      4. Each spike must be surrounded by ≥30 minutes of zeros on both sides

    Reference: Choi et al. 2011 - "Validation of accelerometer wear and nonwear time
    classification algorithm" https://pubmed.ncbi.nlm.nih.gov/21681120/

    Args:
        df: DataFrame with columns SEQN (ID) and PAXINTEN (intensity)
        min_period_len: Minimum length for non-wear period (default: 90 min)
        spike_tolerance: Maximum allowed spike minutes (default: 2)
        spike_stim_min: Spike lower bound, exclusive (default: 0)
        spike_stim_max: Spike upper bound, inclusive (default: 100)
        spike_surround_min: Required zero minutes around spikes (default: 30)
        n_jobs: Number of parallel jobs. -1 uses all CPU cores, 1 disables parallelization (default: -1)
        chunksize: Number of participants per worker task. Auto-computed if None (default: None)
        verbose: Print detailed progress information (default: True)
        show_progress: Show progress bar using tqdm (default: True)

    Returns:
        DataFrame with added 'wear_time' column (1=wear, 0=non-wear)
    """
    df = df.copy()
    df[FitBitColumns.WEAR_FLAG] = 1  # Default: wearing

    # Use groupby for efficient data access (avoids repeated full-table scans)
    if verbose:
        print("Grouping data by participant ID...")

    grouped = df.groupby(FitBitColumns.ID, sort=False)
    n_participants = len(grouped)

    # Determine number of workers
    if n_jobs == -1:
        n_workers = cpu_count()
    elif n_jobs == 1:
        n_workers = 1
    else:
        n_workers = n_jobs

    # Auto-decide: use parallel processing only if beneficial
    # Threshold: use parallel if we have many participants (>500) OR explicitly requested
    if n_participants < 500 and n_jobs == -1:
        print(f"Processing {n_participants} participants sequentially (small dataset)...")
        n_workers = 1

    # Sequential processing
    if n_workers == 1:
        iterator = tqdm(grouped, desc="Processing participants", total=n_participants) if show_progress else grouped
        for seqn, group_df in iterator:
            intensity = group_df[FitBitColumns.INTENSITY].values

            if verbose and not show_progress:
                print(f"Processing participant (ID: {seqn}), records: {len(intensity)}")

            nonwear_mask = _detect_nonwear_choi(
                intensity,
                min_period_len=min_period_len,
                spike_tolerance=spike_tolerance,
                spike_stim_min=spike_stim_min,
                spike_stim_max=spike_stim_max,
                spike_surround_min=spike_surround_min
            )

            df.loc[group_df.index, FitBitColumns.WEAR_FLAG] = (~nonwear_mask).astype(int)
        return df

    # Parallel processing for large datasets using joblib
    # Prepare data using groupby (much faster than repeated masking)
    if verbose:
        print("Preparing participant data for parallel processing...")

    participant_data = []
    for seqn, group_df in grouped:
        indices = group_df.index.values
        intensity = group_df[FitBitColumns.INTENSITY].values
        participant_data.append((seqn, intensity, indices))

    # Compute optimal batch_size (similar to chunksize)
    if chunksize is None:
        batch_size = max(1, n_participants // (n_workers * 4))
    else:
        batch_size = chunksize

    # Process in parallel using joblib
    print(f"Processing {n_participants} participants using {n_workers} workers (batch_size={batch_size})...")

    # Wrap with tqdm if show_progress is enabled
    if show_progress:
        # Using tqdm with joblib for progress tracking
        results = Parallel(n_jobs=n_workers, batch_size=batch_size, backend='loky')(
            delayed(_process_participant)(
                data,
                min_period_len=min_period_len,
                spike_tolerance=spike_tolerance,
                spike_stim_min=spike_stim_min,
                spike_stim_max=spike_stim_max,
                spike_surround_min=spike_surround_min,
                verbose=False
            )
            for data in tqdm(participant_data, desc="Processing participants")
        )
    else:
        results = Parallel(n_jobs=n_workers, batch_size=batch_size, backend='loky')(
            delayed(_process_participant)(
                data,
                min_period_len=min_period_len,
                spike_tolerance=spike_tolerance,
                spike_stim_min=spike_stim_min,
                spike_stim_max=spike_stim_max,
                spike_surround_min=spike_surround_min,
                verbose=verbose
            )
            for data in participant_data
        )

    # Apply results back to DataFrame
    if verbose:
        print("Applying results back to DataFrame...")
    for seqn, wear_mask, indices in results:
        df.loc[indices, FitBitColumns.WEAR_FLAG] = wear_mask

    return df


def _detect_nonwear_choi(intensity: np.ndarray,
                        min_period_len: int = 90,
                        spike_tolerance: int = 2,
                        spike_stim_min: int = 0,
                        spike_stim_max: int = 100,
                        spike_surround_min: int = 30) -> np.ndarray:
    """
    Detect non-wear periods using Choi et al. 2011 algorithm.
    Optimized O(n) implementation.

    Returns:
        Boolean array where True = non-wear, False = wear
    """
    n = len(intensity)
    nonwear = np.zeros(n, dtype=bool)

    # Classify each minute
    is_zero = (intensity == 0)
    is_spike = (intensity > spike_stim_min) & (intensity <= spike_stim_max)
    is_high = (intensity > spike_stim_max)

    # EARLY EXIT: Check if data is unsuitable for non-wear detection
    # If there are very few zeros, non-wear detection is futile
    zero_pct = np.sum(is_zero) / n
    if zero_pct < 0.01:  # Less than 1% zeros
        # No meaningful non-wear periods can exist
        return nonwear  # Return all False (all wear)

    # Find high activity boundaries to split search space
    high_indices = np.where(is_high)[0]

    # If no high activity, search entire array
    if len(high_indices) == 0:
        segments = [(0, n)]
    else:
        # Create segments between high activity periods
        segments = []
        start = 0
        for high_idx in high_indices:
            if high_idx > start:
                segments.append((start, high_idx))
            start = high_idx + 1
        if start < n:
            segments.append((start, n))

    # Process each segment independently (guaranteed no high activity within)
    for seg_start, seg_end in segments:
        seg_len = seg_end - seg_start
        if seg_len < min_period_len:
            continue  # Segment too short to contain non-wear period

        # Extract segment data
        seg_is_zero = is_zero[seg_start:seg_end]
        seg_is_spike = is_spike[seg_start:seg_end]

        # Find all spike positions in segment
        spike_positions = np.where(seg_is_spike)[0]
        n_spikes = len(spike_positions)

        if n_spikes == 0:
            # No spikes - entire segment is non-wear if long enough
            nonwear[seg_start:seg_end] = True
            continue

        if n_spikes > spike_tolerance:
            # Too many spikes - need to find maximal valid intervals
            _process_segment_with_many_spikes(
                nonwear, seg_start, seg_end, seg_is_zero, spike_positions,
                min_period_len, spike_tolerance, spike_surround_min
            )
        else:
            # Few spikes - check if entire segment qualifies
            # Check for consecutive spikes
            if n_spikes > 1:
                diffs = np.diff(spike_positions)
                if np.any(diffs == 1):
                    # Has consecutive spikes - need more careful processing
                    _process_segment_with_many_spikes(
                        nonwear, seg_start, seg_end, seg_is_zero, spike_positions,
                        min_period_len, spike_tolerance, spike_surround_min
                    )
                    continue

            # Validate spike boundaries for entire segment
            valid = True
            for spike_pos in spike_positions:
                # Check left boundary
                left_start = max(0, spike_pos - spike_surround_min)
                if spike_pos - left_start < spike_surround_min:
                    valid = False
                    break
                if not np.all(seg_is_zero[left_start:spike_pos]):
                    valid = False
                    break

                # Check right boundary
                right_end = min(seg_len, spike_pos + 1 + spike_surround_min)
                if right_end - (spike_pos + 1) < spike_surround_min:
                    valid = False
                    break
                if not np.all(seg_is_zero[spike_pos + 1:right_end]):
                    valid = False
                    break

            if valid:
                nonwear[seg_start:seg_end] = True

    return nonwear


def _process_segment_with_many_spikes(nonwear, seg_start, seg_end, seg_is_zero,
                                      spike_positions, min_period_len,
                                      spike_tolerance, spike_surround_min):
    """Helper to process segments with many spikes using greedy approach."""
    seg_len = seg_end - seg_start
    i = 0

    while i < seg_len:
        # Try to grow a non-wear interval starting at i
        j = i
        spike_count = 0
        local_spike_positions = []

        # Extend interval while conditions are met
        while j < seg_len:
            spike_idx = np.searchsorted(spike_positions, j)
            if spike_idx < len(spike_positions) and spike_positions[spike_idx] == j:
                # This is a spike position
                if spike_count >= spike_tolerance:
                    break

                # Check for consecutive spikes
                if local_spike_positions and j == local_spike_positions[-1] + 1:
                    break

                local_spike_positions.append(j)
                spike_count += 1

            j += 1

        # Check if interval is valid
        interval_len = j - i

        if interval_len >= min_period_len:
            # Validate spike boundaries
            valid = True
            for spike_pos in local_spike_positions:
                # Check left boundary
                left_start = max(i, spike_pos - spike_surround_min)
                if spike_pos - left_start < spike_surround_min:
                    valid = False
                    break
                if not np.all(seg_is_zero[left_start:spike_pos]):
                    valid = False
                    break

                # Check right boundary
                right_end = min(j, spike_pos + 1 + spike_surround_min)
                if right_end - (spike_pos + 1) < spike_surround_min:
                    valid = False
                    break
                if not np.all(seg_is_zero[spike_pos + 1:right_end]):
                    valid = False
                    break

            if valid:
                nonwear[seg_start + i:seg_start + j] = True
                i = j  # Jump past this interval
                continue

        i += 1


def downsample_fitbit_data(df: pd.DataFrame,
                           interval: int=5,
                           threshold: float=0.2) -> pd.DataFrame:
    """
    Downsample Fitbit data to coarser intervals (e.g., 5-minute epochs).

    Args:
        df: DataFrame with Fitbit data
        interval: Downsampling interval in minutes (default: 5)
        threshold: Proportion of wear_flag=1 required to mark downsampled interval as valid (default: 0.2)

    Returns:
        Downsampled DataFrame with the following columns:
        - Time columns (DAY, HOUR, MINUTE, MINS_INDEX): First minute of each interval
        - INTENSITY: Sum of intensity over the interval
        - ATTENTION_FLAG: 1 if wear proportion >= threshold, else 0
        - WEAR_TIME: Count of minutes with wear_flag=1 in the interval
        - INTENSITY_MEAN: Average intensity per minute during wear time only
    """
    df = df.copy()

    df[f'{FitBitColumns.INTENSITY}_{FitBitColumns.WEAR_FLAG}'] = df[FitBitColumns.WEAR_FLAG] * df[FitBitColumns.INTENSITY]

    # Handle both 0-indexed (tests) and 1-indexed (NHANES data) MINS_INDEX
    # If min value is 0, it's 0-indexed; if min is 1, it's 1-indexed
    min_index = df[FitBitColumns.MINS_INDEX].min()
    if min_index == 0:
        # 0-indexed data: use as-is
        df[FitBitColumns.INTERVAL_GROUP] = df[FitBitColumns.MINS_INDEX] // interval
    else:
        # 1-indexed data (NHANES): subtract 1 first
        df[FitBitColumns.INTERVAL_GROUP] = (df[FitBitColumns.MINS_INDEX] - 1) // interval

    # downsample by interval_group
    downsampled = df.groupby([FitBitColumns.ID, FitBitColumns.INTERVAL_GROUP]).agg({
        FitBitColumns.DAY: 'first',
        FitBitColumns.HOUR: 'first',
        FitBitColumns.MINUTE: 'first',
        FitBitColumns.MINS_INDEX: 'first',
        FitBitColumns.INTENSITY: 'sum',
        FitBitColumns.WEAR_FLAG: ['mean', 'sum'],
        f'{FitBitColumns.INTENSITY}_{FitBitColumns.WEAR_FLAG}': 'sum'
    }).reset_index()

    # Flatten column names
    downsampled.columns = [
        FitBitColumns.ID,
        FitBitColumns.INTERVAL_GROUP,
        FitBitColumns.DAY,
        FitBitColumns.HOUR,
        FitBitColumns.MINUTE,
        FitBitColumns.MINS_INDEX,
        FitBitColumns.INTENSITY,
        f'{FitBitColumns.WEAR_FLAG}_mean',
        FitBitColumns.WEAR_TIME,
        'intensity_wear_sum'
    ]

    # Calculate attention_flag (1 mean of wear_flag >= threshold, else 0)
    downsampled[FitBitColumns.ATTENTION_FLAG] = (downsampled[f'{FitBitColumns.WEAR_FLAG}_mean'] >= threshold).astype(int)

    # Calculate mean intensity (average intensity per minute during wear time)
    # Use intensity from wear minutes only, divided by number of wear minutes
    downsampled[FitBitColumns.INTENSITY_MEAN] = np.where(
        downsampled[f'{FitBitColumns.WEAR_FLAG}_mean'] > 0,
        downsampled['intensity_wear_sum'] / downsampled[FitBitColumns.WEAR_TIME],
        0
    )

    # Drop temporary columns
    downsampled = downsampled.drop(columns=[f'{FitBitColumns.WEAR_FLAG}_mean', 'intensity_wear_sum'])

    return downsampled
