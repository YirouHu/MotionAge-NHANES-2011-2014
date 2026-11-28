import numpy as np
import pandas as pd
import pytest
from src.preprocessing.clean_data import generate_wear_time_mask, _detect_nonwear_choi, downsample_fitbit_data
from src.preprocessing.constant import FitBitColumns


def test_all_zeros_detected_as_nonwear():
    """Test that 90+ minutes of zeros are detected as non-wear."""
    intensity = np.zeros(100)
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    assert nonwear.sum() == 100, "All zeros should be detected as non-wear"


def test_high_activity_is_wear():
    """Test that high activity (>100) is always wear time."""
    intensity = np.array([200] * 100)
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    assert nonwear.sum() == 0, "High activity should not be non-wear"


def test_short_zero_period_not_detected():
    """Test that <90 minutes of zeros are NOT detected as non-wear."""
    intensity = np.zeros(89)
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    assert nonwear.sum() == 0, "Short periods should not be detected as non-wear"


def test_single_spike_with_boundaries():
    """Test non-wear with 1 spike surrounded by 30+ min zeros."""
    # 30 zeros + 1 spike + 30 zeros + padding = 90 min
    intensity = np.concatenate([
        np.zeros(40),     # 40 zeros before spike
        np.array([50]),   # 1 spike
        np.zeros(49)      # 49 zeros after spike (total = 90)
    ])
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    assert nonwear.sum() == 90, "Should detect non-wear with valid spike"


def test_two_spikes_non_consecutive():
    """Test non-wear with 2 non-consecutive spikes, both with 30-min boundaries."""
    intensity = np.concatenate([
        np.zeros(30),     # 30 zeros
        np.array([50]),   # spike 1
        np.zeros(30),     # 30 zeros between spikes
        np.array([80]),   # spike 2
        np.zeros(30)      # 30 zeros after (total = 92)
    ])
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    assert nonwear.sum() == 92, "Should detect non-wear with 2 valid spikes"


def test_consecutive_spikes_rejected():
    """Test that consecutive spikes break non-wear period."""
    intensity = np.concatenate([
        np.zeros(40),
        np.array([50, 60]),  # consecutive spikes
        np.zeros(50)
    ])
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    assert nonwear.sum() == 0, "Consecutive spikes should prevent non-wear detection"


def test_spike_without_30min_boundary():
    """Test that spike without 30-min boundary rejects the interval."""
    intensity = np.concatenate([
        np.zeros(20),     # only 20 zeros (< 30)
        np.array([50]),   # spike
        np.zeros(70)
    ])
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    assert nonwear.sum() == 0, "Spike needs 30-min zero boundary"


def test_too_many_spikes():
    """Test greedy detection with 3 spikes - first 92 min should be non-wear."""
    intensity = np.concatenate([
        np.zeros(30),     # [0-29]
        np.array([50]),   # [30] spike 1
        np.zeros(30),     # [31-60]
        np.array([60]),   # [61] spike 2
        np.zeros(30),     # [62-91]
        np.array([70]),   # [92] spike 3
        np.zeros(30)      # [93-122]
    ])
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)

    # Greedy algorithm detects [0, 92) as non-wear (2 spikes, valid boundaries)
    # Remaining [92, 123) is only 31 minutes, too short to qualify
    assert nonwear.sum() == 92, "First 92 minutes should be detected as non-wear"
    assert nonwear[:92].all(), "Positions 0-91 should be non-wear"
    assert not nonwear[92:].any(), "Remaining positions should be wear (too short)"


def test_spike_above_threshold():
    """Test that spike >100 breaks the non-wear interval."""
    intensity = np.concatenate([
        np.zeros(40),
        np.array([150]),  # above threshold
        np.zeros(50)
    ])
    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)
    # Should detect two separate intervals if they're long enough
    # In this case, neither side is >= 90 min
    assert nonwear.sum() == 0, "High activity should break non-wear"


def test_dataframe_integration():
    """Test the main function with a simple DataFrame."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 100,
        FitBitColumns.INTENSITY: np.zeros(100)
    })

    result = generate_wear_time_mask(df)

    assert FitBitColumns.WEAR_FLAG in result.columns
    assert result[FitBitColumns.WEAR_FLAG].sum() == 0, "All zeros should be non-wear"


def test_multiple_participants():
    """Test with multiple participants."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 100 + [2] * 100,
        FitBitColumns.INTENSITY: np.concatenate([
            np.zeros(100),      # participant 1: all non-wear
            np.ones(100) * 200  # participant 2: all wear
        ])
    })

    result = generate_wear_time_mask(df)

    # Participant 1 should have all non-wear
    p1_wear = result[result[FitBitColumns.ID] == 1][FitBitColumns.WEAR_FLAG].sum()
    assert p1_wear == 0, "Participant 1 should be all non-wear"

    # Participant 2 should have all wear
    p2_wear = result[result[FitBitColumns.ID] == 2][FitBitColumns.WEAR_FLAG].sum()
    assert p2_wear == 100, "Participant 2 should be all wear"


def test_mixed_wear_nonwear():
    """Test realistic pattern: wear -> non-wear -> wear."""
    intensity = np.concatenate([
        np.ones(50) * 300,  # 50 min active (wear)
        np.zeros(100),      # 100 min non-wear
        np.ones(50) * 300   # 50 min active (wear)
    ])

    nonwear = _detect_nonwear_choi(intensity, min_period_len=90)

    # Check that the middle 100 minutes are non-wear
    assert nonwear[50:150].all(), "Middle section should be non-wear"
    assert not nonwear[:50].any(), "First section should be wear"
    assert not nonwear[150:].any(), "Last section should be wear"


def test_parallel_vs_sequential():
    """Test that parallel processing produces the same results as sequential."""
    # Create a realistic test dataset with multiple participants
    np.random.seed(42)
    n_participants = 10
    records_per_participant = 200

    participant_ids = []
    intensities = []

    for i in range(n_participants):
        participant_ids.extend([i] * records_per_participant)
        # Create varied patterns
        pattern = np.concatenate([
            np.random.randint(200, 500, 50),  # active period
            np.zeros(100),                     # non-wear period
            np.random.randint(150, 400, 50)    # active period
        ])
        intensities.extend(pattern)

    df = pd.DataFrame({
        FitBitColumns.ID: participant_ids,
        FitBitColumns.INTENSITY: intensities
    })

    # Run sequential version
    result_sequential = generate_wear_time_mask(df.copy(), n_jobs=1)

    # Run parallel version with 2 workers
    result_parallel = generate_wear_time_mask(df.copy(), n_jobs=2)

    # Compare results
    pd.testing.assert_frame_equal(
        result_sequential.sort_index(),
        result_parallel.sort_index(),
        check_dtype=True
    )


# =====================================================
# Tests for downsample_fitbit_data
# =====================================================

def test_downsample_basic_5min_interval():
    """Test basic downsampling to 5-minute intervals with all wear time."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 10,
        FitBitColumns.DAY: [1] * 10,
        FitBitColumns.HOUR: [10] * 10,
        FitBitColumns.MINUTE: list(range(10)),
        FitBitColumns.MINS_INDEX: list(range(10)),
        FitBitColumns.INTENSITY: [100, 200, 150, 180, 220, 300, 250, 280, 260, 240],
        FitBitColumns.WEAR_FLAG: [1] * 10
    })

    result = downsample_fitbit_data(df, interval=5)

    # Should have 2 intervals: [0-4] and [5-9]
    assert len(result) == 2

    # Check first interval [0-4]
    interval_0 = result[result[FitBitColumns.INTERVAL_GROUP] == 0].iloc[0]
    assert interval_0[FitBitColumns.INTENSITY] == 100 + 200 + 150 + 180 + 220  # sum
    assert interval_0[FitBitColumns.WEAR_TIME] == 5  # all 5 minutes are wear
    assert interval_0[FitBitColumns.ATTENTION_FLAG] == 1  # >= threshold
    assert interval_0[FitBitColumns.INTENSITY_MEAN] == (100 + 200 + 150 + 180 + 220) / 5
    assert interval_0[FitBitColumns.MINUTE] == 0  # first minute

    # Check second interval [5-9]
    interval_1 = result[result[FitBitColumns.INTERVAL_GROUP] == 1].iloc[0]
    assert interval_1[FitBitColumns.INTENSITY] == 300 + 250 + 280 + 260 + 240
    assert interval_1[FitBitColumns.WEAR_TIME] == 5
    assert interval_1[FitBitColumns.ATTENTION_FLAG] == 1
    assert interval_1[FitBitColumns.MINUTE] == 5


def test_downsample_partial_wear():
    """Test downsampling with partial wear time."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 5,
        FitBitColumns.DAY: [1] * 5,
        FitBitColumns.HOUR: [10] * 5,
        FitBitColumns.MINUTE: list(range(5)),
        FitBitColumns.MINS_INDEX: list(range(5)),
        FitBitColumns.INTENSITY: [100, 200, 150, 180, 220],
        FitBitColumns.WEAR_FLAG: [1, 1, 0, 0, 1]  # 3 out of 5 minutes are wear
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.5)

    assert len(result) == 1
    interval = result.iloc[0]

    # Total intensity sum
    assert interval[FitBitColumns.INTENSITY] == 100 + 200 + 150 + 180 + 220

    # Wear time should be 3 minutes
    assert interval[FitBitColumns.WEAR_TIME] == 3

    # Attention flag: 3/5 = 0.6 >= 0.5 threshold
    assert interval[FitBitColumns.ATTENTION_FLAG] == 1

    # Mean intensity only from wear minutes: (100 + 200 + 220) / 3
    assert interval[FitBitColumns.INTENSITY_MEAN] == (100 + 200 + 220) / 3


def test_downsample_below_threshold():
    """Test that attention_flag is 0 when wear proportion is below threshold."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 5,
        FitBitColumns.DAY: [1] * 5,
        FitBitColumns.HOUR: [10] * 5,
        FitBitColumns.MINUTE: list(range(5)),
        FitBitColumns.MINS_INDEX: list(range(5)),
        FitBitColumns.INTENSITY: [100, 200, 150, 180, 220],
        FitBitColumns.WEAR_FLAG: [1, 0, 0, 0, 0]  # only 1 out of 5 is wear
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.5)

    assert len(result) == 1
    interval = result.iloc[0]

    # Wear time proportion: 1/5 = 0.2 < 0.5 threshold
    assert interval[FitBitColumns.WEAR_TIME] == 1
    assert interval[FitBitColumns.ATTENTION_FLAG] == 0

    # Mean intensity only from the 1 wear minute
    assert interval[FitBitColumns.INTENSITY_MEAN] == 100


def test_downsample_no_wear_time():
    """Test downsampling when no minutes have wear_flag=1."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 5,
        FitBitColumns.DAY: [1] * 5,
        FitBitColumns.HOUR: [10] * 5,
        FitBitColumns.MINUTE: list(range(5)),
        FitBitColumns.MINS_INDEX: list(range(5)),
        FitBitColumns.INTENSITY: [100, 200, 150, 180, 220],
        FitBitColumns.WEAR_FLAG: [0, 0, 0, 0, 0]  # no wear time
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.2)

    assert len(result) == 1
    interval = result.iloc[0]

    # Wear time should be 0
    assert interval[FitBitColumns.WEAR_TIME] == 0
    assert interval[FitBitColumns.ATTENTION_FLAG] == 0

    # Mean intensity should be 0 (avoid division by zero)
    assert interval[FitBitColumns.INTENSITY_MEAN] == 0


def test_downsample_multiple_participants():
    """Test downsampling with multiple participants."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        FitBitColumns.DAY: [1] * 10,
        FitBitColumns.HOUR: [10] * 10,
        FitBitColumns.MINUTE: list(range(5)) + list(range(5)),
        FitBitColumns.MINS_INDEX: list(range(5)) + list(range(5)),
        FitBitColumns.INTENSITY: [100, 200, 150, 180, 220, 50, 60, 70, 80, 90],
        FitBitColumns.WEAR_FLAG: [1, 1, 1, 1, 1, 1, 1, 0, 0, 1]
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.5)

    assert len(result) == 2  # 1 interval per participant

    # Check participant 1
    p1 = result[result[FitBitColumns.ID] == 1].iloc[0]
    assert p1[FitBitColumns.INTENSITY] == 100 + 200 + 150 + 180 + 220
    assert p1[FitBitColumns.WEAR_TIME] == 5
    assert p1[FitBitColumns.ATTENTION_FLAG] == 1

    # Check participant 2
    p2 = result[result[FitBitColumns.ID] == 2].iloc[0]
    assert p2[FitBitColumns.INTENSITY] == 50 + 60 + 70 + 80 + 90
    assert p2[FitBitColumns.WEAR_TIME] == 3  # only 3 wear minutes
    assert p2[FitBitColumns.ATTENTION_FLAG] == 1  # 3/5 = 0.6 >= 0.5
    assert p2[FitBitColumns.INTENSITY_MEAN] == (50 + 60 + 90) / 3


def test_downsample_different_intervals():
    """Test downsampling with different interval sizes."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 10,
        FitBitColumns.DAY: [1] * 10,
        FitBitColumns.HOUR: [10] * 10,
        FitBitColumns.MINUTE: list(range(10)),
        FitBitColumns.MINS_INDEX: list(range(10)),
        FitBitColumns.INTENSITY: [100] * 10,
        FitBitColumns.WEAR_FLAG: [1] * 10
    })

    # Test 2-minute intervals
    result_2min = downsample_fitbit_data(df, interval=2)
    assert len(result_2min) == 5  # 10 minutes / 2 = 5 intervals

    # Test 10-minute intervals
    result_10min = downsample_fitbit_data(df, interval=10)
    assert len(result_10min) == 1  # all in one interval


def test_downsample_preserves_first_timestamp():
    """Test that downsampled data takes the first timestamp of each interval."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 10,
        FitBitColumns.DAY: [1, 1, 1, 1, 1, 2, 2, 2, 2, 2],
        FitBitColumns.HOUR: [10, 10, 10, 10, 10, 11, 11, 11, 11, 11],
        FitBitColumns.MINUTE: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        FitBitColumns.MINS_INDEX: list(range(10)),
        FitBitColumns.INTENSITY: [100] * 10,
        FitBitColumns.WEAR_FLAG: [1] * 10
    })

    result = downsample_fitbit_data(df, interval=5)

    # First interval should have DAY=1, HOUR=10, MINUTE=0
    interval_0 = result[result[FitBitColumns.INTERVAL_GROUP] == 0].iloc[0]
    assert interval_0[FitBitColumns.DAY] == 1
    assert interval_0[FitBitColumns.HOUR] == 10
    assert interval_0[FitBitColumns.MINUTE] == 0

    # Second interval should have DAY=2, HOUR=11, MINUTE=5
    interval_1 = result[result[FitBitColumns.INTERVAL_GROUP] == 1].iloc[0]
    assert interval_1[FitBitColumns.DAY] == 2
    assert interval_1[FitBitColumns.HOUR] == 11
    assert interval_1[FitBitColumns.MINUTE] == 5


def test_downsample_threshold_boundary():
    """Test attention_flag at exact threshold boundary."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 5,
        FitBitColumns.DAY: [1] * 5,
        FitBitColumns.HOUR: [10] * 5,
        FitBitColumns.MINUTE: list(range(5)),
        FitBitColumns.MINS_INDEX: list(range(5)),
        FitBitColumns.INTENSITY: [100, 200, 150, 180, 220],
        FitBitColumns.WEAR_FLAG: [1, 0, 0, 0, 0]  # exactly 1/5 = 0.2
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.2)
    interval = result.iloc[0]

    # At threshold (0.2), should be marked as attention
    assert interval[FitBitColumns.ATTENTION_FLAG] == 1

    # Just below threshold
    result_below = downsample_fitbit_data(df, interval=5, threshold=0.21)
    interval_below = result_below.iloc[0]
    assert interval_below[FitBitColumns.ATTENTION_FLAG] == 0


def test_downsample_intensity_only_from_wear():
    """Test that intensity_mean only considers wear time, not total time."""
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 5,
        FitBitColumns.DAY: [1] * 5,
        FitBitColumns.HOUR: [10] * 5,
        FitBitColumns.MINUTE: list(range(5)),
        FitBitColumns.MINS_INDEX: list(range(5)),
        FitBitColumns.INTENSITY: [100, 0, 0, 0, 200],
        FitBitColumns.WEAR_FLAG: [1, 0, 0, 0, 1]
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.2)
    interval = result.iloc[0]

    # Total intensity = 100 + 0 + 0 + 0 + 200 = 300
    assert interval[FitBitColumns.INTENSITY] == 300

    # Mean intensity = (100 + 200) / 2 = 150 (only wear minutes)
    # NOT 300 / 5 = 60 (which would incorrectly include non-wear minutes)
    assert interval[FitBitColumns.INTENSITY_MEAN] == 150


def test_downsample_non_continuous_index():
    """Test downsampling with non-continuous minute indices (gaps in data)."""
    # Simulate data with gaps: minutes [0,1,2,5,6,7,10,11,12,13,14]
    # Intervals should be based on MINS_INDEX // interval:
    # - interval 0: [0,1,2] (3 minutes)
    # - interval 1: [5,6,7] (3 minutes)
    # - interval 2: [10,11,12,13,14] (5 minutes)
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 11,
        FitBitColumns.DAY: [1] * 11,
        FitBitColumns.HOUR: [10] * 11,
        FitBitColumns.MINUTE: [0, 1, 2, 5, 6, 7, 10, 11, 12, 13, 14],
        FitBitColumns.MINS_INDEX: [0, 1, 2, 5, 6, 7, 10, 11, 12, 13, 14],
        FitBitColumns.INTENSITY: [100, 110, 120, 200, 210, 220, 300, 310, 320, 330, 340],
        FitBitColumns.WEAR_FLAG: [1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1]  # one non-wear in interval 1
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.5)

    # Should have 3 intervals
    assert len(result) == 3

    # Interval 0: minutes [0,1,2] - all wear
    interval_0 = result[result[FitBitColumns.INTERVAL_GROUP] == 0].iloc[0]
    assert interval_0[FitBitColumns.INTENSITY] == 100 + 110 + 120
    assert interval_0[FitBitColumns.WEAR_TIME] == 3
    assert interval_0[FitBitColumns.ATTENTION_FLAG] == 1  # 3/3 = 1.0 >= 0.5
    assert interval_0[FitBitColumns.INTENSITY_MEAN] == (100 + 110 + 120) / 3
    assert interval_0[FitBitColumns.MINUTE] == 0

    # Interval 1: minutes [5,6,7] - 2 wear, 1 non-wear
    interval_1 = result[result[FitBitColumns.INTERVAL_GROUP] == 1].iloc[0]
    assert interval_1[FitBitColumns.INTENSITY] == 200 + 210 + 220
    assert interval_1[FitBitColumns.WEAR_TIME] == 2  # only minutes 5 and 6
    assert interval_1[FitBitColumns.ATTENTION_FLAG] == 1  # 2/3 = 0.67 >= 0.5 threshold
    assert interval_1[FitBitColumns.INTENSITY_MEAN] == (200 + 210) / 2  # only wear minutes
    assert interval_1[FitBitColumns.MINUTE] == 5

    # Interval 2: minutes [10,11,12,13,14] - all wear
    interval_2 = result[result[FitBitColumns.INTERVAL_GROUP] == 2].iloc[0]
    assert interval_2[FitBitColumns.INTENSITY] == 300 + 310 + 320 + 330 + 340
    assert interval_2[FitBitColumns.WEAR_TIME] == 5
    assert interval_2[FitBitColumns.ATTENTION_FLAG] == 1  # 5/5 = 1.0 >= 0.5
    assert interval_2[FitBitColumns.INTENSITY_MEAN] == (300 + 310 + 320 + 330 + 340) / 5
    assert interval_2[FitBitColumns.MINUTE] == 10


def test_downsample_large_gap_creates_separate_intervals():
    """Test that large gaps in indices create separate intervals as expected."""
    # Minutes: [0,1,2,3,4, 100,101,102,103,104]
    # Interval groups: [0,0,0,0,0, 20,20,20,20,20]
    df = pd.DataFrame({
        FitBitColumns.ID: [1] * 10,
        FitBitColumns.DAY: [1] * 5 + [2] * 5,
        FitBitColumns.HOUR: [10] * 5 + [11] * 5,
        FitBitColumns.MINUTE: [0, 1, 2, 3, 4, 0, 1, 2, 3, 4],
        FitBitColumns.MINS_INDEX: [0, 1, 2, 3, 4, 100, 101, 102, 103, 104],
        FitBitColumns.INTENSITY: [100] * 5 + [200] * 5,
        FitBitColumns.WEAR_FLAG: [1] * 10
    })

    result = downsample_fitbit_data(df, interval=5, threshold=0.2)

    # Should have 2 separate intervals due to gap
    assert len(result) == 2

    # First interval: group 0 (minutes 0-4)
    interval_0 = result[result[FitBitColumns.INTERVAL_GROUP] == 0].iloc[0]
    assert interval_0[FitBitColumns.INTENSITY] == 500  # 5 * 100
    assert interval_0[FitBitColumns.WEAR_TIME] == 5
    assert interval_0[FitBitColumns.DAY] == 1
    assert interval_0[FitBitColumns.HOUR] == 10

    # Second interval: group 20 (minutes 100-104)
    interval_20 = result[result[FitBitColumns.INTERVAL_GROUP] == 20].iloc[0]
    assert interval_20[FitBitColumns.INTENSITY] == 1000  # 5 * 200
    assert interval_20[FitBitColumns.WEAR_TIME] == 5
    assert interval_20[FitBitColumns.DAY] == 2
    assert interval_20[FitBitColumns.HOUR] == 11
