from scripts.experiments.training.run_tuning import _remaining_trial_budget


def test_remaining_trial_budget_fills_only_missing_trials() -> None:
    assert _remaining_trial_budget(requested_n_trials=20, existing_trial_count=15) == 5


def test_remaining_trial_budget_stops_at_zero_once_target_is_reached() -> None:
    assert _remaining_trial_budget(requested_n_trials=20, existing_trial_count=20) == 0
    assert _remaining_trial_budget(requested_n_trials=20, existing_trial_count=23) == 0
