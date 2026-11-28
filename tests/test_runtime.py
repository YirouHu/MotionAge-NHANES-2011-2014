from __future__ import annotations

from unittest.mock import Mock

from src.training.runtime import configure_torch_cpu_threads


def test_configure_torch_cpu_threads_skips_redundant_resets(monkeypatch):
    set_num_threads = Mock()
    set_num_interop_threads = Mock()

    monkeypatch.setattr("src.training.runtime.torch.get_num_threads", lambda: 4)
    monkeypatch.setattr("src.training.runtime.torch.get_num_interop_threads", lambda: 1)
    monkeypatch.setattr("src.training.runtime.torch.set_num_threads", set_num_threads)
    monkeypatch.setattr("src.training.runtime.torch.set_num_interop_threads", set_num_interop_threads)

    configure_torch_cpu_threads(
        {
            "training": {
                "torch_num_threads": 4,
                "torch_num_interop_threads": 1,
            }
        }
    )

    set_num_threads.assert_not_called()
    set_num_interop_threads.assert_not_called()


def test_configure_torch_cpu_threads_updates_changed_values(monkeypatch):
    set_num_threads = Mock()
    set_num_interop_threads = Mock()

    monkeypatch.setattr("src.training.runtime.torch.get_num_threads", lambda: 2)
    monkeypatch.setattr("src.training.runtime.torch.get_num_interop_threads", lambda: 1)
    monkeypatch.setattr("src.training.runtime.torch.set_num_threads", set_num_threads)
    monkeypatch.setattr("src.training.runtime.torch.set_num_interop_threads", set_num_interop_threads)

    configure_torch_cpu_threads(
        {
            "training": {
                "torch_num_threads": 4,
                "torch_num_interop_threads": 3,
            }
        }
    )

    set_num_threads.assert_called_once_with(4)
    set_num_interop_threads.assert_called_once_with(3)
