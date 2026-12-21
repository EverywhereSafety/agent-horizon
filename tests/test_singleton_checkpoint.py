from socket import socket

import pytest

from long_horizon_rl.adapters.singleton_checkpoint_v1 import initialize_singleton_group

dist = pytest.importorskip("torch.distributed")


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is unavailable")
def test_singleton_checkpoint_worker_can_start_with_an_occupied_master_port(
    monkeypatch,
):
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    with socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        monkeypatch.setenv("MASTER_PORT", str(listener.getsockname()[1]))
        try:
            initialize_singleton_group()
            assert dist.get_world_size() == 1
            initialize_singleton_group()
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def test_multi_rank_checkpoint_group_keeps_native_rendezvous(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    initialize_singleton_group()
    assert not dist.is_initialized()
