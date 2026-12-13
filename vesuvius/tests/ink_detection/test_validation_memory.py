"""Witnesses for ``train.release_accelerator_memory``, called after every validation pass.

What they protect: on a GPU the helper empties the allocator's cache after Python's collector ran, and logs the
device's free and total memory with what this process allocated and reserved, so an out-of-memory error after a
validation pass can be told apart from memory another process holds (fine-tunes with EMA weights died at step 751
on the 12 GB RX 7700 XT). On a CPU it releases and logs nothing. It reads memory counters only, so no value a
training computes can change.
"""

from __future__ import annotations

import torch

import vesuvius.ink_detection.training.train as train_module


def test_on_a_cpu_nothing_is_released_or_logged(monkeypatch):
    """A CPU run has no accelerator cache: the helper must not touch torch.cuda (absent on a CPU build)."""
    collected: list[bool] = []
    monkeypatch.setattr(train_module.gc, "collect", lambda: collected.append(True) or 0)

    def no_cuda(*args, **kwargs):
        raise AssertionError("torch.cuda must not be called on a CPU device")

    monkeypatch.setattr(train_module.torch.cuda, "empty_cache", no_cuda)
    logged: list[str] = []

    train_module.release_accelerator_memory(torch.device("cpu"), logged.append, "after validation at step 5")

    assert collected == [True]
    assert logged == []


def test_on_a_gpu_the_cache_is_emptied_after_collecting_and_the_memory_is_logged(monkeypatch):
    """The collector runs before the cache is emptied (a tensor held by a reference cycle is freed first), and the
    line logged names when, the free and total device memory and this process's allocated and reserved memory."""
    calls: list[str] = []
    gib = 1024**3
    monkeypatch.setattr(train_module.gc, "collect", lambda: calls.append("collect") or 0)
    monkeypatch.setattr(train_module.torch.cuda, "empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(train_module.torch.cuda, "mem_get_info", lambda device: (2 * gib, 12 * gib))
    monkeypatch.setattr(train_module.torch.cuda, "memory_allocated", lambda device: 4 * gib)
    monkeypatch.setattr(train_module.torch.cuda, "memory_reserved", lambda device: 5 * gib)
    logged: list[str] = []

    train_module.release_accelerator_memory(torch.device("cuda", 0), logged.append, "after validation at step 750")

    assert calls == ["collect", "empty_cache"]
    assert logged == [
        "gpu memory after validation at step 750: 2.00 of 12.00 GiB free, 4.00 GiB allocated and "
        "5.00 GiB reserved by this process"
    ]
