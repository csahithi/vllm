# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import multiprocessing
import signal
import time

from vllm.v1.utils import shutdown


def _ignore_sigterm(ready) -> None:
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    ready.set()
    time.sleep(60)


def test_shutdown_waits_for_force_killed_process():
    """A force-killed process must have exited, and so freed its GPU memory,
    when shutdown() returns."""
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    proc = ctx.Process(target=_ignore_sigterm, args=(ready,))
    proc.start()
    try:
        assert ready.wait(30)
        shutdown([proc], timeout=0.1)
        assert proc.exitcode == -signal.SIGKILL
    finally:
        proc.kill()
        proc.join()
