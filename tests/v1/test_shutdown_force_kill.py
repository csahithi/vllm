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
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Event()
    proc = ctx.Process(target=_ignore_sigterm, args=(ready,))
    proc.start()
    assert ready.wait(30)
    shutdown([proc], timeout=0.1)
    assert proc.exitcode == -signal.SIGKILL
