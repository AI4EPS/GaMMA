"""An abrupt worker exit must not leave the caller waiting for a lost result."""
import os
import subprocess
import sys
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path


def exit_worker(task):
    # Only the disposable worker exits. No memory pressure or external signals.
    print("Exiting test worker", flush=True)
    os._exit(1)


def test_worker_exit():
    # Bound the test itself if a regression leaves the association hanging.
    run = subprocess.run(
        [sys.executable, str(Path(__file__).resolve())], check=True, timeout=45, stdout=subprocess.PIPE, text=True
    )
    assert "Exiting test worker" in run.stdout


if __name__ == "__main__":
    from gamma import utils
    from test_association import PROJ, synthetic

    picks, stations, _ = synthetic()
    config = {"proj": PROJ, "xlim_km": (-30, 30), "ylim_km": (-30, 30), "zlim_km": (-1, 15), "ncpu": 2}
    utils._associate_cluster = exit_worker
    try:
        utils.association(picks, stations, config)
    except BrokenProcessPool:
        pass
    else:
        raise AssertionError("A worker died but the caller got a result")
