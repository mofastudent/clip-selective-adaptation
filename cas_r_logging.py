"""Keep output and tracebacks for workers launched without console handles."""
from pathlib import Path
import sys


def keep_worker_logs():
    directory = Path(__file__).resolve().parent / "logs"
    for stream, suffix in (("stdout", "out"), ("stderr", "err")):
        if getattr(sys, stream) is None:
            directory.mkdir(exist_ok=True)
            path = directory / ("cas_r_worker." + suffix + ".log")
            setattr(sys, stream, path.open("a", encoding="utf-8", buffering=1))
