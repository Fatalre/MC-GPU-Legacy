import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

MATLAB = os.environ.get("MATLAB_BIN", "matlab")

REF = Path.home() / "MC-GPU-model-reference"

BASE = REF / "checkpoint_tests_v10"

BASE.mkdir(exist_ok=True)

ROOT = Path(tempfile.mkdtemp(
    prefix="external_", dir=BASE
))

print("Test directory:", ROOT, flush=True)


def command(phase, folder):

    def quote(value):
        return str(value).replace("'", "''")

    return [
        MATLAB,
        "-batch",
        "test_greenhouse_checkpoint_v10("
        f"'{quote(REF)}','{phase}','{quote(folder)}')"
    ]


def terminate(p):

    if p.poll() is None:

        os.killpg(p.pid, signal.SIGKILL)

    p.wait(timeout=30)


def wait_until(p, condition, timeout=180):

    deadline = time.monotonic() + timeout

    while True:

        if p.poll() is not None:
            raise RuntimeError(
                f"MATLAB terminated prematurely: {p.returncode}"
            )

        if condition():
            return

        if time.monotonic() >= deadline:
            raise TimeoutError("Test timeout")

        time.sleep(0.01)


def run(phase, folder):

    log = ROOT / f"{phase}.log"

    with log.open("w") as f:

        subprocess.run(
            command(phase, folder),
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
            timeout=300
        )

    print(log.read_text(), flush=True)


# Test operating-system lock contention.

lock_folder = ROOT / "lock"

lock_folder.mkdir()

with (ROOT / "hold.log").open("w") as log:

    p = subprocess.Popen(
        command("hold", lock_folder),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    try:

        wait_until(
            p,
            lambda: (lock_folder / "ready").exists()
        )

        run("probe", lock_folder)

    finally:

        terminate(p)

run("unlocked", lock_folder)


# Test real process interruption and recovery.

crash_folder = ROOT / "crash"

crash_folder.mkdir()

with (ROOT / "start.log").open("w") as log:

    p = subprocess.Popen(
        command("start", crash_folder),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    try:

        wait_until(
            p,
            lambda: len(
                list(crash_folder.glob("block_*.mat"))
            ) >= 1
        )

        print(
            "Simulating external SIGKILL",
            flush=True
        )

        terminate(p)

    finally:

        terminate(p)

persisted = len(
    list(crash_folder.glob("block_*.mat"))
)

assert p.returncode == -signal.SIGKILL
assert 1 <= persisted < 4

print("Process exit code:", p.returncode)
print("Persisted blocks:", persisted, flush=True)

run("resume", crash_folder)

print(
    "\nALL EXTERNAL GREENHOUSE CHECKPOINT TESTS PASSED",
    flush=True
)
