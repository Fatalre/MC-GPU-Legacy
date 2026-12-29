import os
import signal
import subprocess
import tempfile
import time
from pathlib import Path

matlab = os.environ.get("MATLAB_BIN", "matlab")

base = Path.cwd().parent
results = base / "results"

results.mkdir(exist_ok=True)

folder = Path(tempfile.mkdtemp(
    prefix="crash_test_",
    dir=base / "checkpoints"
))

print("Checkpoint directory:", folder, flush=True)

with open(results / "process_crash.log", "w") as log:

    p = subprocess.Popen(
        [
            matlab,
            "-batch",
            f"test_recovery_process_v10('start','{folder}')"
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True
    )

    deadline = time.monotonic() + 180

    try:
        while True:

            if p.poll() is not None:
                raise RuntimeError(
                    "MATLAB exited before crash simulation"
                )

            blocks = list(folder.glob("block_*.mat"))

            if len(blocks) >= 2:
                print("Simulating abrupt termination",
                      flush=True)
                os.killpg(p.pid, signal.SIGKILL)
                p.wait(timeout=30)
                break

            if time.monotonic() > deadline:
                raise TimeoutError("Checkpoint timeout")

            time.sleep(0.01)

    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()

blocks = list(folder.glob("block_*.mat"))

print("Exit code:", p.returncode)
print("Persisted blocks:", len(blocks))

assert 0 < len(blocks) < 49

print("\n========== RESTART MATLAB ==========")

subprocess.run(
    [
        matlab,
        "-batch",
        f"test_recovery_process_v10('resume','{folder}')"
    ],
    check=True,
    timeout=300
)

print("\nALL EXTERNAL RECOVERY TESTS PASSED")
