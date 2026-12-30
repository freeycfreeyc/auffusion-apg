"""Run the jobs in queue.json one after another. The file is re-read after every job, so jobs can be appended.

State is kept in logs/queue_state.json; a finished job is never run again. A failed job is retried once, then skipped.
"""
import json, os, subprocess, sys, time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "logs"; L.mkdir(exist_ok=True)
ST = L / "queue_state.json"
state = json.loads(ST.read_text()) if ST.exists() else {}
idle = 0


def say(m):
    with open(L / "queue.log", "a", encoding="utf-8") as f:
        f.write(f"{datetime.now():%m-%d %H:%M:%S} {m}\n")


say(f"RUNNER START pid {os.getpid()}")
while idle < 6 * 60 * 24 * 7:  # stay up for a week waiting for new jobs
    jobs = json.loads((ROOT / "queue.json").read_text(encoding="utf-8"))
    job = next((j for j in jobs if j["name"] not in state), None)
    if job is None:
        if idle == 0:
            say("QUEUE EMPTY")
        idle += 1; time.sleep(10); continue
    idle = 0
    need = [d for d in job.get("needs", []) if state.get(d) != "ok"]
    if need:
        state[job["name"]] = "blocked"; say(f"BLOCKED {job['name']} needs {need}")
    else:
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONWARNINGS": "ignore"}
        for k in (1, 2):
            say(f"START {job['name']} try {k}"); t = time.time()
            with open(L / f"{job['name']}.log", "a", encoding="utf-8") as f:
                rc = subprocess.run(job["cmd"], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
            say(f"{'OK' if rc == 0 else 'FAIL rc=' + str(rc)} {job['name']} {(time.time() - t) / 60:.1f} min")
            if rc == 0:
                break
        state[job["name"]] = "ok" if rc == 0 else "fail"
    ST.write_text(json.dumps(state, indent=1))
