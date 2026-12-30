"""Wait until a generation run started elsewhere has all its clips; fail if it stops making progress."""
import sys, time
from pathlib import Path
d, n = Path(__file__).resolve().parents[1] / "runs" / sys.argv[1] / "wav", int(sys.argv[2])
last, t = -1, time.time()
while True:
    k = len(list(d.glob("*.wav")))
    if k >= n:
        time.sleep(20); m = d.parent / "meta.json"; (d.parent / "meta_first.json").write_bytes(m.read_bytes()); print("complete", k); break
    if k != last:
        last, t = k, time.time()
    if time.time() - t > 600:
        sys.exit(f"stalled at {k}/{n}")
    time.sleep(15)
