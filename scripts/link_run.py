"""Create D:/auffusion-apg-data/runs/<name> and a junction runs/<name> to it (drive C is nearly full)."""
import subprocess, sys
from pathlib import Path
ROOT, D = Path(__file__).resolve().parents[1], Path("D:/auffusion-apg-data/runs")
for n in sys.argv[1:]:
    a, b = ROOT / "runs" / n, D / n
    if a.exists():
        print("exists, skipped:", n); continue
    b.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(a), str(b)], check=True, stdout=subprocess.DEVNULL)
    print("linked:", n)
