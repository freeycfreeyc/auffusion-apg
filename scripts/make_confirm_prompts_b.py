"""96 AudioCaps test captions that were not used before not used in confirm96 either -> prompts/confirm96b.json (experiment I)."""
import json, random, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]
rows = [json.loads(l) for l in open(R / "third_party/Auffusion/data/test_audiocaps.raw.json", encoding="utf-8") if l.strip()]
W = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"a", "an", "the", "and", "of", "in", "on", "is", "are", "as", "with", "by", "then"}
used = [W(p["text"]) for n in ("main48", "quick", "confirm96") for p in json.load(open(R / f"prompts/{n}.json", encoding="utf-8"))]
seen, pool = set(), []
for r in rows:
    clip = Path(r["audio_path"]).stem.rsplit("_", 1)[0]; w = W(r["text"])
    if clip in seen or not w or any(len(w & u) / len(w | u) >= .6 for u in used):
        continue
    seen.add(clip); used.append(w); pool.append((clip, r["text"]))  # also drops near-duplicates within the pool
s = random.Random(20261229).sample(pool, 96)
o = [dict(id=f"J{i:02d}", type="audiocaps", text=t, source=f"audiocaps_test:{c}") for i, (c, t) in enumerate(s, 1)]
json.dump(o, open(R / "prompts/confirm96b.json", "w", encoding="utf-8"), indent=1); print(len(rows), len(pool), len(o), [x["text"] for x in o[:4]])
