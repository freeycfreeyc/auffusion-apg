"""Instrumental MusicCaps captions -> prompts/music_dev8.json, music96.json, music96b.json (disjoint; experiment K).

Captions that mention voices, or that describe a poor or noisy recording, are dropped: the first need lyrics, and the
second ask the model for low quality. MusicCaps (google/MusicCaps) is CC BY-SA 4.0.
"""
import csv, json, random, re
from pathlib import Path
R = Path(__file__).resolve().parents[1]
VOICE = r"vocal|voice|sing|sung|rap\b|rapp|choir|choral|chorus|chant|lyric|spoken|speak|speech|talk|narrat|\bmale|female|\bm[ae]n\b|wom[ae]n|child|kids|crowd|humm|scat|yodel|acapella|a cappella"
QUAL = r"quality|nois|hiss|mono\b|amateur|recording|recorded|lo-?fi|distort|crackl|static|muffl|unmixed|youtube|tutorial|video"
W = lambda s: set(re.findall(r"[a-z]+", s.lower())) - {"a", "an", "the", "and", "of", "in", "on", "is", "are", "as", "with", "by", "it", "this", "that", "to", "song", "music", "there"}
pool, used, rows = [], [], list(csv.DictReader(open(R / "data/musiccaps/musiccaps-public.csv", encoding="utf-8")))
for r in rows:
    t = " ".join(r["caption"].split()); a = t + " " + r["aspect_list"].replace("no voice", "").replace("no vocals", "")
    if re.search(VOICE, a, re.I) or re.search(QUAL, a, re.I) or not 8 <= len(t.split()) <= 60:
        continue
    w = W(t)
    if any(len(w & u) / len(w | u) >= .5 for u in used):
        continue
    used.append(w); pool.append((r["ytid"], t))
s = random.Random(20261230).sample(pool, 200)
for name, pre, part in (("music_dev8", "MD", s[:8]), ("music96", "K", s[8:104]), ("music96b", "L", s[104:200])):
    o = [dict(id=f"{pre}{i:02d}", type="musiccaps", text=t, source=f"musiccaps:{y}") for i, (y, t) in enumerate(part, 1)]
    json.dump(o, open(R / f"prompts/{name}.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False); print(name, len(o), [x["text"][:110] for x in o[:4]])
print(len(rows), len(pool))
