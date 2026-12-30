"""Local demo page: demo/index.html + demo/audio. Prompts are taken at fixed quantiles of the PQ change, not hand-picked."""
import html, json, sys
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
R = Path(__file__).resolve().parents[1]; O = R / "demo"; (O / "audio").mkdir(parents=True, exist_ok=True)
SETS = [("AudioLDM 2", ["I1_aldm2_confirm2"], "confirm96b", "win0.25-1_cfg_w14", "cfg_w14",
         [("cfg_w3.5", "CFG 3.5 (default)"), ("cfg_w7", "CFG 7"), ("cfg_w14", "CFG 14"), ("win0.25-1_cfg_w14", "CFG 14, first 25% of steps off")]),
        ("Auffusion", ["F1_auf_confirm", "H1_auf_window"], "confirm96", "win0.25-1_cfg_w15", "cfg_w15",
         [("cfg_w5", "CFG 5"), ("cfg_w8", "CFG 8"), ("cfg_w15", "CFG 15"), ("win0.25-1_cfg_w15", "CFG 15, first 25% of steps off")])]
body = []
for model, runs, pf, a, b, conds in SETS:
    d = pd.concat([pd.read_csv(R / "results" / r / "clip_metrics.csv").assign(run=r) for r in runs])
    text = {p["id"]: p["text"] for p in json.load(open(R / f"prompts/{pf}.json", encoding="utf-8"))}
    m = d.groupby(["cond", "prompt_id"]).pq_norm.mean(); diff = (m[a] - m[b]).sort_values()
    ids = [diff.index[round(q * (len(diff) - 1))] for q in (.1, .3, .5, .7, .9)]
    d = d[d.seed == 42].set_index(["cond", "prompt_id"])
    body.append(f"<h2>{model}</h2><table><thead><tr><th>Prompt</th>" + "".join(f"<th>{n}</th>" for _, n in conds) + "</tr></thead><tbody>")
    for q, p in zip((10, 30, 50, 70, 90), ids):
        cells = []
        for c, n in conds:
            r = d.loc[(c, p)]; fn = f"{model.replace(' ', '')}_{p}_{c}.wav"
            x, sr = sf.read(R / "runs" / r.run / "wav" / f"{p}__s42__{c}.wav"); y = x * 10 ** (r.gain_db / 20)
            y = y * min(1, .99 / np.abs(y).max()); sf.write(O / "audio" / fn, y, sr, subtype="PCM_16")
            cells.append(f'<td data-label="{html.escape(n)}"><audio controls preload="none" src="audio/{fn}"></audio><small>PQ {r.pq_norm:.2f}, CLAP {r.clap:.2f}</small></td>')
        body.append(f"<tr><th scope=row>{html.escape(text[p])}<small>{q}th percentile, mean PQ change {diff[p]:+.2f}</small></th>{''.join(cells)}</tr>")
    body.append("</tbody></table>")
(O / "index.html").write_text(f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>When to apply guidance in text-to-audio diffusion</title><style>
body{{font:16px/1.6 system-ui,sans-serif;max-width:1180px;margin:40px auto;padding:0 20px;color:#1b1f24;background:#fff}}h1{{font-size:28px;line-height:1.25}}h2{{margin-top:44px}}p{{max-width:75ch}}
table{{border-collapse:collapse;width:100%}}th,td{{border-top:1px solid #d5dae0;padding:12px 10px;text-align:left;vertical-align:top;font-weight:400}}thead th{{font-weight:600;font-size:14px}}tbody th{{width:25%}}audio{{width:190px;height:36px;display:block}}small{{display:block;color:#59636e;margin-top:4px}}
@media(max-width:1000px){{thead{{display:none}}tr,th,td{{display:block;width:auto!important}}td{{border:0;padding:6px 10px}}td:before{{content:attr(data-label);font-size:14px;font-weight:600}}audio{{width:100%}}}}</style>
<h1>When to apply guidance in text-to-audio diffusion</h1>
<p>Each row uses the same prompt and the same starting noise. The last column turns classifier-free guidance off for the first quarter of the sampling steps. In AudioLDM 2 this raised the automatic quality score (PQ) on 96 new prompts. In Auffusion no gain was confirmed.</p>
<p>The examples were not chosen by ear. For each model, the 96 prompts were sorted by the change in PQ between the last two columns, averaged over two seeds, and the prompts at the 10th, 30th, 50th, 70th and 90th percentiles are shown, including cases that became worse. Clips are seed 42, matched to −23 LUFS and lowered further only where they would clip. The scores under each clip are for that clip.</p>
{''.join(body)}</html>""", encoding="utf-8")
print(len(list((O / "audio").glob("*.wav"))), "clips"); 
