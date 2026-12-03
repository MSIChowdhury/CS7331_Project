"""Supplementary search (logged in PROTOCOL deviations): forward citations of seed includes + targeted queries."""
import json, urllib.parse, urllib.request, time
from pathlib import Path
HERE = Path(__file__).parent
UA = {"User-Agent": "lit-review-script/1.0"}
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r: return json.loads(r.read())
def rec(w, tag):
    inv = w.get("abstract_inverted_index") or {}
    return {"title": w.get("title") or "", "year": w.get("publication_year"), "doi": w.get("doi"),
            "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
            "authors": [a["author"]["display_name"] for a in w.get("authorships", [])][:6],
            "abstract": " ".join(k for _, k in sorted((i, k) for k, v in inv.items() for i in v)), "queries": [tag]}
SEEDS = {"agile3d": "10.1145/3711875.3729147", "valo": "10.1109/tcad.2024.3443774", "anytimelidar": "10.1109/rtcsa55878.2022.00010",
         "chanakya": "10.52202/075280-2429", "litereconfig": "10.1145/3492321.3519577", "approxdet": "10.1145/3384419.3431159"}
TARGETED = {"T1": "AdaScale adaptive scaling real-time video object detection",
            "T2": "runtime precision switching object detection latency accuracy",
            "T3": "reinforcement learning lidar 3d detection configuration selection embedded",
            "T4": "quantized model runtime adaptation latency budget detection controller",
            "T5": "Q-learning dnn inference configuration adaptation edge"}
out, log = {}, {}
for name, doi in SEEDS.items():
    w = get(f"https://api.openalex.org/works/doi:{doi}")
    log[f"{name}_cited_by_count"] = w.get("cited_by_count")
    res = get("https://api.openalex.org/works?" + urllib.parse.urlencode({"filter": f"cites:{w['id'].split('/')[-1]}", "per-page": 100}))["results"]
    log[f"{name}_citers_returned"] = len(res)
    for x in res: out.setdefault(x["title"], rec(x, f"cites:{name}"))["queries"] = sorted(set(out.get(x["title"], {}).get("queries", [])) | {f"cites:{name}"})
    time.sleep(1)
for tid, q in TARGETED.items():
    res = get("https://api.openalex.org/works?" + urllib.parse.urlencode({"search": q, "per-page": 30, "filter": "from_publication_date:2016-01-01"}))["results"]
    log[tid] = len(res)
    for x in res: out.setdefault(x["title"], rec(x, tid))
(HERE / "supplementary.json").write_text(json.dumps(list(out.values()), indent=1) + "\n")
(HERE / "supplementary_log.json").write_text(json.dumps(log, indent=1) + "\n")
print(json.dumps(log)); print(len(out))
for i, r in enumerate(out.values()): print(i, r["year"], r["queries"][:2], "|", r["title"][:120])
