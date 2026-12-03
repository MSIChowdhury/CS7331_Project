"""Verify key records against Crossref (DOI) or the arXiv API (arXiv id). Writes verified.json."""
import json, urllib.request, xml.etree.ElementTree as ET
from pathlib import Path
UA = {"User-Agent": "lit-review-script/1.0"}
def get(u):
    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60) as r: return r.read()
DOIS = {"agile3d": "10.1145/3711875.3729147", "adapt3d": "10.1109/comsnets63942.2025.10885676", "chanakya": "10.52202/075280-2429",
        "litereconfig": "10.1145/3492321.3519577", "approxdet": "10.1145/3384419.3431159", "smartadapt": "10.1109/cvpr52688.2022.00256",
        "valo_tcad": "10.1109/tcad.2024.3443774", "anytimelidar": "10.1109/rtcsa55878.2022.00010", "ada3d": "10.1109/iccv51070.2023.01625",
        "flexiq": "10.1145/3767295.3769351", "adaptive_scanning": "10.1609/aaai.v39i3.32324", "roma": "10.1109/wacv56688.2023.00634"}
ARXIV = {"mural": "2607.08391", "adascale": "1902.02910", "spnets": "2002.02815", "adaptive_scanning_arxiv": "2508.01562"}
out = {}
for k, d in DOIS.items():
    try:
        m = json.loads(get(f"https://api.crossref.org/works/{d}"))["message"]
        out[k] = {"doi": d, "title": m["title"][0], "venue": (m.get("container-title") or [""])[0],
                  "year": m.get("issued", {}).get("date-parts", [[None]])[0][0],
                  "authors": [f'{a.get("given","")} {a.get("family","")}'.strip() for a in m.get("author", [])][:8], "ok": True}
    except Exception as e:
        out[k] = {"doi": d, "ok": False, "error": repr(e)}
ns = {"a": "http://www.w3.org/2005/Atom"}
for k, i in ARXIV.items():
    e = ET.fromstring(get(f"https://export.arxiv.org/api/query?id_list={i}")).find("a:entry", ns)
    out[k] = {"arxiv": i, "title": " ".join(e.find("a:title", ns).text.split()), "year": e.find("a:published", ns).text[:4],
              "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)][:8], "ok": True}
Path("verified.json").write_text(json.dumps(out, indent=1) + "\n")
for k, v in out.items(): print(k, "OK " if v["ok"] else "FAIL", v.get("year"), "|", v.get("title", v.get("error"))[:90], "|", v.get("venue", "arXiv")[:60], "|", ", ".join(v.get("authors", [])[:3]))
