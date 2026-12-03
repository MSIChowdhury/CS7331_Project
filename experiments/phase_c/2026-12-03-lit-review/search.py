"""Run the fixed PROTOCOL.md queries on OpenAlex and arXiv; write records.json (deduplicated) and search_log.json.
  python experiments/phase_c/2026-12-03-lit-review/search.py"""
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).parent
QUERIES = {
    "S1": "anytime lidar object detection deadline",
    "S2": "adaptive lidar 3d object detection latency accuracy trade-off runtime",
    "S3": "reinforcement learning runtime configuration object detection latency",
    "S4": "adaptive video object detection approximation runtime configuration",
    "S5": "point cloud downsampling adaptive inference latency 3d detection",
    "S6": "dynamic inference autonomous driving perception deadline scheduling",
    "S7": "contextual bandit configuration adaptation video analytics",
    "S8": "real-time perception learning to choose configuration streaming accuracy",
    "S9": "temporal redundancy lidar detection skip computation previous frame",
    "S10": "quantization runtime adaptation 3d object detection gpu",
    "S11": "kernel-based Q-learning instance-based controller system configuration",
    "S12": "energy-efficient adaptive 3d object detection autonomous vehicles",
}
UA = {"User-Agent": "lit-review-script/1.0"}


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:  # rate limits / transient errors
            time.sleep(3 * (attempt + 1)); err = e
    raise err


def norm(t):
    return re.sub(r"[^a-z0-9]", "", t.lower())[:90]


def openalex(q):
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(
        {"search": q, "per-page": 50, "filter": "from_publication_date:2016-01-01"})
    out = []
    for w in json.loads(get(url))["results"]:
        inv = w.get("abstract_inverted_index") or {}
        words = sorted(((i, k) for k, v in inv.items() for i in v))
        out.append({"title": w.get("title") or "", "year": w.get("publication_year"), "doi": w.get("doi"),
                    "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"),
                    "authors": [a["author"]["display_name"] for a in w.get("authorships", [])][:6],
                    "abstract": " ".join(k for _, k in words), "source": "openalex", "id": w["id"]})
    return out


def arxiv(q):
    terms = " AND ".join(f"all:{t}" for t in q.split() if len(t) > 2)
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": terms, "max_results": 50, "sortBy": "relevance"})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(get(url)).findall("a:entry", ns):
        out.append({"title": " ".join(e.find("a:title", ns).text.split()), "year": int(e.find("a:published", ns).text[:4]),
                    "doi": None, "venue": "arXiv", "authors": [a.find("a:name", ns).text for a in e.findall("a:author", ns)][:6],
                    "abstract": " ".join(e.find("a:summary", ns).text.split()), "source": "arxiv",
                    "id": e.find("a:id", ns).text})
    time.sleep(3)  # arXiv API etiquette
    return out


def main():
    records, log = {}, {}
    for sid, q in QUERIES.items():
        hits = []
        for name, fn in (("openalex", openalex), ("arxiv", arxiv)):
            try:
                got = [r for r in fn(q) if (r["year"] or 0) >= 2016]
            except Exception as e:
                got = []; log[f"{sid}-{name}-error"] = repr(e)
            log[f"{sid}-{name}"] = len(got)
            hits += got
        for r in hits:
            key = norm(r["title"])
            if key in records:
                records[key]["queries"] = sorted(set(records[key]["queries"]) | {sid})
                if r["source"] == "openalex" and not records[key].get("doi"):
                    records[key].update(doi=r["doi"], venue=r["venue"])
            else:
                records[key] = {**r, "queries": [sid]}
        print(sid, {k: v for k, v in log.items() if k.startswith(sid + "-")}, "unique so far", len(records), flush=True)
    log["identified"] = sum(v for k, v in log.items() if isinstance(v, int))
    log["unique"] = len(records)
    (HERE / "records.json").write_text(json.dumps(list(records.values()), indent=1) + "\n")
    (HERE / "search_log.json").write_text(json.dumps(log, indent=1) + "\n")


if __name__ == "__main__":
    main()
