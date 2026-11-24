"""Count accessibility structures in a PDF without third-party tools (stdlib only; a check, not a validator).

Decompresses every Flate stream (including object streams), then reports whether the document has a structure tree,
MarkInfo/Marked, a document language and title, PDF/UA identification, and how many Figure (with /Alt), Table, TH,
Formula and heading structure elements it carries.
  python3 scripts/pdf_tag_check.py report/report.pdf"""
import re
import sys
import zlib


def text(path):
    raw = open(path, "rb").read()
    parts = [raw]
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            parts.append(zlib.decompress(m.group(1)))
        except zlib.error:
            pass
    return b"\n".join(parts)


def main(path):
    t = text(path)
    count = lambda pattern: len(re.findall(pattern, t))
    report = {
        "StructTreeRoot": count(rb"/StructTreeRoot"),
        "Marked true": count(rb"/Marked\s+true"),
        "Lang": [x.decode(errors="replace") for x in sorted(set(re.findall(rb"/Lang\s*\(([^)]*)\)", t)))],
        "DisplayDocTitle": count(rb"/DisplayDocTitle\s+true"),
        "pdfuaid": count(rb"pdfuaid:part"),
        "Figure elements": count(rb"/S\s*/Figure"),
        "Alt texts": count(rb"/Alt\s*[(<]"),
        "Table elements": count(rb"/S\s*/Table"),
        "TH elements": count(rb"/S\s*/TH"),
        "Formula elements": count(rb"/S\s*/Formula"),
        "Headings (H1-H6/H)": count(rb"/S\s*/H[1-6]?\b"),
        "L (list) elements": count(rb"/S\s*/L\b"),
    }
    for k, v in report.items():
        print(f"{k}: {v}")
    assert report["StructTreeRoot"] > 0, "not tagged"


if __name__ == "__main__":
    main(sys.argv[1])
