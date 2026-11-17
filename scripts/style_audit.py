"""Check report prose against AUTHOR_WRITING_STYLE.md (sections D.1 and E.3) per section.

Strips LaTeX comments, float environments, math and commands, then reports per \\section: words, sentence-length
median and 90th percentile, sentences over 40 words, we/our per 1,000 words, and counts of forbidden forms
(semicolons, e.g., em/en-dash asides, contractions, "I", questions, exclamations, elevated words).
Usage: python3 scripts/style_audit.py report/report.tex [SECTION_SUBSTRING ...]
"""
import re
import statistics
import sys

ELEVATED = r"\b(pivotal|realm|tapestry|delve|underscore[sd]?|showcase[sd]?|transformative|meticulous(ly)?|notably|moreover)\b"


def clean(tex):
    tex = re.sub(r"(?<!\\)%.*", "", tex)
    tex = re.sub(r"\\begin\{(figure\*?|table\*?|tabular)\}.*?\\end\{\1\}", " ", tex, flags=re.S)
    tex = re.sub(r"\$[^$]*\$", "X", tex)
    tex = re.sub(r"\\(cite|ref|label)\{[^}]*\}", "N", tex)
    tex = re.sub(r"\\(textbf|emph|texttt|textit)\{([^}]*)\}", r"\2", tex)
    tex = re.sub(r"\\(item|begin\{\w+\}|end\{\w+\}|fpstar|maketitle|small)", " ", tex)
    tex = re.sub(r"\\[a-zA-Z]+\*?(\{[^}]*\})?", " ", tex)
    return tex.replace("~", " ").replace("\\,", " ")


def audit(name, body):
    raw = re.sub(r"(?<!\\)%.*", "", body)
    text = clean(body)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text.replace("\n", " ")) if len(s.split()) > 2]
    lengths = [len(s.split()) for s in sentences]
    words = sum(lengths) or 1
    we = len(re.findall(r"\b(we|our|us)\b", text, re.I))
    checks = {"semicolons": text.count(";"), "e.g.": len(re.findall(r"e\.g\.", raw)),
              "dashes": len(re.findall(r"---|--(?=[a-z ])| -- ", raw)),
              "contractions": len(re.findall(r"\b\w+'(t|s|re|ve|ll|d)\b", text)) - len(re.findall(r"\w+'s\b", text)),
              "I": len(re.findall(r"\bI\b", text)), "questions": text.count("?"), "exclaim": text.count("!"),
              "elevated": len(re.findall(ELEVATED, text, re.I))}
    print(f"{name[:40]:40} words {words:5}  median {statistics.median(lengths):.0f}  p90 "
          f"{sorted(lengths)[int(.9 * (len(lengths) - 1))]}  >40w {sum(l > 40 for l in lengths)}  we/1k {1000 * we / words:4.1f}  "
          + "  ".join(f"{k} {v}" for k, v in checks.items() if v))
    for s in sentences:
        if len(s.split()) > 40:
            print("    long:", s[:110])


def main():
    tex = open(sys.argv[1]).read()
    parts = re.split(r"\\section\{([^}]*)\}", tex)
    for name, body in zip(parts[1::2], parts[2::2]):
        if len(sys.argv) < 3 or any(k.lower() in name.lower() for k in sys.argv[2:]):
            audit(name, body.split("\\begin{thebibliography}")[0])


if __name__ == "__main__":
    main()
