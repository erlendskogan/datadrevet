"""Count body words of a report: excludes title block, captions, tables, figures, maths and appendices.
Usage: python3 wordcount.py evidence_brief  -> writes wordcount.txt"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
name = sys.argv[1] if len(sys.argv) > 1 else "evidence_brief"
s = (HERE / f"{name}.tex").read_text()
s = re.sub(r"(?<!\\)%.*", "", s)
s = s.split(r"\maketitle", 1)[1] if r"\maketitle" in s else s.split(r"\begin{document}", 1)[1]
s = s.split(r"\end{document}", 1)[0]          # appendix prose counts too
for env in ("figure", "table", "tabular", "tabularx", "xltabular", "equation", "align"):
    s = re.sub(rf"\\begin\{{{env}\*?\}}.*?\\end\{{{env}\*?\}}", " ", s, flags=re.S)
s = re.sub(r"\$[^$]*\$", " X ", s)
s = re.sub(r"\\(label|ref|cite|includegraphics|input|tabinput|texttt)(\[[^]]*\])?\{[^}]*\}", " X ", s)
s = re.sub(r"\\[a-zA-Z]+\*?", " ", s)
s = re.sub(r"[{}\[\]~\\&]", " ", s)
n = len([w for w in s.split() if re.search(r"[A-Za-z0-9]", w)])
# the per-episode analyses inside the Part 4 table are essay text, so they count as well
ep = HERE / "tables" / "episodes.tex"
if name == "evidence_brief" and ep.exists():
    ana = " ".join(re.findall(r"Analysis\.\}\s*(.*?)\}\s*\\\\", ep.read_text()))
    n_ana = len([w for w in ana.split() if re.search(r"[A-Za-z0-9]", w)])
    print("episode analyses:", n_ana)
    n += n_ana
(HERE / "wordcount.txt").write_text(f"{n:,}")
print(name, n)
