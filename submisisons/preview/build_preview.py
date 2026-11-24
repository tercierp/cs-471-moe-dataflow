"""Render final_report_draft.tex as a self-contained HTML preview (no LaTeX install needed).

    python submisisons/preview/build_preview.py   ->  submisisons/preview/report.html

Handles only the constructs the report uses; it is a reading preview, not a typesetter.
"""

import base64
import html
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "final_report_draft.tex"
FIG = HERE.parent / "figures"
OUT = HERE / "report.html"

GREEK = {r"\alpha": "α", r"\beta": "β", r"\times": "×", r"\dagger": "†", r"\cdot": "·", r"\min": "min",
         r"\textmu": "µ"}


def math(m):
    s = m
    for k, v in GREEK.items():
        s = s.replace(k, v)
    s = re.sub(r"_\\text\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"_([A-Za-z0-9])", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"\^([A-Za-z0-9])", r"<sup>\1</sup>", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace(r"\,", " ").replace("\\", "")
    return f'<span class="m">{s}</span>'


def inline(t, refs):
    t = t.replace(r"\%", "%").replace(r"\&", "&amp;").replace("~", "\u00a0")
    t = re.sub(r"\$([^$]+)\$", lambda m: math(m.group(1)), t)
    t = t.replace(r"\textmu", "µ").replace(r"\,", "\u202f").replace("---", "—").replace("--", "–")
    t = t.replace("``", "“").replace("''", "”").replace(r"\-{}", "-").replace("-{}", "-")
    for cmd, tag in (("emph", "em"), ("textit", "em"), ("textbf", "strong"), ("texttt", "code")):
        for _ in range(3):
            t = re.sub(r"\\" + cmd + r"\{([^{}]*)\}", rf"<{tag}>\1</{tag}>", t)
    t = re.sub(r"\\(?:eq)?ref\{([^}]*)\}", lambda m: f'<a href="#{m.group(1)}">{refs.get(m.group(1), "?")}</a>', t)
    t = re.sub(r"\\cite\{([^}]*)\}", lambda m: "[" + ", ".join(refs.get(k, "?") for k in m.group(1).split(",")) + "]", t)
    t = re.sub(r"\\label\{[^}]*\}", "", t)
    t = re.sub(r"\\(small|centering|hfill|large|noindent)\b", "", t)
    t = re.sub(r"\\\\", "<br>", t)
    return t


def number_labels(body):
    """Section, figure, table, equation and citation numbers, in document order."""
    refs, sec, sub, fig, tab, eq, bib = {}, 0, 0, 0, 0, 0, 0
    env = []
    for tok in re.finditer(r"\\(section|subsection|begin|end|label|bibitem)\*?\{([^}]*)\}", body):
        kind, arg = tok.groups()
        if kind == "section":
            sec, sub = sec + 1, 0
            last = str(sec)
        elif kind == "subsection":
            sub += 1
            last = f"{sec}.{sub}"
        elif kind == "begin":
            env.append(arg)
            if arg == "figure":
                fig += 1
            elif arg == "table":
                tab += 1
            elif arg == "equation":
                eq += 1
        elif kind == "end" and env:
            env.pop()
        elif kind == "bibitem":
            bib += 1
            refs[arg] = str(bib)
        elif kind == "label":
            if "figure" in env:
                refs[arg] = str(fig)
            elif "table" in env:
                refs[arg] = str(tab)
            elif "equation" in env:
                refs[arg] = f"({eq})"
            else:
                refs[arg] = last
    return refs


def img(name):
    png = FIG / (Path(name).stem + ".png")
    data = base64.b64encode(png.read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" alt="{Path(name).stem} figure">'


def tabular(block, refs):
    rows = []
    for line in block.split(r"\\"):
        line = re.sub(r"\\(toprule|midrule|bottomrule)", "", line).strip()
        if line:
            rows.append([inline(c.strip(), refs) for c in line.split("&")])
    head, *rest = rows
    out = "<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) + "</tr></thead><tbody>"
    out += "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rest)
    return out + "</tbody></table>"


def caption(block, refs, kind, n, label):
    cap = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", block)
    text = inline(cap.group(1), refs) if cap else ""
    return f'<figcaption id="{label}"><span class="tag">{kind} {n}.</span> {text}</figcaption>'


def convert(tex):
    title = re.search(r"\\title\{(.*?)\\\\", tex, re.S).group(1).strip()
    authors = re.findall(r"^\s*([A-Z][a-z]+ [A-Z][a-z]+) \\\\", tex, re.M)
    body = tex.split(r"\begin{document}")[1].split(r"\end{document}")[0]
    body = re.sub(r"(?<!\\)%.*", "", body)
    refs = number_labels(body)

    blocks = []

    def stash(h):
        blocks.append(h)
        return f"\n\nBLOCK{len(blocks) - 1}\n\n"

    # Figures and tables (with their own captions and labels).
    def figure(m):
        b = m.group(1)
        lab = re.search(r"\\label\{([^}]*)\}", b)
        lab = lab.group(1) if lab else ""
        im = re.search(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", b)
        return stash(f'<figure>{img(im.group(1))}{caption(b, refs, "Figure", refs.get(lab, "?"), lab)}</figure>')

    body = re.sub(r"\\begin\{figure\}(?:\[[^]]*\])?(.*?)\\end\{figure\}", figure, body, flags=re.S)

    def table(m):
        parts = []
        for mp in re.finditer(r"\\begin\{minipage\}.*?\\end\{minipage\}", m.group(1), re.S):
            b = mp.group(0)
            lab = re.search(r"\\label\{([^}]*)\}", b).group(1)
            tb = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", b, re.S).group(1)
            parts.append(f'<figure class="tbl">{caption(b, refs, "Table", refs[lab], lab)}'
                         f'<div class="scroll">{tabular(tb, refs)}</div></figure>')
        return stash('<div class="tables">' + "".join(parts) + "</div>")

    body = re.sub(r"\\begin\{table\}(?:\[[^]]*\])?(.*?)\\end\{table\}", table, body, flags=re.S)

    def equation(m):
        lab = re.search(r"\\label\{([^}]*)\}", m.group(1))
        lab = lab.group(1) if lab else ""
        e = re.sub(r"\\label\{[^}]*\}", "", m.group(1)).strip()
        return stash(f'<div class="eq" id="{lab}">{math(e)}<span>{refs.get(lab, "")}</span></div>')

    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", equation, body, flags=re.S)

    def itemize(m):
        items = [i.strip() for i in re.split(r"\\item\b", m.group(1)) if i.strip()]
        return stash("<ul>" + "".join(f"<li>{inline(i, refs)}</li>" for i in items) + "</ul>")

    body = re.sub(r"\\begin\{itemize\}(?:\[[^]]*\])?(.*?)\\end\{itemize\}", itemize, body, flags=re.S)

    def bibliography(m):
        items = re.findall(r"\\bibitem\{([^}]*)\}(.*?)(?=\\bibitem|$)", m.group(1), re.S)
        lis = "".join(f'<li id="{k}">{inline(v.strip(), refs)}</li>' for k, v in items)
        return stash(f'<h2 id="refs">References</h2><ol class="bib">{lis}</ol>')

    body = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}(.*?)\\end\{thebibliography\}", bibliography, body,
                  flags=re.S)

    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", body, re.S).group(1)
    body = body.replace(re.search(r"\\begin\{abstract\}.*?\\end\{abstract\}", body, re.S).group(0), "")
    body = body.replace(r"\maketitle", "")

    toc = []
    counter = [0, 0]

    def heading(m):
        kind, text = m.group(1), m.group(2)
        lab = re.search(r"\\label\{([^}]*)\}", m.group(0))
        anchor = lab.group(1) if lab else re.sub(r"\W+", "-", text.lower())
        if kind == "section":
            counter[0], counter[1] = counter[0] + 1, 0
            num = str(counter[0])
        else:
            counter[1] += 1
            num = f"{counter[0]}.{counter[1]}"
        toc.append((kind, num, inline(text, refs), anchor))
        tag = "h2" if kind == "section" else "h3"
        return stash(f'<{tag} id="{anchor}"><span class="num">{num}</span>{inline(text, refs)}</{tag}>')

    body = re.sub(r"\\(section|subsection)\{([^}]*)\}(\\label\{[^}]*\})?", heading, body)
    body = re.sub(r"\\paragraph\{([^}]*)\}", r"<strong class=\"para\">\1</strong> ", body)

    paras = []
    for chunk in re.split(r"\n\s*\n", body):
        chunk = chunk.strip()
        if not chunk:
            continue
        if re.fullmatch(r"BLOCK\d+", chunk):
            paras.append(blocks[int(chunk[5:])])
        else:
            paras.append(f"<p>{inline(chunk, refs)}</p>")
    content = "\n".join(paras)
    # Headings stashed inside a paragraph chunk.
    content = re.sub(r"BLOCK(\d+)", lambda m: blocks[int(m.group(1))], content)
    content = content.replace("<p></p>", "")
    nav = "".join(f'<li class="{k}"><a href="#{a}"><span>{n}</span>{t}</a></li>' for k, n, t, a in toc)
    return title, authors, inline(abstract.strip(), refs), nav, content


CSS = """
:root {
  /* Layout: a single reading column on a quiet page, contents rail beside it on wide screens. */
  --paper: #fbfbfa; --ink: #1d2126; --muted: #5d6670; --rule: #dde1e5; --accent: #2f5d8a; --mark: #eef2f6;
  --serif: "Source Serif 4", Georgia, "Times New Roman", serif;
  --sans: "IBM Plex Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --paper: #15181c; --ink: #e3e6ea; --muted: #9aa3ad; --rule: #2c3238; --accent: #8db7e0; --mark: #1f252b; color-scheme: dark } }
:root[data-theme="dark"] { --paper: #15181c; --ink: #e3e6ea; --muted: #9aa3ad; --rule: #2c3238; --accent: #8db7e0; --mark: #1f252b; color-scheme: dark }
body { background: var(--paper); color: var(--ink); font: 17px/1.62 var(--serif);
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 0 4rem; }
.wrap { max-width: 1120px; margin: 0 auto; display: grid; grid-template-columns: 220px minmax(0, 1fr); gap: 3rem; }
nav { position: sticky; top: env(safe-area-inset-top, 0px); align-self: start; max-height: 100vh; overflow-y: auto;
  padding-block: 2.5rem 1rem; font: 13px/1.45 var(--sans); }
nav .label { text-transform: uppercase; letter-spacing: .08em; font-size: 11px; color: var(--muted); margin: 0 0 .6rem; }
nav ol { list-style: none; margin: 0; padding: 0; display: grid; gap: .15rem; }
nav a { color: var(--ink); text-decoration: none; display: flex; gap: .5rem; padding: .15rem 0; }
nav a:hover, nav a:focus-visible { color: var(--accent); }
nav li.subsection a { padding-left: 1.1rem; color: var(--muted); }
nav span { font-variant-numeric: tabular-nums; color: var(--muted); min-width: 1.6rem; }
main { max-width: 44rem; min-width: 0; padding-block: 2.5rem 0; }
.status { font: 12px/1.4 var(--sans); color: var(--muted); border: 1px solid var(--rule); border-radius: 4px;
  padding: .55rem .75rem; margin: 0 0 2rem; background: var(--mark); }
.status strong { color: var(--ink); }
header .course { font: 600 12px/1 var(--sans); letter-spacing: .1em; text-transform: uppercase; color: var(--accent); margin: 0 0 .9rem; }
h1 { font: 600 2.05rem/1.18 var(--serif); margin: 0 0 1rem; text-wrap: balance; }
.authors { font: 15px/1.5 var(--sans); color: var(--muted); margin: 0 0 2rem; }
.abstract { border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule); padding-block: 1.2rem; margin: 0 0 2.5rem; font-size: 16px; }
.abstract h2 { font: 600 12px/1 var(--sans); letter-spacing: .1em; text-transform: uppercase; margin: 0 0 .7rem; color: var(--muted); }
.abstract p { margin: 0; }
h2 { font: 600 1.4rem/1.3 var(--sans); margin: 2.8rem 0 .9rem; text-wrap: balance; }
h3 { font: 600 1.08rem/1.35 var(--sans); margin: 2rem 0 .6rem; text-wrap: balance; }
.num { color: var(--accent); margin-right: .6rem; font-variant-numeric: tabular-nums; }
p { margin: 0 0 1rem; hyphens: auto; }
.para { font-family: var(--sans); font-size: .95em; }
em { font-style: italic; }
code { font: .86em var(--mono); background: var(--mark); padding: .05em .3em; border-radius: 3px; }
a { color: var(--accent); }
.m { font-style: normal; white-space: nowrap; }
sub, sup { font-size: .72em; line-height: 0; }
ul { margin: 0 0 1.2rem; padding-left: 1.2rem; display: grid; gap: .45rem; }
figure { margin: 1.8rem 0; }
figure img { display: block; width: 100%; height: auto; background: #fff; border-radius: 3px; padding: .5rem; box-sizing: border-box; }
figcaption { font: 14px/1.5 var(--sans); color: var(--muted); margin-top: .7rem; }
figcaption .tag { color: var(--ink); font-weight: 600; }
.tables { display: grid; grid-template-columns: repeat(auto-fit, minmax(16rem, 1fr)); gap: 1.5rem; margin: 1.8rem 0; }
.tables figure { margin: 0; min-width: 0; }
.tables figcaption { margin: 0 0 .6rem; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font: 14px/1.4 var(--sans); font-variant-numeric: tabular-nums; width: 100%; }
th, td { padding: .35rem .6rem; text-align: right; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th:first-child, td:first-child { text-align: left; }
thead th { border-bottom: 1.5px solid var(--ink); font-weight: 600; }
.eq { display: flex; justify-content: center; gap: 2rem; font-size: 1.05em; margin: 1.2rem 0; overflow-x: auto; }
.eq span { color: var(--muted); }
.bib { font-size: 15px; padding-left: 1.4rem; display: grid; gap: .5rem; }
@media (max-width: 860px) { .wrap { grid-template-columns: minmax(0, 1fr); gap: 0; } nav { display: none; } body { font-size: 16px; } h1 { font-size: 1.65rem; } }
"""


def main():
    title, authors, abstract, nav, content = convert(SRC.read_text())
    page = f"""<title>GLM-5.3-Flash Final Report</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono&family=IBM+Plex+Sans:wght@400;600&family=Source+Serif+4:ital,opsz,wght@0,8..60,400;0,8..60,600;1,8..60,400&display=swap">
<style>{CSS}</style>
<div class="wrap">
<nav aria-label="Contents"><p class="label">Contents</p><ol>{nav}</ol></nav>
<main>
<p class="status"><strong>Draft preview, 23 Nov 2026.</strong> Rendered from <code>submisisons/final_report_draft.tex</code> without LaTeX, so page breaks, float placement and exact math typesetting will differ in the compiled PDF.</p>
<header><p class="course">CS-471 · Final report</p><h1>{inline(title, {})}</h1>
<p class="authors">{" · ".join(html.escape(a) for a in authors)}</p></header>
<section class="abstract"><h2>Abstract</h2><p>{abstract}</p></section>
{content}
</main></div>
"""
    OUT.write_text(page)
    print(f"wrote {OUT} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
