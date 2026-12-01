"""Approximate A0 layout preview of poster_minimal.tex (the 3x3 grid), as one HTML page.

    python submisisons/poster/build_layout_preview.py  ->  submisisons/poster/layout_preview.html

Parses the tikzposter source (rows of \\column, \\block{title}{body}, \\fig, \\bad, \\good) and draws it at
A0 portrait proportions with type scaled to 25 pt on 841 mm. A red line marks the bottom of
the sheet: a column that runs past it probably overflows in the compiled poster too. Fonts and
line breaks differ from LaTeX, so treat fit within a few percent as uncertain.
"""

import importlib.util
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bp", HERE.parent / "preview/build_preview.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def group(s, i):
    """The {...} group starting at s[i] == '{': (content, index after it)."""
    assert s[i] == "{", s[i:i + 30]
    depth = 0
    for j in range(i, len(s)):
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
    raise ValueError("unbalanced")


def body_html(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\vspace\{[^}]*\}|\\hfill|\\centering|\\noindent", "", t)
    t = re.sub(r"\\verdict\{([^{}]*)\}", r'<p class="verdict">\1</p>', t)
    t = re.sub(r"\\fig\{[^}]*\}\{([^}]*)\}", lambda m: "\n\n" + bp.img(m.group(1)) + "\n\n", t)
    for macro, cls, icon in [("bad", "bad", "👎"), ("good", "good", "👍"), ("plain", "plain", "›")]:
        t = re.sub(r"\\" + macro + r"\{((?:[^{}]|\{[^{}]*\})*)\}",
                   lambda m, c=cls, i=icon: f'\n\n<p class="{c}"><span class="ic">{i}</span>{bp.inline(m.group(1), {})}</p>\n\n', t)
    t = re.sub(r"\\takeaway\{((?:[^{}]|\{[^{}]*\})*)\}", lambda m: f'\n\n<p class="take">{bp.inline(m.group(1), {})}</p>\n\n', t)
    t = re.sub(r"\\question\{((?:[^{}]|\{[^{}]*\})*)\}", lambda m: f'\n\n<p class="q">{bp.inline(m.group(1), {})}</p>\n\n', t)
    t = re.sub(r"\{\\Large\\color\{parsablue\}(.*?)\}\s*\n", lambda m: "\n\n" + "".join(
        f'<p class="hyp">{bp.inline(x.strip(), {})}</p>' for x in m.group(1).split(r"\par") if x.strip()) + "\n\n", t, flags=re.S)
    t = re.sub(r"\{\\large\s*(\\begin\{tabular\}.*?\\end\{tabular\})\}", r"\1", t, flags=re.S)
    t = re.sub(r"\\(?:top|mid|bottom)rule", "", t)
    t = re.sub(r"\\\[(.*?)\\\]", lambda m: f'<div class="eq">{bp.math(m.group(1).strip())}</div>', t, flags=re.S)
    t = re.sub(r"\\includegraphics(?:\[[^]]*\])?\{([^}]*)\}", lambda m: bp.img(m.group(1)), t)

    def tab(m):
        return '<div class="scroll">' + bp.tabular(m.group(1), {}) + "</div>"

    t = re.sub(r"\\begin\{tabular\}\{(?:[^{}]|\{[^{}]*\})*\}(.*?)\\end\{tabular\}", tab, t, flags=re.S)
    t = re.sub(r"\\begin\{itemize\}(.*?)\\end\{itemize\}",
               lambda m: "<ul>" + "".join(f"<li>{bp.inline(i.strip(), {})}</li>"
                                          for i in re.split(r"\\item\b", m.group(1)) if i.strip()) + "</ul>",
               t, flags=re.S)
    t = re.sub(r"\\begin\{minipage\}(?:\[[^]]*\])?\{([0-9.]+)\\linewidth\}(.*?)\\end\{minipage\}",
               lambda m: f'<div class="mp" style="flex:0 0 {float(m.group(1)) * 100:.0f}%">'
                         + body_html(m.group(2)).replace("\n", " ") + "</div>",
               t, flags=re.S)
    t = re.sub(r'((?:<div class="mp".*?</div>\s*){2,})', r'<div class="mprow">\1</div>', t, flags=re.S)
    paras = [c.strip() for c in re.split(r"\n\s*\n", t) if c.strip()]
    return "".join(bp.inline(c, {}) if c.startswith("<") else f"<p>{bp.inline(c, {})}</p>" for c in paras)


def keynums(t):
    out, i = [], 0
    while (i := t.find(r"\keynum{", i)) != -1:
        a, i = group(t, i + len(r"\keynum"))
        b, i = group(t, i)
        out.append(f'<div class="key"><b>{bp.inline(a, {})}</b><span>{bp.inline(b, {})}</span></div>')
    return "".join(out)


def blocks(t):
    out, i = [], 0
    while (i := t.find(r"\block{", i)) != -1:
        title, i = group(t, i + len(r"\block"))
        body, i = group(t, i)
        out.append((title, body))
    return out


def clean(t):
    t = re.sub(r"\\fontsize\{[^}]*\}\{[^}]*\}\\selectfont|\\bfseries|\\mdseries|\\color\{[^}]*\}", "", t)
    t = t.replace(r"\quad", " ").replace(r"\textbullet", "·")
    return t.strip()


def main():
    tex = (HERE / "poster_minimal.tex").read_text()
    doc = tex.split(r"\begin{document}")[1]
    title = clean(group(tex, tex.index(r"\title{") + 6)[0])
    author_raw = group(tex, tex.index(r"\author{") + 7)[0]
    subtitle, names = [clean(x) for x in re.split(r"\\\\\[[^]]*\]", author_raw)]
    inst = clean(group(tex, tex.index(r"\institute{") + 10)[0])
    rows = []
    for row in re.findall(r"\\begin\{columns\}(.*?)\\end\{columns\}", doc, flags=re.S):
        cells = []
        for part in re.split(r"\\column\{", row)[1:]:
            cells.append("".join(f'<section class="blk"><h2>{bp.inline(tt, {})}</h2><div class="bd">{body_html(bd)}</div></section>'
                                 for tt, bd in blocks(part)))
        rows.append('<div class="row">' + "".join(f'<div class="cell">{c}</div>' for c in cells) + "</div>")
    page = f"""<title>Poster Layout A0</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=IBM+Plex+Sans:wght@400;600&display=swap">
<style>
:root {{
  /* Layout: one A0 portrait sheet drawn to scale, notes beside it; the sheet keeps print colours in both themes. */
  --page: #eef0f2; --ink: #1d2126; --muted: #5d6670; --blue: #2f5d8a; --orange: #dd8452; --tint: #eef2f6;
  --over: #c0392b; --sheet: #ffffff; --sheetink: #111111;
  --serif: "Source Serif 4", Georgia, serif; --sans: "IBM Plex Sans", system-ui, sans-serif;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --page: #15181c; --ink: #e3e6ea; --muted: #9aa3ad; color-scheme: dark }} }}
:root[data-theme="dark"] {{ --page: #15181c; --ink: #e3e6ea; --muted: #9aa3ad; color-scheme: dark }}
body {{ background: var(--page); color: var(--ink); font: 15px/1.5 var(--sans);
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); padding-block: 1.5rem 3rem; }}
.top {{ max-width: 960px; margin: 0 auto 1rem; display: grid; gap: .3rem; }}
.top h1 {{ font: 600 1.25rem/1.3 var(--sans); margin: 0; }}
.top p {{ margin: 0; color: var(--muted); max-width: 68ch; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 1rem; font-size: 13px; color: var(--muted); }}
.legend i {{ display: inline-block; width: 1.4rem; height: 0; border-top: 2px dashed var(--over); vertical-align: middle; margin-right: .4rem; }}
.frame {{ max-width: 960px; margin: 0 auto; }}
.sheet {{ container-type: inline-size; position: relative; aspect-ratio: 841 / 1189; background: #fff; color: var(--sheetink);
  box-shadow: 0 1px 3px rgba(0,0,0,.18); font: 1.05cqw/1.32 var(--sans); }}
.sheet::after {{ content: "bottom of A0 sheet"; position: absolute; left: 0; right: 0; top: 100%; border-top: 2px dashed var(--over);
  font: 600 1.1cqw var(--sans); color: var(--over); text-align: right; padding-top: .3cqw; }}
.title {{ background: #fff; color: var(--blue); text-align: center; padding: 2.6cqw 3cqw 1.2cqw; border-top: 1.2cqw solid var(--blue); }}
.title h2 {{ font: 700 4.6cqw/1.1 var(--sans); margin: 0 0 .8cqw; }}
.title p {{ margin: 0; font: 1.75cqw/1.3 var(--sans); color: #222; }}
.title p.sub {{ font: 700 2.35cqw/1.2 var(--sans); color: var(--blue); margin-bottom: 1.2cqw; }}
.title p.inst {{ font-size: 1.25cqw; color: #555; margin-top: .4cqw; }}

.keybox {{ margin: 1.7cqw 1.7cqw 0; border: .15cqw solid var(--blue); border-radius: .6cqw; padding: 1.4cqw; background: #fff; }}
.thesis {{ margin: 0 0 1.2cqw; text-align: center; font: 600 1.5cqw/1.25 var(--sans); }}
.keys {{ display: flex; gap: 1.4cqw; }}
.verdict {{ color: var(--orange); font: 600 1.2cqw/1.3 var(--sans); }}
.key {{ flex: 1; text-align: center; display: grid; gap: .6cqw; }}
.key b {{ font: 600 3.4cqw/1 var(--sans); color: var(--blue); }}
.key span {{ font-size: .9cqw; }}
.cols {{ display: flex; gap: 1.7cqw; margin: 1.7cqw 1.7cqw 0; align-items: flex-start; }}
.col {{ display: grid; gap: 1.7cqw; min-width: 0; }}
.blk {{ border: .15cqw solid var(--blue); overflow: hidden; background: #fff; }}
.blk h2 {{ background: var(--blue); color: #fff; font: 700 1.6cqw/1.2 var(--sans); margin: 0; padding: .8cqw 1.1cqw; text-align: center; }}
.bd {{ padding: 1cqw 1.1cqw; display: grid; gap: .8cqw; }}
.bd p {{ margin: 0; }}
.bd ul {{ margin: 0; padding-left: 1.6cqw; display: grid; gap: .45cqw; }}
.bd img {{ display: block; width: 100%; height: auto; }}
.bd table {{ border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }}
.bd td, .bd th {{ padding: .2cqw .5cqw; text-align: left; border-bottom: .08cqw solid #ccd3da; vertical-align: top; }}
.bd thead th {{ border-bottom: .15cqw solid #111; }}
.bd code {{ font-size: .9em; }}
.mprow {{ display: flex; gap: 2%; align-items: flex-start; }}
.mp {{ min-width: 0; display: grid; gap: .6cqw; }}
.eq {{ text-align: center; }}
.m {{ white-space: nowrap; }} sub, sup {{ font-size: .72em; line-height: 0; }}
.scroll {{ overflow-x: auto; }}
.rows {{ display: grid; gap: 1.7cqw; margin: 1.6cqw 1.9cqw 0; }}
.row {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 1.7cqw; align-items: stretch; }}
.cell {{ display: grid; min-width: 0; }}
.cell .blk {{ display: grid; grid-template-rows: auto 1fr; }}
.cell .bd {{ display: flex; flex-direction: column; gap: .7cqw; padding: 1.1cqw 1.1cqw 0; }}
.bd p.bad, .bd p.good, .bd p.plain {{ display: flex; gap: .9cqw; align-items: baseline; font-size: 1.2cqw; }}
.ic {{ flex: none; font-size: 1.4cqw; }}
.bad .ic {{ filter: hue-rotate(-30deg); }}
.plain .ic {{ color: var(--blue); font-weight: 700; }}
.bd p.take {{ margin: auto -1.1cqw 0; background: var(--blue); color: #fff; text-align: center; font: 1.45cqw/1.25 var(--sans); padding: .9cqw 1cqw; }}
.bd p.q {{ color: #c44e52; text-align: center; font-size: 1.45cqw; }}
.bd p.hyp {{ color: var(--blue); font-size: 1.35cqw; }}
.bd table {{ font-size: 1.15cqw; }}
</style>
<div class="top">
  <h1>A0 poster layout, portrait 841 × 1189 mm</h1>
  <p>Drawn from <code>submisisons/poster/poster_minimal.tex</code> at true proportions, with type scaled to 25 pt. Line breaks differ from LaTeX, so a column within a few percent of the red line may still fit or overflow when compiled.</p>
  <div class="legend"><span><i></i>Bottom of the A0 sheet</span></div>
</div>
<div class="frame"><div class="sheet">
  <div class="title"><h2>{bp.inline(title, {})}</h2><p class="sub">{bp.inline(subtitle, {})}</p><p>{bp.inline(names, {})}</p><p class="inst">{bp.inline(inst, {})}</p></div>
  <div class="rows">{''.join(rows)}</div>
</div></div>
"""
    out = HERE / "layout_preview.html"
    out.write_text(page)
    print(f"wrote {out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
