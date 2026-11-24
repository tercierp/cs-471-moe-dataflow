"""Approximate A0 layout preview of poster_draft.tex, as one HTML page.

    python submisisons/poster/build_layout_preview.py  ->  submisisons/poster/layout_preview.html

Parses the tikzposter source (key numbers, \\column widths, \\block{title}{body}) and draws it at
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


def main():
    tex = (HERE / "poster_draft.tex").read_text()
    doc = tex.split(r"\begin{document}")[1]
    title = re.search(r"\\title\{(.*?)\}\n", tex).group(1)
    author = re.search(r"\\author\{(.*?)\}\n", tex).group(1).replace(r"\quad", " · ")
    inst = re.search(r"\\institute\{(.*?)\}\n", tex).group(1).replace(r"\quad", " ")
    head, cols = doc.split(r"\begin{columns}")
    top = "".join(keynums(b) for _, b in blocks(head))
    thesis = re.search(r"\{\\Large\\bfseries (.*?)\}\n", head)
    thesis = f'<p class="thesis">{bp.inline(thesis.group(1), {})}</p>' if thesis else ""
    col_html = []
    for part in re.split(r"\\column\{", cols)[1:]:
        width = float(part[:part.index("}")])
        bl = "".join(f'<section class="blk"><h2>{bp.inline(tt, {})}</h2><div class="bd">{body_html(bd)}</div></section>'
                     for tt, bd in blocks(part))
        col_html.append(f'<div class="col" style="flex:0 0 calc({width * 100:.0f}% - 1.1cqw)">{bl}</div>')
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
.sheet {{ container-type: inline-size; position: relative; aspect-ratio: 841 / 1189; background: var(--tint); color: var(--sheetink);
  box-shadow: 0 1px 3px rgba(0,0,0,.18); font: 1.05cqw/1.32 var(--serif); }}
.sheet::after {{ content: "bottom of A0 sheet"; position: absolute; left: 0; right: 0; top: 100%; border-top: 2px dashed var(--over);
  font: 600 1.1cqw var(--sans); color: var(--over); text-align: right; padding-top: .3cqw; }}
.title {{ background: var(--blue); color: #fff; text-align: center; padding: 2.2cqw 3cqw 1.8cqw; }}
.title h2 {{ font: 600 3.4cqw/1.15 var(--sans); margin: 0 0 .9cqw; }}
.title p {{ margin: 0; font-size: 1.4cqw; }}
.title p + p {{ font-size: 1.15cqw; opacity: .85; margin-top: .4cqw; }}
.keybox {{ margin: 1.7cqw 1.7cqw 0; border: .15cqw solid var(--blue); border-radius: .6cqw; padding: 1.4cqw; background: #fff; }}
.thesis {{ margin: 0 0 1.2cqw; text-align: center; font: 600 1.5cqw/1.25 var(--sans); }}
.keys {{ display: flex; gap: 1.4cqw; }}
.verdict {{ color: var(--orange); font: 600 1.2cqw/1.3 var(--sans); }}
.key {{ flex: 1; text-align: center; display: grid; gap: .6cqw; }}
.key b {{ font: 600 3.4cqw/1 var(--sans); color: var(--blue); }}
.key span {{ font-size: .9cqw; }}
.cols {{ display: flex; gap: 1.7cqw; margin: 1.7cqw 1.7cqw 0; align-items: flex-start; }}
.col {{ display: grid; gap: 1.7cqw; min-width: 0; }}
.blk {{ border: .15cqw solid var(--blue); border-radius: .6cqw; overflow: hidden; background: #fff; }}
.blk h2 {{ background: var(--blue); color: #fff; font: 600 1.45cqw/1.2 var(--sans); margin: 0; padding: .8cqw 1.1cqw; }}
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
</style>
<div class="top">
  <h1>A0 poster layout, portrait 841 × 1189 mm</h1>
  <p>Drawn from <code>submisisons/poster/poster_draft.tex</code> at true proportions, with type scaled to 25 pt. Line breaks differ from LaTeX, so a column within a few percent of the red line may still fit or overflow when compiled.</p>
  <div class="legend"><span><i></i>Bottom of the A0 sheet</span></div>
</div>
<div class="frame"><div class="sheet">
  <div class="title"><h2>{bp.inline(title, {})}</h2><p>{author}</p><p>{bp.inline(inst, {})}</p></div>
  <div class="keybox">{thesis}<div class="keys">{top}</div></div>
  <div class="cols">{''.join(col_html)}</div>
</div></div>
"""
    out = HERE / "layout_preview.html"
    out.write_text(page)
    print(f"wrote {out} ({len(page) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
