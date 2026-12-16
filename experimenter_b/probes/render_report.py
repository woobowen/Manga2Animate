"""Render a Markdown report to a linked HTML page and a PDF (headless Chromium).

  python -m probes.render_report records/R07_实验B最终报告.zh-CN.md        (vision venv: needs `markdown`)

Formulas ($...$, $$...$$) are typeset by MathJax and ```mermaid blocks by Mermaid, both loaded from
cdn.jsdelivr.net at render time; Chromium waits for them before printing.  Relative image paths are
resolved against the Markdown file, so the HTML sits next to it.
"""

from __future__ import annotations

import html
import re
import os
from playwright.sync_api import sync_playwright
import sys
from pathlib import Path

import markdown

CSS = """
body { font-family: "Noto Serif CJK SC", "Noto Sans CJK SC", serif; font-size: 11pt; line-height: 1.6; color: #1b1b1b;
       max-width: 980px; margin: 24px auto; padding: 0 24px; }
h1 { font-size: 20pt; border-bottom: 2px solid #333; padding-bottom: 6px; }
h2 { font-size: 15pt; margin-top: 28px; border-bottom: 1px solid #bbb; }
h3 { font-size: 12.5pt; margin-top: 20px; }
table { border-collapse: collapse; margin: 10px 0; font-size: 9.5pt; width: 100%; }
th, td { border: 1px solid #aaa; padding: 3px 6px; vertical-align: top; }
th { background: #eef2f2; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 9pt; background: #f4f4f4; padding: 0 2px; }
pre { background: #f6f6f6; padding: 8px; overflow-x: auto; font-size: 8.5pt; line-height: 1.35; }
img { max-width: 100%; display: block; margin: 8px auto; }
blockquote { border-left: 4px solid #8aa; margin: 8px 0; padding: 2px 12px; color: #333; background: #f7fafa; }
.mermaid { text-align: center; margin: 12px 0; }
@media print { h2 { page-break-before: auto; } table, img, pre, .mermaid { page-break-inside: avoid; } }
"""

CSS += """
@page{size:A4;margin:15mm 15mm 17mm}
body{font:10pt/1.6 "Microsoft YaHei",sans-serif; color:#163544;margin:0 auto;padding:0}
h1,h2,h3{color:#103541;break-after:avoid}
h1{font-size:18pt;border-color:#00796e}
h2{font-size:14pt;border-color:#acc5c9;margin:16px 0 7px}
h3{font-size:12pt;margin:14px 0 6px}
p,li{orphans:2;widows:2;margin:5px 0}
table{font-size:8.5pt;line-height:1.45}
td,th{border-color:#cfdddd; padding:4px}
th{background:#144453;color:white}
tr:nth-child(even){background:#eff5f4}
code,pre,pre code{white-space:pre-wrap;overflow-wrap:anywhere;font:8.3pt/1.5 Consolas,monospace}
img{max-height:335px;object-fit:contain;margin:9px auto}
a{color:#096860} .mermaid svg{max-height:480px} strong{color:#005f56}
"""
PAPER = """
body{font-size:10.5pt;line-height:1.65}
h2{font-size:16pt;padding-bottom:7px;margin:5px 0 12px}
h2~h2{break-before:page}
p{margin:8px 0}
p:has(>em:only-child) {color:#435460;font-size:9.5pt;margin:6px 0 12px}
em{font-style:normal}
table{font-size:9.3pt;line-height:1.5;border-top:1.6px solid #163544;border-bottom:1.6px solid #163544}
th,td{border:0;padding:5px 6px}
th{color:#163544;border-bottom:1px solid #638291;background:white}
tr:nth-child(even){background:#f3f7f7}
img{max-height:290px}
"""
HEAD = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style>
<script>window.MathJax = {{tex: {{inlineMath: [['$','$']], displayMath: [['$$','$$']]}}, svg: {{fontCache: 'global'}}}};</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3.2.2/es5/tex-svg.js"></script>
<script src="https://cdn.jsdelivr.net/npm/mermaid@10.9.1/dist/mermaid.min.js"></script>
</head><body>
"""
TAIL = """<script>
mermaid.initialize({startOnLoad: false, theme: 'neutral'});
mermaid.run({querySelector: '.mermaid'}).then(() => { document.title = document.title + ' [ready]'; });
</script></body></html>"""


def protect_math(text):
    """Keep $...$ / $$...$$ away from the Markdown parser (underscores, asterisks)."""
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"
    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)\$", keep, text)
    return text, store


def render(md_path: Path):
    src = md_path.read_text(encoding="utf-8")
    src = re.sub(r"<!--.*?-->", "", src, flags=re.S)
    mermaids = []

    def keep_mermaid(m):
        mermaids.append(m.group(1))
        return f"@@MERMAID{len(mermaids) - 1}@@"
    src = re.sub(r"```mermaid\n(.*?)```", keep_mermaid, src, flags=re.S)
    src = re.sub(r"(?<!\n)\n(?=(?:- |1\. ))", "\n\n", src)
    src, math = protect_math(src)
    body = markdown.markdown(src, extensions=["tables", "fenced_code", "sane_lists"])
    for i, m in enumerate(math):
        body = body.replace(f"@@MATH{i}@@", html.escape(m, quote=False))
    for i, m in enumerate(mermaids):
        body = body.replace(f"<p>@@MERMAID{i}@@</p>", f'<div class="mermaid">{html.escape(m)}</div>').replace(
            f"@@MERMAID{i}@@", f'<div class="mermaid">{html.escape(m)}</div>')
    title = re.search(r"^# (.+)$", md_path.read_text(encoding="utf-8"), re.M)
    out_html = md_path.with_suffix(".html")
    out_html.write_text(HEAD.format(title=html.escape(title.group(1) if title else md_path.stem), css=CSS + (PAPER if md_path.name.startswith("R07_") else "")) + body + TAIL,
                        encoding="utf-8")
    out_pdf = md_path.with_suffix(".pdf")
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel=os.getenv("CHROME_CHANNEL","chrome"),headless=True)
        page=browser.new_page()
        if asset_dir:=os.getenv('REPORT_JS'):
            page.route("https://cdn.jsdelivr.net/**",lambda route: route.fulfill(path=str(Path(asset_dir)/route.request.url.split('/')[-1]),content_type="application/javascript"))
        page.goto(out_html.resolve().as_uri())
        page.wait_for_function("document.title.includes('[ready]')")
        # Local files are not accessible to readers of a downloaded PDF.
        page.evaluate("""async base => {
            await MathJax.startup.promise
            await document.fonts.ready
            for (const a of document.querySelectorAll('a[href]')) {
                if (!a.href.startsWith("file:")) continue
                const parts = a.href.split("/experimenter_b/")
                if (parts.length === 2) a.href = base + parts[1]
                else a.removeAttribute("href")
            }
        }""", "https://github.com/woobowen/Manga2Animate/blob/experiment/b-selection/experimenter_b/")
        assert page.locator('mjx-merror').count()==0
        assert page.evaluate("Array.from(document.images).every(i=>i.naturalWidth>0)")
        page.pdf(path=str(out_pdf),print_background=True,prefer_css_page_size=True,display_header_footer=True,
                 header_template='<span></span>',footer_template='<div style="font:9px Arial;color:#41616b;width:100%;text-align:center">MANGA2ANIMATE &nbsp; / &nbsp; B &nbsp; &nbsp; <span class="pageNumber"></span> / <span class="totalPages"></span></div>')
        browser.close()
    return out_html, out_pdf


if __name__ == "__main__":
    h, p = render(Path(sys.argv[1]).resolve())
    print(h, p, p.stat().st_size)
