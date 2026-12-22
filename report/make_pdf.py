"""Convertit report/rapport.docx en PDF avec Microsoft Edge (aucun Word nécessaire)."""
import base64
import html
import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

HERE = Path(__file__).resolve().parent
EDGE = next(p for p in (Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
                        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe")) if p.exists())
CSS = """@page{size:A4;margin:2.2cm 2.3cm;@bottom-center{content:counter(page);font:9pt Calibri;color:#555}}
body{font:11pt/1.38 Calibri,sans-serif;color:#191919;margin:0}p{margin:0 0 7pt}h1{font-size:15pt;color:#1757ac;margin:13pt 0 4pt;break-after:avoid}
h2{font-size:12.5pt;color:#1757ac;margin:11pt 0 4pt;break-after:avoid}.t{font-size:20pt;line-height:1.2;font-weight:bold}
.c{font-size:9.5pt;color:#555;font-style:italic;text-align:left}.ct{break-after:avoid;margin-bottom:3pt}figure{margin:6pt 0;break-inside:avoid;text-align:center}
li{margin-bottom:3pt}ul,ol{margin:0 0 7pt;padding-left:18pt}table{border-collapse:collapse;width:100%;font-size:9.5pt;margin-bottom:10pt;break-inside:avoid}
td,th{padding:2.5pt 6pt;border-bottom:.5pt solid #ddd}th{border-bottom:1.2pt solid #1757ac;color:#191919}"""


def runs(p):
    return "".join(f"<b>{html.escape(r.text)}</b>" if r.bold else html.escape(r.text) for r in p.runs)


def main():
    doc = Document(HERE / "rapport.docx")
    out, open_list, first = [], None, True
    fig = None
    for el in doc.element.body.iterchildren():
        if el.tag == qn("w:tbl"):
            rows = []
            for i, row in enumerate(Table(el, doc).rows):
                tag = "th" if i == 0 else "td"
                cells = [(c.paragraphs[0].alignment == 2, html.escape(c.text)) for c in row.cells]
                rows.append("<tr>" + "".join(f"<{tag} style='text-align:{'right' if r else 'left'}'>{t}</{tag}>" for r, t in cells) + "</tr>")
            out.append("<table>" + "".join(rows) + "</table>")
            continue
        if el.tag != qn("w:p"):
            continue
        p = Paragraph(el, doc)
        style = p.style.name
        lst = {"List Bullet": "ul", "List Number": "ol"}.get(style)
        if open_list and open_list != lst:
            out.append(f"</{open_list}>"); open_list = None
        blip = el.find(".//" + qn("a:blip"))
        if blip is not None:
            data = base64.b64encode(doc.part.related_parts[blip.get(qn("r:embed"))].blob).decode()
            width = int(el.find(".//" + qn("wp:extent")).get("cx")) / 360000
            fig = f"<figure><img style='width:{width:.1f}cm' src='data:image/png;base64,{data}'>"
        elif style == "Caption":
            if fig:
                out.append(f"{fig}<p class='c'>{runs(p)}</p></figure>"); fig = None
            else:
                out.append(f"<p class='c ct'>{runs(p)}</p>")
        elif lst:
            if not open_list:
                out.append(f"<{lst}>"); open_list = lst
            out.append(f"<li>{runs(p)}</li>")
        elif style.startswith("Heading"):
            out.append(f"<h{style[-1]}>{runs(p)}</h{style[-1]}>")
        elif p.text.strip():
            out.append(f"<p{' class=t' if first else ''}>{runs(p)}</p>"); first = False
    if open_list:
        out.append(f"</{open_list}>")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        page = Path(d) / "rapport.html"
        page.write_text(f"<!doctype html><html lang=fr><meta charset=utf-8><title>Petits VLMs comme juges d'images</title><style>{CSS}</style>{''.join(out)}</html>", encoding="utf-8")
        subprocess.run([str(EDGE), "--headless", "--disable-gpu", f"--user-data-dir={d}\\profil", "--no-pdf-header-footer",
                        f"--print-to-pdf={HERE / 'rapport.pdf'}", page.as_uri()], check=True, timeout=45, capture_output=True)
    print("OK", (HERE / "rapport.pdf").stat().st_size)


if __name__ == "__main__":
    main()
