"""Build the offline demo and static site from the browser assets in Git."""
from base64 import b64encode
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).parent
STATIC = ROOT / "static"


def write_site(out, name, model, data):
    out.mkdir(parents=True, exist_ok=True)
    template = (ROOT / "font_space.html").read_text()
    content = template.split("</script>", 1)[1].strip().replace("{{ static }}", "")
    content = re.sub(r'(\.(?:css|js))\?v=\d+', r'\1', content)
    html = (ROOT / "web/standalone.html").read_text()
    html = html.replace("{{ content }}", content.replace('<link rel="stylesheet" href="style.css">', ""))
    css = (STATIC / "style.css").read_text()
    worker = (STATIC / "worker.js").read_text()
    catalog = (STATIC / "catalog.js").read_text()
    app = (STATIC / "app.js").read_text()
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>{css}</style>")
    html = html.replace('<script src="model.js"></script>', f"<script>{model}</script>")
    html = html.replace('<script src="catalog.js"></script>', f"<script>{catalog}</script>")
    html = html.replace('<script src="app.js"></script>',
                        f'<script id="worker" type="text/plain">{worker}</script>\n  <script>{app}</script>')
    (out / name).write_bytes(data)
    (out / "index.html").write_text(html)
    with ZipFile(out / "font-space-site.zip", "w", ZIP_DEFLATED) as archive:
        for file in ("index.html", name):
            archive.write(out / file, file)
    payload = b64encode(data).decode("ascii")
    inline = f'<script id="weights" type="application/octet-stream">{payload}</script>'
    (out / "font-space.html").write_text(html.replace("</head>", inline + "\n</head>"))
    print(f"Built {out / 'font-space.html'} and {out / 'font-space-site.zip'}")


if __name__ == "__main__":
    model = (STATIC / "model.js").read_text()
    weights, = [file for file in STATIC.glob("font-space-*.bin") if file.name in model]
    write_site(ROOT / "runs/browser", weights.name, model, weights.read_bytes())
