"""Build the offline demo and static site from the browser assets in Git."""
from base64 import b64encode
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).parent
STATIC = ROOT / "static"


def write_site(out, model, weights=None):
    out.mkdir(parents=True, exist_ok=True)
    template = (ROOT / "font_space.html").read_text()
    content = template.split("</script>", 1)[1].strip().replace("{{ static }}", "")
    content = re.sub(r'(\.(?:css|js))\?v=\d+', r'\1', content)
    html = (ROOT / "web/standalone.html").read_text()
    html = html.replace("{{ content }}", content.replace('<link rel="stylesheet" href="style.css">', ""))
    css = (STATIC / "style.css").read_text()
    worker = (STATIC / "worker.js").read_text()
    app = (STATIC / "app.js").read_text()
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>{css}</style>")
    html = html.replace('<script src="model.js"></script>', f"<script>{model}</script>")
    for name in ("catalog.js", "transformer.js"):
        catalog = (STATIC / name).read_text()
        html = html.replace(f'<script src="{name}"></script>', f"<script>{catalog}</script>")
    html = html.replace('<script src="app.js"></script>',
                        f'<script id="worker" type="text/plain">{worker}</script>\n  <script>{app}</script>')
    (out / "index.html").write_text(html)
    config = json.loads(model.split(";", 1)[0].split("=", 1)[1])
    inline = []
    with ZipFile(out / "font-space-site.zip", "w", ZIP_DEFLATED) as archive:
        archive.write(out / "index.html", "index.html")
        for key, tag in [("weights", "weights"), ("transformerWeights", "transformer-weights")]:
            name = config[key]
            data = weights[name] if weights is not None else (STATIC / name).read_bytes()
            (out / name).write_bytes(data)
            archive.writestr(name, data)
            payload = b64encode(data).decode("ascii")
            inline.append(f'<script id="{tag}" type="application/octet-stream">{payload}</script>')
    (out / "font-space.html").write_text(html.replace("</head>", "\n".join([*inline, "</head>"])))
    print(f"Built {out / 'font-space.html'} and {out / 'font-space-site.zip'}")


if __name__ == "__main__":
    write_site(ROOT / "runs/browser", (STATIC / "model.js").read_text())
