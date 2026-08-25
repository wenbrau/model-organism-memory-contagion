"""Rasterize the schematic SVGs to PNG @2x with Chrome headless.

    uv run python figures/schematic/render.py
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
from base import CHROME, FONT_FACE  # noqa: E402

HTML = """<!doctype html><meta charset="utf-8">
<style>{font}html,body{{margin:0;padding:0;background:#fcfcfb}}svg{{display:block}}</style>
{svg}"""

if not CHROME:
    raise SystemExit("Chrome headless not found")
for src in sorted(HERE.glob("*.svg")):
    svg = src.read_text()
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    w, h = float(m.group(1)), float(m.group(2))
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False) as fh:
        fh.write(HTML.format(font=FONT_FACE, svg=svg))
        tmp = fh.name
    subprocess.run(
        [CHROME, "--headless", "--disable-gpu",
         f"--screenshot={src.with_suffix('.png')}",
         f"--window-size={round(w)},{round(h)}", "--force-device-scale-factor=2",
         f"file://{tmp}"],
        check=True, capture_output=True)
    Path(tmp).unlink()
    print("->", src.with_suffix(".png").name)
