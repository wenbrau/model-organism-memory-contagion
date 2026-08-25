"""Animated-figure plumbing: rasterize frames, build the self-looping GIF and
the self-contained HTML page where each click advances to the next pose.
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base as B  # noqa: E402

MS_MORPH, MS_STOP = 70, 1500
lerp = lambda a, b, t: a + (b - a) * t  # noqa: E731
smooth = lambda t: t * t * (3 - 2 * t)  # noqa: E731


def render(svg):
    if not B.CHROME:
        raise SystemExit("GIF frames need Chrome headless; the HTML needs nothing")
    svg = B.light_mode(svg)
    w, h = (int(x) for x in re.search(r'viewBox="0 0 (\d+) (\d+)"', svg).groups())
    with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as fh:
        fh.write(svg)
        tmp = fh.name
    png = Path(tempfile.mkdtemp()) / "f.png"
    subprocess.run(
        [B.CHROME, "--headless", "--disable-gpu", f"--screenshot={png}",
         f"--window-size={w},{h}", "--force-device-scale-factor=1", f"file://{tmp}"],
        check=True, capture_output=True)
    from PIL import Image
    img = Image.open(png).convert("RGB")
    Path(tmp).unlink()
    return img


def images(svgs, name=""):
    out = []
    for i, svg in enumerate(svgs):
        out.append(render(svg))
        print(f"  {name} frame {i + 1}/{len(svgs)}")
    return out


def gif(imgs, dest, stops, ms=MS_MORPH, ms_stop=MS_STOP):
    from PIL import Image
    order = list(range(len(imgs))) + list(range(len(imgs) - 2, 0, -1))
    duration = [ms_stop if i in stops else ms for i in order]
    palette = [imgs[i].convert("P", palette=Image.ADAPTIVE, colors=128) for i in order]
    palette[0].save(dest, save_all=True, append_images=palette[1:], loop=0,
                    duration=duration, disposal=2, optimize=True)
    print("anim:", dest.name, f"{dest.stat().st_size / 1e6:.1f} MB")


PAGE = """<!doctype html>
<meta charset="utf-8">
<title>%(title)s</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
%(font)s
html{color-scheme:light dark}
body{margin:0;padding:24px;background:#fcfcfb;
     font-family:Montserrat,-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
#fig{max-width:%(w)spx;margin:0 auto;cursor:pointer;user-select:none}
#fig svg{width:100%%;height:auto;display:block}
.frame{display:none}
.frame.on{display:block}
#foot{max-width:%(w)spx;margin:10px auto 0;display:flex;gap:12px;align-items:center;
     font-size:13px;color:#78766f}
#btn{font:inherit;font-weight:600;color:#0b0b0b;background:none;cursor:pointer;
     border:1px solid #dcdcd6;border-radius:999px;padding:6px 14px}
#btn:hover{border-color:#78766f}
@media (prefers-color-scheme:dark){
  body{background:#1a1a19}
  #foot{color:#8f8d84}
  #btn{color:#fff;border-color:#34342f}
}
</style>

<div id="fig" role="button" tabindex="0" aria-label="%(title)s">
%(frames)s
</div>
<div id="foot">
  <button id="btn"></button>
  <span>%(help)s</span>
</div>

<script>
const frames = [...document.querySelectorAll('.frame')];
const STOPS = %(stops)s, NAMES = %(names)s;
const btn = document.getElementById('btn');
let p = 0, i = STOPS[0], running = false;

function paint(n) {
  frames[i].classList.remove('on');
  i = n;
  frames[i].classList.add('on');
}

function done() {
  const next = (p + 1) %% STOPS.length;
  btn.textContent = 'Show ' + NAMES[next];
  history.replaceState(null, '', p === 0 ? location.pathname : '#' + p);
}

function animate(target) {
  if (running || target === i) return;
  running = true;
  const step = target > i ? 1 : -1;
  const tic = () => {
    paint(i + step);
    if (i === target) { running = false; done(); }
    else setTimeout(tic, %(ms)s);
  };
  tic();
}

function toggle() {
  if (running) return;
  p = (p + 1) %% STOPS.length;
  animate(STOPS[p]);
}

document.getElementById('fig').addEventListener('click', toggle);
btn.addEventListener('click', e => { e.stopPropagation(); toggle(); });
document.getElementById('fig').addEventListener('keydown', e => {
  if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggle(); }
});
const from = parseInt(location.hash.slice(1), 10);
if (from > 0 && from < STOPS.length) { p = from; paint(STOPS[p]); }
done();
</script>
"""


def page(svgs, dest, stops, names, title,
         help_text="Click the figure to move to the next step.", ms=MS_MORPH):
    body = "\n".join(
        f'<div class="frame{" on" if n == stops[0] else ""}">{svg}</div>'
        for n, svg in enumerate(svgs))
    w = int(re.search(r'viewBox="0 0 (\d+)', svgs[0]).group(1))
    dest.write_text(PAGE % {
        "title": title, "font": B.FONT_FACE.replace("%", "%%"), "frames": body,
        "w": w, "ms": ms, "help": help_text,
        "stops": list(stops), "names": list(names)})
    print("html:", dest.name, f"{dest.stat().st_size / 1e6:.1f} MB")
