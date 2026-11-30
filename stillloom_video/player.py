"""Build a self-hostable video player with chapter navigation and captions."""

import html
import json
import math
import shutil
import tempfile
from pathlib import Path

from .media import probe


def bundle(source: Path, output: Path, title: str, chapters: Path | None = None,
           captions: Path | None = None, language: str = "en") -> dict:
    source = source.resolve(strict=True)
    if source.suffix.lower() not in (".mp4", ".webm"):
        raise ValueError("bundle source must be an MP4 or WebM movie")
    if not title.strip():
        raise ValueError("player title is required")
    duration = probe(str(source))["duration"]
    entries = json.loads(chapters.read_text("utf-8")) if chapters else []
    if not isinstance(entries, list):
        raise ValueError("chapters must be a JSON array")
    previous = -1
    buttons = []
    for i, item in enumerate(entries):
        if not isinstance(item, dict) or set(item) != {"at", "title"}:
            raise ValueError(f"chapters[{i}] requires at and title")
        at, label = item["at"], item["title"]
        if (type(at) not in (float, int) or not math.isfinite(at) or at < 0 or
                at <= previous or at >= duration or not isinstance(label, str) or not label.strip()):
            raise ValueError(f"chapters[{i}] requires a title and an increasing time within the movie")
        previous = at
        buttons.append(f'<button type="button" data-at="{at}"><time>{int(at)//60}:{int(at)%60:02}</time>'
                       f'{html.escape(label)}</button>')
    track = ""
    if captions:
        if not captions.read_text("utf-8-sig").startswith("WEBVTT"):
            raise ValueError("player captions must be a WebVTT file")
        lang = html.escape(language, quote=True)
        track = f'<track kind="captions" src="captions.vtt" srclang="{lang}" label="{lang}" default>'
    if output.exists():
        raise ValueError("choose a new directory for the player bundle")
    title = html.escape(title.strip())
    nav = '<nav aria-label="Chapters">' + ''.join(buttons) + '</nav>' if buttons else ''
    media = "movie" + source.suffix.lower()
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><link rel="icon" href="data:,"><style>
*{{box-sizing:border-box}}body{{margin:0;background:#111718;color:#edf1ec;font:1rem/1.5 'DM Sans',system-ui,sans-serif}}
main{{max-width:72rem;margin:auto;padding:clamp(1rem,4vw,4rem)}}h1{{font-size:clamp(1.4rem,3vw,2.5rem);margin:0 0 1rem}}
video{{display:block;background:#080b0c;width:100%;max-height:75vh;border-radius:.6rem}}
nav{{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:1rem}}button{{font:inherit;cursor:pointer;text-align:left;
color:inherit;background:#1f292a;border:1px solid #405151;border-radius:.4rem;padding:.55rem .9rem}}
button[aria-current=true]{{border-color:#a9d4bc}}button:focus-visible{{outline:2px solid #b7eac9;outline-offset:2px}}
time{{font-variant-numeric:tabular-nums;color:#a9d4bc;margin-right:.65em}}
</style><main><h1>{title}</h1><video controls playsinline preload="metadata" src="{media}">{track}</video>{nav}<p role="status" hidden></p></main>
<script>
const video = document.querySelector('video');
const chapters = [...document.querySelectorAll('button[data-at]')];
let seekableMovie;
let lastClick = 0;
async function jump(target) {{
  const request = ++lastClick;
  const status = document.querySelector('[role="status"]');
  try {{
    if (video.readyState < 1) await new Promise((ok, fail) => {{
      video.addEventListener('loadedmetadata', ok, {{once:true}});
      video.addEventListener('error', fail, {{once:true}});
    }});
    const ranges = video.seekable;
    if (location.protocol.startsWith('http') && (!ranges.length || ranges.end(ranges.length - 1) < target)) {{
      status.hidden = false;
      status.textContent = 'Loading video for chapter navigation…';
      if (!seekableMovie) seekableMovie = (async () => {{
        const response = await fetch('{media}');
        if (!response.ok) throw Error('Could not load movie');
        const blob = await response.blob();
        await new Promise((ok, fail) => {{
          video.addEventListener('loadedmetadata', ok, {{once:true}});
          video.addEventListener('error', fail, {{once:true}});
          video.src = URL.createObjectURL(blob);
        }});
      }})().catch(error => {{ seekableMovie = null; throw error; }});
      await seekableMovie;
    }}
    if (request === lastClick) {{video.currentTime = target; status.hidden = true;}}
  }} catch {{
    status.hidden = false;
    status.textContent = 'This chapter could not be loaded.';
  }}
}}
for (const chapter of chapters) chapter.onclick = () => jump(Number(chapter.dataset.at));
function update() {{
  const current = chapters.filter(chapter => Number(chapter.dataset.at) <= video.currentTime).pop();
  for (const chapter of chapters) chapter.setAttribute('aria-current', String(chapter === current));
}}
video.addEventListener('timeupdate', update);
update();
</script></html>
"""
    output = output.absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "player"
        staging.mkdir()
        shutil.copyfile(source, staging / media)
        if captions:
            shutil.copyfile(captions, staging / "captions.vtt")
        (staging / "index.html").write_text(page, "utf-8")
        staging.rename(output)
    return {"output": str(output / "index.html"), "chapters": len(entries),
            "captions": bool(captions), "duration": duration}
