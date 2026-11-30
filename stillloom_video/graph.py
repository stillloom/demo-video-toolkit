"""Render a local, agent-authored FFmpeg filter graph with named output streams."""

import json
import os
from pathlib import Path
import subprocess
import tempfile

from .project import _reject_duplicate_keys, _reject_nonfinite


def render_graph(project: Path, output: Path) -> dict:
    """Run an explicit filter_complex program. Inputs are numbered in declaration order."""
    path = Path(project).resolve(strict=True)
    output = Path(output).absolute()
    spec = json.loads(path.read_text("utf-8"), object_pairs_hook=_reject_duplicate_keys,
                      parse_constant=_reject_nonfinite)
    fields = {"version", "inputs", "filter", "video", "audio", "encoding"}
    if not isinstance(spec, dict) or set(spec) - fields or type(spec.get("version")) is not int or spec["version"] != 1:
        raise ValueError("expected a version 1 graph with inputs, filter, video, audio and encoding")
    inputs = spec.get("inputs", [])
    if not isinstance(inputs, list) or not all(isinstance(s, str) and s.strip() for s in inputs):
        raise ValueError("inputs must be an ordered array of local media paths")
    media = [(path.parent / item).resolve(strict=True) for item in inputs]
    if any(not p.is_file() for p in media):
        raise ValueError("each graph input must be a local file")
    if output.exists() and any(output.samefile(p) for p in [path, *media]):
        raise ValueError("output cannot overwrite the graph or one of its inputs")
    graph = spec.get("filter")
    if isinstance(graph, list) and all(isinstance(line, str) for line in graph):
        graph = ";".join(graph)
    if not isinstance(graph, str) or not graph.strip():
        raise ValueError("filter must be an FFmpeg graph string or array of filter chains")
    video, audio = spec.get("video"), spec.get("audio")
    if not (video or audio) or not all(v is None or isinstance(v, str) and v.strip() for v in (video, audio)):
        raise ValueError("supply a video or audio map, such as [v], [a] or 0:a:0")
    options = spec.get("encoding", {})
    if not isinstance(options, dict) or not all(isinstance(k, str) and k and not k.startswith("-")
                                                and isinstance(v, (str, int, float)) for k, v in options.items()):
        raise ValueError("encoding must map FFmpeg option names to scalar values")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".stillloom-graph-") as temp:
        working = Path(temp)
        dest = working / ("render" + output.suffix)
        script = working / "filters.txt"
        script.write_text(graph, "utf-8")
        args = ["ffmpeg", "-hide_banner", "-nostdin", "-v", "error", "-xerror"]
        for source in media:
            args.extend(["-i", str(source)])
        args.extend(["-filter_complex_script", str(script)])
        for stream in (video, audio):
            if stream:
                args.extend(["-map", stream])
        for k, v in options.items():
            args.extend(["-" + k, str(v)])
        args.append(str(dest))
        result = subprocess.run(args, cwd=path.parent, stdin=subprocess.DEVNULL,
                                capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip() or "FFmpeg graph failed")
        if not dest.is_file() or dest.stat().st_size == 0:
            raise ValueError("FFmpeg graph produced an empty output")
        os.replace(dest, output)
    return {"output": str(output), "bytes": output.stat().st_size, "video": video, "audio": audio}
