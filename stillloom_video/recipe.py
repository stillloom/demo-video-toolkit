"""Compose local editing operations with named assets and explicit artifact references."""

import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

from .project import _reject_duplicate_keys, _reject_nonfinite
from types import UnionType
from typing import Callable, Union, get_args, get_origin, get_type_hints


_BUILTINS = {
    "capture": "capture.capture", "shot": "recipe._shot", "adapt": "artboard.adapt",
    "reframe": "layout.reframe", "compose": "frames.compose", "program": "frames.render_program",
    "html": "frames.render_html", "graph": "graph.render_graph", "assemble": "sequence.assemble",
    "cut": "edit.cut", "join": "edit.join", "mix": "mixer.mix_audio", "narrate": "narration.narrate",
    "clean-audio": "audio.clean_audio", "cut-silence": "audio.cut_silence", "presenter": "presenter.presenter",
    "track-target": "tracking.track_target",
    "transcribe": "subtitles.transcribe", "import-subtitles": "subtitles.import_subtitles",
    "embed-captions": "export.embed_captions",
    "embed-chapters": "export.embed_chapters",
    "select-cues": "subtitles.select_cues", "sync-cameras": "sync.sync_cameras",
    "safe-area": "safe_area.safe_area", "storyboard": "storyboard.storyboard", "export": "export.export_video",
    "deliver": "delivery.deliver", "bundle": "player.bundle",
}
_FRAME_OPS = ("shot", "compose", "program", "html")


def _shot(project: Path, output: Path, at: float | None = None, alpha: bool = False):
    from .media import render
    from .project import load_project
    return render(load_project(project), output, at=at, alpha=alpha)


def _operation(name, extensions):
    if extensions and name in extensions:
        return extensions[name]
    if name not in _BUILTINS:
        raise ValueError(f"unknown operation {name!r}; inspect the operations catalog")
    module, fn = _BUILTINS[name].split(".")
    return getattr(importlib.import_module("." + module, __package__), fn)


def _schema(annotation):
    simple = {str: "string", int: "integer", float: "number", bool: "boolean", type(None): "null"}
    if annotation in simple:
        return {"type": simple[annotation]}
    if annotation is Path:
        return {"type": "string", "description": "Local filesystem path"}
    origin, args = get_origin(annotation), get_args(annotation)
    if origin in (UnionType, Union):
        return {"anyOf": [_schema(t) for t in args]}
    if origin is tuple and args and Ellipsis not in args:
        return {"type": "array", "prefixItems": [_schema(t) for t in args],
                "minItems": len(args), "maxItems": len(args)}
    if (origin or annotation) in (tuple, list):
        return {"type": "array", "items": _schema(args[0]) if args else {}}
    if (origin or annotation) is dict:
        return {"type": "object", "additionalProperties": _schema(args[1]) if args else True}
    return {}


def operations() -> dict:
    """Discover operation names, Python argument names, types, defaults and required fields."""
    result = {}
    for name in _BUILTINS:
        fn = _operation(name, None)
        args = {}
        properties = {}
        hints = get_type_hints(fn)
        for key, param in inspect.signature(fn).parameters.items():
            if key == "output":
                continue
            entry = {"required": param.default is inspect.Parameter.empty}
            if param.annotation is not inspect.Parameter.empty:
                entry["type"] = inspect.formatannotation(param.annotation)
            if not entry["required"]:
                entry["default"] = param.default
            args[key] = entry
            properties[key] = _schema(hints.get(key))
            if not entry["required"]:
                properties[key]["default"] = param.default
        result[name] = {"args": args, "schema": {"type": "object", "properties": properties,
                        "required": [k for k, v in args.items() if v["required"]], "additionalProperties": False}}
    return result


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", value):
        raise ValueError(f"invalid asset or step identifier {value!r}")
    return value


def _relative(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("artifact path must be a nonempty relative name")
    p = Path(value)
    if p.is_absolute() or p.anchor or p == Path(".") or ".." in p.parts:
        raise ValueError(f"expected a relative artifact path without '..': {value!r}")
    return p


def _expand(value, refs, *, checking):
    if isinstance(value, list):
        return [_expand(v, refs, checking=checking) for v in value]
    if not isinstance(value, dict):
        return value
    if "ref" not in value:
        return {k: _expand(v, refs, checking=checking) for k, v in value.items()}
    if set(value) - {"ref", "file"}:
        raise ValueError("an artifact reference accepts only ref and optional file")
    name = _identifier(value["ref"])
    if name not in refs:
        raise ValueError(f"unknown or forward artifact reference {name!r}")
    path = refs[name]
    if "file" in value:
        child = _relative(value["file"])
        path = path / child
        if not checking and not path.resolve().is_relative_to(refs[name].resolve()):
            raise ValueError(f"file escapes referenced artifact {name!r}")
    return str(path)


def _referenced_names(value) -> set[str]:
    if isinstance(value, list):
        names: set[str] = set()
        for item in value:
            names.update(_referenced_names(item))
        return names
    if not isinstance(value, dict):
        return set()
    if "ref" in value:
        return {value["ref"]}
    names = set()
    for item in value.values():
        names.update(_referenced_names(item))
    return names


def _dependencies(steps: list[dict], target_id: str) -> list[dict]:
    by_id = {entry["id"]: entry for entry in steps}
    needed: set[str] = set()
    stack = [name for name in _referenced_names(by_id[target_id]["args"]) if name in by_id]
    while stack:
        dep = stack.pop()
        if dep in needed:
            continue
        needed.add(dep)
        for parent in _referenced_names(by_id[dep]["args"]):
            if parent in by_id and parent not in needed:
                stack.append(parent)
    return [entry for entry in steps if entry["id"] in needed]


def _prepare(path, bindings, extensions):
    doc = json.loads(path.read_text("utf-8"), object_pairs_hook=_reject_duplicate_keys,
                     parse_constant=_reject_nonfinite)
    if (not isinstance(doc, dict) or set(doc) - {"version", "inputs", "steps"}
            or type(doc.get("version")) is not int or doc["version"] != 1):
        raise ValueError("expected a version 1 recipe with inputs and steps")
    inputs = doc.get("inputs", {})
    steps = doc.get("steps")
    if not isinstance(inputs, dict) or not isinstance(steps, list) or not steps:
        raise ValueError("inputs must be an object and steps a nonempty list")
    if bindings is not None and (not isinstance(bindings, dict) or set(bindings) - set(inputs)):
        raise ValueError("bindings must name declared inputs")
    files = {}
    for name, file in inputs.items():
        _identifier(name)
        if not isinstance(file, str) or not file:
            raise ValueError(f"input {name} requires a file or directory path")
        bound = bool(bindings and name in bindings)
        if bound and (not isinstance(bindings[name], str) or not bindings[name]):
            raise ValueError(f"binding {name!r} requires a path string")
        base = Path.cwd() if bound else path.parent
        files[name] = (base / (bindings[name] if bound else file)).resolve(strict=True)
    refs = dict(files)
    outputs = []
    for step in steps:
        if not isinstance(step, dict) or set(step) != {"id", "op", "args", "out"}:
            raise ValueError("each step requires id, op, args and out")
        key = _identifier(step["id"])
        artifact = _relative(step["out"])
        if key in refs or any(artifact.is_relative_to(p) or p.is_relative_to(artifact) for p in outputs):
            raise ValueError(f"{key}: duplicate identifier or overlapping output paths")
        if artifact.parts[0] == "manifest.json":
            raise ValueError("manifest.json is reserved for recipe results")
        if not isinstance(step["op"], str) or not isinstance(step["args"], dict) or "output" in step["args"]:
            raise ValueError(f"{key}: supply an operation name and arguments; out sets the output")
        fn = _operation(step["op"], extensions)
        try:
            args = _expand(step["args"], refs, checking=True)
            inspect.signature(fn).bind(output=artifact, **args)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key}: {exc}") from exc
        refs[key] = artifact
        outputs.append(artifact)
    return files, steps


def plan_recipe(recipe: Path, bindings: dict[str, str] | None = None) -> dict:
    """Check the recipe's assets, references, argument names and execution order without rendering."""
    files, steps = _prepare(Path(recipe).resolve(strict=True), bindings, None)
    return {"inputs": {k: str(v) for k, v in files.items()}, "steps": steps}


def _argument(value, annotation, base):
    if value is None:
        return None
    inner = get_args(annotation)
    if get_origin(annotation) is list and inner:
        return [_argument(v, inner[0], base) for v in value]
    if annotation is Path or Path in inner:
        return (base / value).resolve()
    return value


def _execute_step(step, dest: Path, refs, base: Path, extensions, *, overrides: dict | None = None):
    key, op = step["id"], step["op"]
    fn = _operation(op, extensions)
    hints = get_type_hints(fn)
    try:
        values = _expand(step["args"], refs, checking=False)
        args = {k: _argument(v, hints.get(k), base) for k, v in values.items()}
        if overrides:
            args.update(overrides)
        result = fn(output=dest, **args)
        if not dest.exists():
            raise ValueError("operation produced no output")
        return result
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        raise ValueError(f"step {key!r} ({op}) failed: {exc}") from exc


def _check_frame_output(output: Path, protected: list[Path]) -> Path:
    output = Path(output).absolute()
    if output.exists() and output.is_dir():
        raise ValueError(f"frame output is a directory: {output}")
    resolved = output.resolve()
    for path in protected:
        if resolved == path or (path.is_dir() and resolved.is_relative_to(path)):
            raise ValueError("frame output cannot overwrite the recipe or an input asset")
        if output.exists():
            try:
                if output.samefile(path):
                    raise ValueError("frame output cannot overwrite the recipe or an input asset")
            except OSError:
                pass
    if output.suffix.lower() != ".png":
        raise ValueError("frame output must end in .png")
    return output


def recipe_frame(recipe: Path, step: str, at: float, output: Path,
                 bindings: dict[str, str] | None = None, *,
                 extensions: dict[str, Callable] | None = None) -> dict:
    """Render one fresh PNG frame for a previewable recipe step, running only its transitive dependencies."""
    recipe = Path(recipe).resolve(strict=True)
    if isinstance(at, bool) or not isinstance(at, (int, float)) or not math.isfinite(at) or at < 0:
        raise ValueError("at must be a finite non-negative number of seconds")
    at = 0.0 if at == 0 else float(at)
    refs, steps = _prepare(recipe, bindings, extensions)
    output = _check_frame_output(output, [recipe, *refs.values()])
    by_id = {entry["id"]: entry for entry in steps}
    if not isinstance(step, str) or step not in by_id:
        raise ValueError(f"unknown step {step!r}")
    target = by_id[step]
    if target["op"] not in _FRAME_OPS:
        raise ValueError(
            f"step {step!r} ({target['op']}) does not support frame previews; "
            f"supported operations: {', '.join(_FRAME_OPS)}"
        )
    dependencies = _dependencies(steps, step)
    with tempfile.TemporaryDirectory(prefix="stillloom-recipe-frame-") as temp:
        stage = Path(temp)
        for dep in dependencies:
            dest = stage / dep["out"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            _execute_step(dep, dest, refs, recipe.parent, extensions)
            refs[dep["id"]] = dest
        result = _execute_step(target, output, refs, recipe.parent, extensions, overrides={"at": at})
    payload = dict(result) if isinstance(result, dict) else {}
    return {
        **payload,
        "output": str(output.resolve()),
        "recipe": recipe.name,
        "step": target["id"],
        "op": target["op"],
        "at": at,
        "dependencies": [dep["id"] for dep in dependencies],
    }


def run_recipe(recipe: Path, output: Path, bindings: dict[str, str] | None = None, *,
               until: str | None = None, extensions: dict[str, Callable] | None = None) -> dict:
    """Run a trusted edit recipe in a new directory. Python callers may register custom operations."""
    recipe = Path(recipe).resolve(strict=True)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise ValueError("choose a new recipe output directory")
    refs, steps = _prepare(recipe, bindings, extensions)
    if until is not None:
        keys = [step["id"] for step in steps]
        if until not in keys:
            raise ValueError(f"unknown final step {until!r}")
        steps = steps[:keys.index(until) + 1]
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".stillloom-recipe-", dir=output.parent))
    try:
        records = []
        for step in steps:
            dest = stage / step["out"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            _execute_step(step, dest, refs, recipe.parent, extensions)
            refs[step["id"]] = dest
            records.append({"id": step["id"], "op": step["op"], "file": step["out"]})
        manifest = {"version": 1, "recipe": recipe.name, "artifacts": records}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        os.rename(stage, output)
        return {"output": str(output), **manifest}
    finally:
        if stage.exists():
            shutil.rmtree(stage)
