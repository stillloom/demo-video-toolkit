"""Read guides and copy editable examples from a checkout or installed wheel."""

from pathlib import Path
import sysconfig


def _directory(name):
    checkout = Path(__file__).resolve().parent.parent
    if (checkout / "pyproject.toml").is_file() and (checkout / "stillloom_video").is_dir():
        return checkout / name
    return Path(sysconfig.get_path("data")) / "share" / "stillloom-video" / name


def guide(topic: str | None = None) -> dict:
    guides = {p.stem: p for p in _directory("docs").glob("*.md")}
    if topic is None:
        examples = _directory("examples")
        return {"topics": sorted(guides), "examples_directory": str(examples),
                "examples": sorted(p.name for p in examples.iterdir() if p.is_file())}
    if topic not in guides:
        raise ValueError(f"unknown guide {topic!r}; available topics: {', '.join(sorted(guides))}")
    return {"topic": topic, "markdown": guides[topic].read_text("utf-8")}


def new_scene(template: str, output: Path) -> dict:
    choices = {"python": "wave_study.py", "html": "orbit.html",
               "composition": "composition.json", "soundtrack": "score.soundtrack.json", "graph": "title-plate.graph.json",
               "recipe": "review.recipe.json"}
    if template not in choices:
        raise ValueError(f"template must be one of {', '.join(choices)}")
    data = (_directory("examples") / choices[template]).read_bytes()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target:
        target.write(data)
    return {"template": template, "output": str(output.resolve())}


def read_document(path: Path) -> dict:
    """Read an editable JSON scene, sequence, capture recipe or mix."""
    import json
    if path.suffix.lower() != ".json":
        raise ValueError("expected a .json document")
    return {"path": str(path.resolve()), "document": json.loads(path.read_text("utf-8"))}


def save_document(path: Path, document: dict, kind: str) -> dict:
    """Save an agent-authored JSON document beside its referenced media; validate before replacing."""
    import json
    import os
    import tempfile
    from .project import load_project
    from .sequence import load_sequence
    from .capture import load_scenario

    if path.suffix.lower() != ".json":
        raise ValueError("document path must end in .json")
    if kind not in ("shot", "sequence", "scenario", "composition", "graph", "soundtrack", "recipe"):
        raise ValueError("unknown document kind")
    if not isinstance(document, dict):
        raise ValueError("document must be a JSON object")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    staged = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", suffix=".json",
                                         encoding="utf-8", delete=False) as handle:
            staged = Path(handle.name)
            handle.write(payload)
        loaders = {"shot": load_project, "sequence": load_sequence, "scenario": load_scenario}
        if kind in loaders:
            loaders[kind](staged)
        elif kind == "composition":
            from .composition import load_composition
            load_composition(staged)
        elif kind == "graph" and not document.get("filter"):
            raise ValueError("graph requires a filter program")
        elif kind == "recipe":
            from .recipe import plan_recipe
            plan_recipe(staged)
        elif kind == "soundtrack":
            from .mixer import load_mix
            load_mix(staged)
        os.replace(staged, path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return {"path": str(path.resolve()), "kind": kind, "bytes": len(payload.encode())}
