"""Self-contained editing workspaces for an agent's first render."""

from pathlib import Path
from shutil import copyfile

from .library import _directory
from .recipe import plan_recipe


# Each entry includes the recipe and its transitive inputs (including media
# referenced by a nested graph). Keep filenames so the workspace is movable.
_STARTERS = {
    "weave": ("Unweave a recording into a textured knot, then reform it as three prints.",
              "weave.recipe.json", ("pull_the_thread.py", "thread_score.py", "media/loom-take.mp4")),
    "short": ("Cut a recording and review a vertical export.",
              "review.recipe.json", ("settings-demo.mp4",)),
    "effect": ("Write a custom pixel effect and mix a score for existing footage.",
               "color-wipe.recipe.json", ("settings.mp4", "color_wipe.py", "score.soundtrack.json")),
    "track": ("Track a moving target and revise the resulting spotlight keyframes.",
              "track-target.recipe.json", ("settings-pan.graph.json", "settings.mp4")),
    "social": ("Art-direct a layered composition across five social exports.",
               "social.recipe.json", ("signal.json", "signal-vertical.overrides.json", "score.soundtrack.json")),
}


def start(starter: str | None = None, output: Path | None = None) -> dict:
    """List workflows or create an editable workspace with sample media and runnable next calls."""
    if starter is None and output is None:
        return {"workflows": {name: description for name, (description, _, _) in _STARTERS.items()}}
    if starter not in _STARTERS or output is None:
        raise ValueError("choose a starter (" + ", ".join(_STARTERS) + ") and supply a new output directory")
    _, recipe, assets = _STARTERS[starter]
    folder = Path(output).absolute()
    folder.mkdir(parents=True, exist_ok=False)
    source = _directory("launch/product-hunt" if starter == "weave" else "examples")
    copied = []
    subdirectories = []
    path = folder / recipe
    try:
        for name in (recipe, *assets):
            target = folder / name
            if not target.parent.exists():
                target.parent.mkdir()
                subdirectories.append(target.parent)
            copied.append(target)
            copyfile(source / name, target)
        plan = plan_recipe(path)
    except BaseException:
        for target in copied:
            target.unlink(missing_ok=True)
        for directory in reversed(subdirectories):
            directory.rmdir()
        folder.rmdir()
        raise
    params = {"recipe": str(path), "output": str(folder / "render")}
    result = {"workspace": str(folder), "recipe": recipe, "files": [str(p.relative_to(folder)) for p in copied],
            "inputs": plan["inputs"], "steps": [step["id"] for step in plan["steps"]],
            "cli": ["stillloom-video", "recipe", str(path), "-o", params["output"]],
            "mcp": {"name": "run_recipe", "arguments": params}}

    inspection = {"weave": ("film", 7.5), "effect": ("wipe", 1.2),
                  "track": ("preview", 1.0), "social": ("vertical", 1.3)}
    if starter in inspection:
        step, time = inspection[starter]
        result["preview_mcp"] = {"name": "recipe_frame", "arguments": {"recipe": str(path), "step": step, "at": time}}
        result["preview_cli"] = ["stillloom-video", "recipe", str(path), "--frame", step,
                                 "--at", str(time), "-o", str(folder / "preview.png")]
    return result
