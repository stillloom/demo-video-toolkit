# Combine editing tools into a recipe

A recipe connects ordinary files. A step can consume the same input as another step, or use a file from an earlier step. Every output is still available after the run, so an agent can inspect it or start a different edit from it.

```sh
stillloom-video operations
stillloom-video recipe examples/social.recipe.json --plan
stillloom-video recipe examples/social.recipe.json --frame vertical --at 1.0 -o vertical-frame.png
stillloom-video recipe examples/social.recipe.json --until wide -o preview-build
stillloom-video recipe examples/social.recipe.json -o release-build
```

The [social recipe](../examples/social.recipe.json) mixes a soundtrack, renders a horizontal scene, directs a different vertical layout, renders the vertical scene with the same soundtrack and packages five social exports. Its final step inspects a frame inside the Shorts MP4 with viewer margins. All six steps run locally.

Use a short recipe to start from another recording.

```sh
stillloom-video new recipe -o review.json
stillloom-video recipe review.json --bind source=my-recording.mp4 -o review
```

## Recipe format

| Field | Meaning |
|---|---|
| `version` | Use `1`. |
| `inputs` | Map identifiers to initial paths, relative to the recipe. A CLI binding overrides a path relative to the working directory. |
| `steps` | Ordered array of objects with distinct `id`, operation `op`, arguments `args` and relative output name `out`. |

Within arguments use `{"ref":"input_or_step"}` wherever another operation accepts a file. Use `{"ref":"browser_take","file":"project.json"}` for a member of an output directory. References work inside lists and dictionaries, including the list of clips to join and the per-profile sources for a delivery. Names may use letters, digits, underscores and hyphens and must start with a letter. Steps can reference earlier steps and declared inputs.

`operations` lists argument names, types, required fields, defaults and the JSON Schema for each operation after file references are resolved. Pass ordinary JSON values under `args`. For example, the `export` operation accepts a subject's normalized `focus`, a `profile`, `fit`, an optional `fps` and other delivery settings. The `out` field supplies the function's output argument. A successful run publishes a new directory with the artifacts and `manifest.json`. A failed run discards its staging directory.

## Preview one frame from a recipe step

Inspect a single PNG frame from any `shot`, `compose`, `program` or `html` step without rendering the full movie or unrelated branches of the recipe.

```sh
stillloom-video recipe examples/color-wipe.recipe.json --frame wipe --at 1.5 -o wipe-mid.png
stillloom-video recipe examples/color-wipe.recipe.json --frame wipe --at 1.5 --bind footage=recording.mp4 -o wipe-mid.png
```

In MCP, call `recipe_frame(recipe, step, at, bindings=..., output=...)`. It returns JSON metadata (`recipe`, `step`, `op`, `at`, `dependencies`, dimensions and frame clock fields) together with inline PNG image content. Omit `output` for an ephemeral inline preview or supply a `.png` path to also save the file on disk.

Frame previews execute only the selected step's transitive upstream dependencies—including artifact references nested inside lists, dictionaries and `program` `params`—inside a temporary directory, then call the operation's native `at` preview API to write a fresh PNG. Unrelated upstream steps and downstream steps are skipped.

Output safety rules apply automatically:

- The output path must end in `.png` and cannot overwrite the recipe file or any declared input asset (including bound inputs and input directories).
- Temporary dependency artifacts are cleaned up automatically, and an existing output PNG is preserved untouched if validation or rendering fails.
- `--frame` requires both `--at SECONDS` and `-o PNG`, cannot be combined with `--plan` or `--until`, and `--at` cannot be passed without `--frame`.

## Bring your own operation

Python callers can supply functions alongside the built-ins. Each function accepts a named `output: Path` argument and writes the declared artifact. Annotate local path arguments with `Path` so the runner resolves them consistently.

```python
from pathlib import Path
from PIL import Image, ImageOps
from stillloom_video.recipe import run_recipe

def monochrome(source: Path, output: Path):
    with Image.open(source) as frame:
        ImageOps.grayscale(frame).save(output)

run_recipe(Path("edit.json"), Path("run"), extensions={"monochrome": monochrome})
```

The added step can take a preview from the compositor as its source. For an effect that runs on every video frame, use a Python frame program. For codec-level work, write an FFmpeg graph. Python and HTML execute local authored code, so run recipes from sources you trust. [Frame programs](programs.md) · [Filter graphs](graphs.md)

## Run a custom visual effect on your footage

```sh
stillloom-video recipe examples/color-wipe.recipe.json --bind footage=recording.mp4 -o graded
```

The supplied [frame program](../examples/color_wipe.py) opens a recording, derives a duotone image from its luminance, and animates a wipe back to the original pixels. A separate clip draws the moving divider. Change the palette and duration in the [recipe](../examples/color-wipe.recipe.json), or replace the transform with your own Python code. [Composable clips](clips.md)
