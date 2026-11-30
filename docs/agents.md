# Use Stillloom Video with a coding agent

Claude Code, OpenCode and other coding agents can edit video through these local interfaces.

1. **Local stdio MCP server (`stillloom-video-mcp`)** — built on the official optional Python `mcp` SDK (`FastMCP` over `stdio`). There is no remote server, no HTTP listener, and no cloud upload.
2. **Portable Agent Skill (`skills/stillloom-video/SKILL.md`)** — editing, compositing and delivery instructions usable across Claude Code, Codex, Cursor, and other Agent Skills clients.
3. **JSON-native CLI (`stillloom-video`)** — every command emits structured JSON on stdout and JSON errors on stderr.

For a first render, run `stillloom-video start` to list runnable workflows. For example, `stillloom-video start effect -o my-edit` copies the footage, editable Python effect, soundtrack and recipe. Execute the returned `cli` argument list or the `mcp` tool call. To use your own recording, append `--bind footage=/path/to/recording.mp4` to the effect command or set `bindings.footage` in the MCP arguments.

## Install

Install Python 3.10+, `ffmpeg` (with `libx264`), and `ffprobe` on `PATH`.

From a repository checkout:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[mcp]'
```

Include browser capture support when recording scripted web walkthroughs:

```sh
python -m pip install '.[mcp,capture]'
python -m playwright install chromium
```

## Claude Code MCP Setup and Invocation

Register the local stdio server in Claude Code:

```sh
claude mcp add --transport stdio stillloom-video -- stillloom-video-mcp
```

Or register it without a permanent install using `uvx`:

```sh
claude mcp add --transport stdio stillloom-video -- \
  uvx --from 'stillloom-video[mcp] @ git+https://github.com/stillloom/demo-video-toolkit.git' stillloom-video-mcp
```

For a project-scoped `.mcp.json` committed alongside a demo project (avoiding machine-specific paths):

```json
{
  "mcpServers": {
    "stillloom-video": {
      "command": "stillloom-video-mcp",
      "args": []
    }
  }
}
```

Verify that Claude Code sees the server:

```sh
claude mcp list
```

### Concrete Claude Code Invocation

Run Claude Code non-interactively against the bundled example timeline using the MCP tools to validate, visually inspect a frame, and render an MP4:

```sh
claude -p "Use the stillloom-video MCP server to check examples/settings.json, inspect the preview frame at 4.2 seconds, verify that the spotlight frames the confirmation banner cleanly, and render demo.mp4." \
  --allowedTools "mcp__stillloom-video__probe,mcp__stillloom-video__check,mcp__stillloom-video__storyboard,mcp__stillloom-video__frame,mcp__stillloom-video__render,mcp__stillloom-video__capture,mcp__stillloom-video__assemble"
```

When `frame` or `storyboard` runs over MCP, the server returns both JSON metadata and real `image/png` content so the model can see the actual composited pixels and adjust coordinates or timing before rendering.

### Other MCP Clients

Any local stdio MCP client can launch `stillloom-video-mcp`:

- **Codex CLI:**
  ```sh
  codex mcp add stillloom-video -- stillloom-video-mcp
  ```
- **Cursor (`.cursor/mcp.json`):**
  ```json
  {
    "mcpServers": {
      "stillloom-video": {
        "command": "stillloom-video-mcp",
        "args": []
      }
    }
  }
  ```

### OpenCode

In the project’s `opencode.json`, add the following server alongside existing entries. Start OpenCode with the installed toolkit on its PATH. Run `opencode mcp list` to check the connection.

```json
{"mcp": {"stillloom": {"type": "local", "command": ["stillloom-video-mcp"], "enabled": true}}}
```

## Exposed MCP Tools

All tools call the same local Python functions as `stillloom-video` and operate strictly on local paths.

| Tool | Arguments | Returns |
|---|---|---|
| `probe` | `source` | JSON with `width`, `height`, `duration`, `has_audio`. |
| `check` | `project` | JSON with `valid`, `media`, and normalized `project`. |
| `storyboard` | `source`, `output` (optional `.png`), `samples` (default `9`) | JSON sample list (`time`, `rect`, dimensions, duration) plus PNG `ImageContent`. |
| `frame` | `project`, `at` (seconds), `output` (optional `.png`), `source` (default `false`) | JSON frame metadata (`width`, `height`, `fps`, `at`, `time`, `frame`) plus PNG `ImageContent`. Set `source=true` to inspect the unedited recording on the same output clock for coordinate picking. |
| `render` | `project`, `output` (`.mp4`) | JSON render summary (`output`, `format`, `width`, `height`, `fps`, `frames`, `duration`, `has_audio`). |
| `capture` | `scenario`, `output_dir` | JSON capture manifest from `stillloom_video.capture.capture` (requires `stillloom-video[capture]`). |
| `assemble` | `sequence`, `output` (movie path) | JSON assembly summary from `stillloom_video.sequence.assemble`. |

## Install the Portable Skill

`skills/stillloom-video/SKILL.md` gives any Agent Skills-compatible client the full repeatable launch-demo workflow (acquire footage, inspect source plates, direct JSON cues, verify frames, render, and assemble).

Install into a repository for Claude Code:

```sh
mkdir -p .claude/skills
cp -R skills/stillloom-video .claude/skills/stillloom-video
```

Or install globally for your user account:

```sh
mkdir -p ~/.claude/skills
cp -R skills/stillloom-video ~/.claude/skills/stillloom-video
```

For clients using the shared `~/.agents/skills` directory:

```sh
mkdir -p ~/.agents/skills
cp -R skills/stillloom-video ~/.agents/skills/stillloom-video
```

## CLI Fallback

Agents running in headless CI or environments without MCP support can run the same workflow directly through `stillloom-video`:

```sh
stillloom-video check examples/settings.json
stillloom-video frame examples/settings.json --at 4.2 -o preview.png
stillloom-video render examples/settings.json -o demo.mp4
```

## One-step delivery

```sh
stillloom-video launch examples/weekly-launch.json --kind project --layout portrait \
  --title 'Weekly summary' -o release
```

The `launch` MCP tool accepts the same input, kind, layout, title and output directory. It includes the original recording in a movable editing project and checks the encoded MP4 before writing the player. MCP also exposes `reframe`, `verify`, `export_video`, `presenter`, `import_subtitles`, `transcribe`, `narrate`, `bundle` and `doctor`. Speech transcription needs the optional `speech` extra.

The Claude plugin can be installed from this repository with `/plugin install stillloom-video --marketplace stillloom/demo-video-toolkit`. With an older client, use `/plugin marketplace add stillloom/demo-video-toolkit` followed by `/plugin install stillloom-video@stillloom`. Install uv and FFmpeg on the machine that runs the agent. The browser recorder additionally needs the matching Chromium binary. Install it from the same toolkit environment with `python -m playwright install chromium`.

## Direct an edit using MCP alone

Use `guide` to read a format, then pass your complete JSON object to `save_document(path, document, kind)`. Relative asset paths resolve beside the saved document. Use `read_document` to retrieve it for revision. `compose` renders general layered scenes and `render` renders screen-demo shots. `cut`, `join`, `assemble`, `mix` and `render_graph` support custom edits. `html` renders local web artwork. To run an explicitly authored Python program, use the CLI or the public `render_frames` Python API.

For design feedback, render a PNG at the timestamp where the viewer should understand the shot. When using a client that can receive images over MCP, `frame` returns a rendered screen-demo frame inline and `storyboard` returns an overview from any finished movie.

Use `compose_frame(project, at)` for an inline PNG from the general JSON compositor. It samples the same clock and callback as `compose`.

For several delivery sizes, call `profiles`, then `deliver` on a finished master. Pass the optional `sources` mapping to use a separately directed movie for selected destinations. The `adapt` tool produces editable layer layouts and `safe_area` returns the inspected frame as an inline PNG. [Social delivery guide](social.md)

Use `operations` to discover editing functions, `save_document(kind="recipe")` to write their connections, and `plan_recipe` to inspect dependencies. `run_recipe` executes the workflow, optionally stopping at a named output with `until`. A `program` step can call an authored Python factory with custom parameters. [Recipe reference](recipes.md)

### Direct a shot from a single preview

Run `stillloom-video start weave -o cut` to copy the browser recording, frame program, score and recipe. Execute the returned `preview_mcp` call to receive an inline PNG, or run its `preview_cli` command. Set `title`, `tagline`, `credit`, `strips` and `foil` in the film step's `params`. Set `aspect` to `portrait` for the alternate camera and layout. Set `focus` to three normalized `[x,y]` pairs to choose the crop for each wide, square and portrait print. The `sound` parameter accepts a JSON boolean.

Preview a change on your own footage before rendering the full sequence:

```sh
stillloom-video recipe cut/weave.recipe.json --bind source=take.mp4 --frame film --at 7.5 -o knot.png
stillloom-video recipe cut/weave.recipe.json --bind source=take.mp4 -o finished
```

To create a different physical effect, use the [ribbon mesh API](ribbons.md) with a new pair of curves. The texture can come from a video frame, an image, or pixels generated by your agent.
