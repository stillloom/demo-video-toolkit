# Launch-video feature coverage

This ledger compares authoring workflows in the [research atlas](../research/index.md) with commands in this release. An item is reproducible when a user can run the named workflow. It does not certify visual equivalence to a vendor's rendering engine.

| Authoring task | Stillloom workflow | Current boundary |
|---|---|---|
| Create an original video | `compose` layers media, text and shapes with keyframes. `program` accepts every frame from Python and `html` renders web graphics on a frame clock. | Custom code and third-party assets run in the caller’s environment. Fonts and installed dependencies affect appearance. |
| Edit existing footage directly | `analyze` detects cuts, `cut` selects a range, `join` splices clips and `graph` exposes FFmpeg filtergraphs. | Visual cut detection can pick up flashes and miss subtle scene changes. |
| Record a live product workflow | `capture` runs scripted browser steps and writes a take with event times and element bounds. `record-desktop` captures a local display and optional audio device. | Browser actions require selectors. Desktop captures produce flat footage. Native Wayland portal capture and iOS device tethering are open. |
| Direct a launch shot | `render` applies screen-plane fly-ins, keyframed pitch/yaw/roll, scale, position, opacity, window chrome, edge-clamped zoom and a moving spotlight. | Browser and device frames are flat. Articulated device hinges and ready-made 3D mesh and lighting libraries remain open. Custom WebGL scenes can supply their own geometry and shaders. |
| Explain an interaction | Timed text, arrows, redaction, click ripples, a keyframed cursor and local magnification. Inspect a source frame to position cues on imported footage. | A pointer burned into an MP4 remains in those pixels. Scroll stabilization, automatic OCR tracking and object removal remain open. |
| Edit timing and sound | `assemble` combines scenes with trims, speed, holds, narration and music. `narrate` creates voice-over, `mix` builds multitrack audio, `clean-audio` denoises and levels a track, and `cut-silence` writes an editable cut list. | Editorial decisions live in JSON. Multicam synchronization, spectral repair and transcript-driven filler removal remain open. |
| Add a presenter or subtitles | `presenter` composites a separate camera recording. `transcribe` creates subtitle sidecars, and `import-subtitles` turns cues into editable overlays. | Avatar synthesis, generative background replacement, voice cloning and dubbed lip sync remain open. |
| Deliver several formats | `reframe` creates new projects for landscape, square or portrait. `export` makes alternate delivery files. `render --alpha` creates a ProRes 4444 overlay with a real alpha channel. | Codec availability depends on FFmpeg. Use `doctor` to inspect the machine. Inspect tight crops in each output size. |
| Review and share | `frame`, `storyboard` and `verify` inspect the edit and its encoded output. `bundle` builds a portable HTML player with chapters and caption tracks. | Sampled pixel checks do not evaluate copy or readability. The player can be self-hosted. Team comments, live analytics, branching HTML replicas and managed hosting remain open. |
| Author from a coding agent | Claude Code plugin, local stdio MCP, portable skill, Python APIs and a CLI emitting JSON. | The calling agent supplies the editorial brief and revises the timeline. |

See the [motion studies](../research/fly-in-studies.md), [recorder controls and limits](../research/recorder-limits.md), [launch templates](../research/launch-video-limits.md), and [agent interfaces](../research/agent-tools.md) for the comparisons behind these categories. Individual products in the atlas have additional capabilities and platform restrictions.


## Operational limits

There is no account, credit charge or hosted export quota in the toolkit. Render time, memory and disk use depend on source size, canvas size, effects, codecs and the host. The screen-demo project format accepts even dimensions from 64 to 7680 and integer frame rates from 1 to 120. Its zooms run from 1× to 8×. The sequence format supports 0.25×–8× playback. The desktop CLI records bounded takes of 0.1–3600 seconds. The general Python frame API accepts rational frame rates and any positive integer canvas dimensions supported by the selected encoder. The graph backend exposes the installed FFmpeg build directly. Browser capture and HTML scenes need Chromium. Speech recognition needs model weights, and local voice generation needs an installed speech engine.
