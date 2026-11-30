# Use the installed FFmpeg filters

```sh
stillloom-video graph examples/split-screen.graph.json -o comparison.mp4
ffmpeg -filters
ffmpeg -h filter=xfade
```

The example cuts two distinct moments from a recording, displays them side by side and generates a short audio track. Use this interface for operations beyond the built-in effects, including chroma key, speed ramps, waveform overlays, channel mixing, grading and custom transitions. The installed FFmpeg build determines the available filters and codecs.

`inputs` lists local files in the order that establishes FFmpeg's input indices. `filter` is a filtergraph string or an array of chains joined by semicolons. `video` and `audio` identify outputs with filter labels or stream maps. Omit a map for video-only or audio-only output. `encoding` passes output options as separate arguments to FFmpeg. Run the graph from an agent with `render_graph` over MCP, the CLI, or `stillloom_video.graph.render_graph` in Python. A graph can combine sources and filters that generate their own frames or sound. Give generated sources an explicit duration or set the output option `t`.

FFmpeg runs in the graph file's directory so local fonts, subtitles and LUTs can be referenced by relative path. It receives the filter program directly, without a shell. Filter graphs are executable media-processing instructions and may read assets named inside the filter itself. Use a separate output filename. The final output replaces its destination only after a successful encode.
