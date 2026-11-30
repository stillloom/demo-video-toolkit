# Cut and join footage

Extract a section using seconds measured from the first displayed frame. The interval includes its start and excludes its end.

```sh
stillloom-video cut recording.mp4 --from 2 --to 5.5 -o detail.mp4
stillloom-video cut recording.mp4 --from 6 --to 9 --speed 1.5 --hold .3 -o result.mp4
stillloom-video join detail.mp4 result.mp4 --transition fade --duration .3 -o edit.mp4
```

Both commands accept MP4 and other local video inputs, or a Stillloom shot project. Joining uses the supplied order. The first clip sets the canvas size, and the first observed frame rate rounds to an integer from 1 to 120. Supply `--fps` to choose it explicitly. Other clips fit inside the canvas. Audio follows cuts, retiming and transitions. The JSON result reports the final time occupied by each scene.

Use `assemble` when each scene needs its own fit, trim, speed or transition. Give the sequence a custom canvas, music or narration. Use `graph` when an edit needs a filtergraph, including fractional frame rates or unusual stream layouts.

Use `stillloom-video analyze recording.mp4 -o shots.json` to discover scene changes in existing footage. The output gives each detected cut a timestamp, score and suggested preview time. Adjust `--threshold` (0 to 1) and `--min-length` (seconds) for busy screens or slow cuts. The sequence is editable and can be passed to `assemble`. Detection responds to visual changes, so a large flash or a scene with little visible motion can need manual review.
