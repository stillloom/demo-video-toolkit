# Stillloom Demo Video Toolkit

An open-source project for agents that make product demos from screen recordings. The first shot we want an agent to direct is simple to describe: fly a window into view, follow the click, spotlight the result, then hold long enough to read it.

**Current release: the research atlas.** Start with the [233-entry A–Z product and tool index](research/index.md) to look up a competitor, or the [effect guide](research/effects.md) to work backward from a shot. The included video is an experiment rendered with Screenplay. Stillloom's own renderer is the next development phase.

## Find a tool, its limits or a visual reference

| Question | Research |
|---|---|
| What do the commercial recorders and demo makers actually do? | [Market and visual reference studies](research/demo-video-tools.md) · [Specialist recorder census](research/recorder-long-tail.md) · [Browser, mobile and Linux storefronts](research/browser-mobile-linux.md) |
| What can I record, render, export and keep for free? | [Recorder and editor limits](research/recorder-limits.md) · [Hosted tour and tutorial limits](research/tour-and-tutorial-limits.md) · [Editing and sharing](research/editing-and-sharing.md) · [Launch and animation tools](research/launch-video-limits.md) |
| What can an agent use or build on today? | [Agent editing, capture and rendering interfaces](research/agent-tools.md) · [Free tools and pinned upstream licenses](research/free-and-open.md) |
| How do fly-ins and spotlights look frame by frame? | [Four commercial motion studies](research/fly-in-studies.md) · [Zoom and spotlight pixel measurements](research/demo-video-tools.md#visual-reference-studies) · [Effect controls and comparison cases](research/effects.md) |
| Where are the additional listings and prices? | [Storefront and repository discovery methods](research/storefront-discovery.md) · [271 App Store listings](research/apple-storefronts.json) · [104 GitHub repositories](research/github-discovery.json) |

## Two results that change what to build

**A click and its result can be far apart.** In our browser fixture, the click landed near x=802 and the confirmation appeared near x=48 after 650 ms. Screenplay could resolve both by name and spotlight the result. Changing the background reused the take and preserved the 211-frame timeline. Agents working from existing MP4s need a way to specify that same result with a time and rectangle. [Fixture, reproduction steps and measurements](research/fixture/README.md) · [Rendered reference video](research/fixture/screenplay-reference.mp4)

**Requested zoom can differ from rendered zoom.** OpenScreen imported the same MP4 and inferred zero automatic zooms without pointer telemetry. A manually placed 1.8× zoom measured 1.25× on the 540p source. On a doubled source it measured 1.80×. A frame-inspection tool lets an agent catch this before shipping a video. [Controlled import experiment](research/fixture/README.md#importing-the-rendered-mp4-into-a-second-editor)

The research is dated 30 November 2026. The reviewed profiles, storefront listings and repository leads overlap. The lists include free proprietary tools, paid plans, open-source projects and historical products with status notes. Unpublished limits remain marked unknown. [License](LICENSE)
