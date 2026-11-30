# What surfaced outside the usual comparison lists

Apple's Search API returned 429 distinct app IDs across seven queries on 30 November 2026. The [screened storefront catalog](apple-storefronts.json) retains 271 relevant or adjacent listings. Each record carries an App Store ID, publisher, version, minimum OS reported by the API, storefront, currency, upfront price, query and listing URL. Separate editions can have separate IDs. A Mac-store search can return an iOS app that runs on Apple silicon. A zero download price only establishes what it costs to install.

The search used the US Mac storefront for “demo video”, “screen studio”, “screen recorder” and “cursor spotlight”, US and India software storefronts for “screen recorder”, and Japan's Mac storefront for “画面収録”. Each request asked for up to 100 results. Results were deduplicated by ID, retaining the first storefront in that order. Capture utilities, device frames, pointer overlays and demo editors were eligible. Unrelated audio recorders, mouse jigglers, security cameras and general utilities were screened out. Some lookalike titles have different publishers. The follow-up pass found in-app purchase sections for 67 listings and no such section on 37 pages. It could not verify 167 pages, including rate-limited requests. Those purchase details remain unknown. The inventory does not equate those with free unrestricted exports. [Example discovery query](https://itunes.apple.com/search?term=demo%20video&entity=macSoftware&country=us&limit=100)

## Specialist listings worth examining first

| Product | Behavior and a constraint that changes the demo |
|---|---|
| TapZoom | Imports existing portrait or landscape footage. Trims and speed edits carry zoom keyframes, ripples and captions along. MP4 offers 1080p at 30 or 60 fps; HEVC alpha allows compositing. The bundled eight-second sample permits repeated exports. One new render of personal footage is free, and the same rendered file can be saved again. The US storefront showed a $9.99 lifetime unlock. [Listing](https://apps.apple.com/us/app/id6837194622) |
| Encadro | Drop a recording onto an iPhone or MacBook frame, then draw focus moves and tap feedback on a timeline. Six easing choices include overshoot. Its App Store mode removes the frame, exports a constant 30 fps with stereo audio and warns about clips outside 15–30 seconds. The US app was $3.99 upfront. [Listing](https://apps.apple.com/us/app/id6799557667) |
| Control | Places recordings or screenshots in a template or on a blank canvas. Promo clips can fade up from black and back to black. The listing specifies a 40-second video ceiling. [Listing](https://apps.apple.com/us/app/id6821850461) |
| Vaiya | On Mac, the automatic director considers clicks, drags and notifications. An author can turn individual zoom pins off, follow the pointer, freeze the focus at the pointer's location or choose a fixed point. Pointer representation and presenter-bubble placement remain editable. [Listing](https://apps.apple.com/us/app/id6821765652) |
| Animock | Maps videos to device displays. Device pose, display fit and cutouts can be edited independently. The maker advertises up to 4K video on iPhone/iPad and 8K on Mac, and coding-agent creation, review and export on Mac. Pro is sold by subscription or lifetime purchase. [Listing](https://apps.apple.com/us/app/id6471911398) |
| Dummo | Adds taps to a recording, wraps it in a frame and animates the canvas. The paid tier includes watermark removal, custom fonts and stickers, and Claude editing on Mac. Its US description lists a $14.99 lifetime option. [Listing](https://apps.apple.com/us/app/id6779711252) |
| DemoHero | Captures a screen, camera and voice together. Move a square or circular presenter during the take. Free recording has no stated length ceiling and exports at 720p; Pro adds 1080p and 4K. The advertised lifetime option is $49.99. [Listing](https://apps.apple.com/us/app/id6809231297) |
| LaunchCut | Turn screenshots and clips into a timed video or a clickable HTML prototype. Give each screen a focal point and hold duration. Free includes standalone HTML and branded video; paid unlocks hosted publishing, App Store preview and clean video export. [Listing](https://apps.apple.com/us/app/id6761860365) |
| Zella | Processes a narrated recording on-device: removes fillers, captions speech and applies zooms. Free editor exports have no watermark. New installs receive seven days of Pro and a one-time purchase unlocks Pro tools. Two language models require an optional download. [Listing](https://apps.apple.com/us/app/id6802100098) |
| Recfly | Records a chosen Mac window even when it moves or is covered. The recording can be paused and trimmed. Pro unlocks 2K/4K, pointer substitution, click rings, watermark removal and voice isolation. [Japanese listing](https://apps.apple.com/jp/app/id6821608317) |

## Effects a user can add before recording

A live overlay can produce a convincing demo through an ordinary recorder. Whether the overlay is captured depends on whether the recorder takes the full composited screen or only an application window. Test that combination with the actual capture backend. A visible pointer effect baked into pixels also limits what can later be recolored or removed.

| Tool | Behavior and constraint |
|---|---|
| Mouseposé | A shortcut dims the desktop except for a circular area that follows the pointer. Radius, dim intensity and entrance/exit animation are configurable. It can also display keystrokes and clicks. Trial and one-year plan advertised. [Boinx](https://boinx.com/mousepose/) |
| Presentify | Live cursor rings, squircles or diamonds, independent left/right click effects, whiteboard, magnifier and marks that erase after a chosen delay. Available through Mac App Store, Setapp and direct distribution. [Maker](https://presentifyapp.com/) · [Store](https://apps.apple.com/us/app/id1507246666) |
| ZoomIt | Hotkeys enter zoom, drawing and recording modes. A demonstrator can pan while zoomed, change pen width and draw over the zoomed screen. Windows supports pen and touch; Microsoft links separate Mac and PowerToys distributions. [Microsoft](https://learn.microsoft.com/en-us/sysinternals/downloads/zoomit) |
| KeyCastr | Display command keys, modified keys or all keystrokes, optionally including clicks. Mac input-monitoring permission is required. An agent planning an instructional shortcut sequence can choose how much typed input becomes visible. [Upstream](https://github.com/keycastr/keycastr) |
| Gifski | An export-stage utility for loops. The CLI accepts frame rate and width; some builds need decoded PNG frames as input. There are free GUI builds and separate terms for incorporating the encoder into closed software. [Maker](https://gif.ski/) |

## GitHub repository discovery

Six repository-description searches returned 114 distinct repositories. The [screened repository catalog](github-discovery.json) contains 104 leads after removing unrelated examples. It supplements the [license and capabilities review](free-and-open.md), which checks individual README and license files at pinned revisions. A repository can occur in both datasets. Public visibility and GitHub's automatic license detection alone do not establish reuse rights for assets, release binaries or services.

The queries below used the GitHub repository search API with the first 30 results sorted by stars. This deliberately samples both popular utilities and new entrants that use specialist terms. The JSON's topic labels indicate terms present in the maker's description. Empty labels, missing licenses and unspecified limits remain unresolved. No installation or release check was made for this discovery list.

```text
"screen studio" "screen recorder" in:description
"screen recordings" "demo" in:description stars:>3
"demo videos" "agent" in:description stars:>2
"screen recorder" "zoom" in:description
"screen recorder" topic:screen-recorder stars:>80
"terminal recorder" in:description stars:>50
```

For example, ZoomArc describes a Windows recorder with click-triggered zoom, Wayzoom targets Hyprland, and Reelbird targets a Mac recording-to-sharing workflow. Tabretake starts from repeatable browser steps, and Ciak exposes recorded footage to an agent for editing. Each points to a different constraint worth checking in a full review: input-event availability, display server, share-link dependency, ability to replay a journey and how edits survive a new render. [ZoomArc](https://github.com/prashantGit24/ZoomArc) · [Wayzoom](https://github.com/BecerraHector/wayzoom) · [Reelbird](https://github.com/btahir/reelbird) · [Tabretake](https://github.com/gnawbit/tabretake) · [Ciak](https://github.com/nicoloboschi/ciak)
