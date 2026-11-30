# Export for social platforms

Use `stillloom-video profiles` to see the installed dimensions. Every profile is a local canvas choice. Upload eligibility also depends on the destination and the content.

| Profile | Canvas | Typical use |
|---|---:|---|
| `instagram-reels`, `tiktok`, `youtube-shorts`, `instagram-story` | 1080 × 1920 | Full-screen vertical |
| `youtube-horizontal` | 1920 × 1080 | Standard horizontal video |
| `square` | 1080 × 1080 | Square feed |
| `instagram-feed` | 1080 × 1350 | 4:5 portrait feed |
| `youtube-4k` | 3840 × 2160 | UHD horizontal master |
| `ultrawide` | 2560 × 1080 | Wide display |
| `portrait`, `landscape` | 720 × 1280, 1280 × 720 | Smaller review files |

## From a finished movie

```sh
stillloom-video deliver master.mp4 -o social
stillloom-video export master.mp4 --profile youtube-shorts --fit cover --focus .73 .4 -o short.mp4
stillloom-video export master.mp4 --width 1440 --height 900 --fit contain --background '#151c23' -o display.mp4
```

The default batch creates named MP4s for Instagram Reels, TikTok, YouTube Shorts, horizontal YouTube and square. Change the list with `--profiles youtube-horizontal instagram-feed square`. Identical outputs share an encode and are delivered as independent files. The directory includes a portable manifest. MP4 exports use H.264, with AAC for sources that have audio. The source frame rate is preserved unless you set `--fps`.

Use `contain` to keep the entire frame and pad the spare area. Use `cover` to fill the frame, then set `--focus X Y` to place the crop around a point in the source. Coordinates run from 0 to 1. A fixed crop works for a stationary subject. For an interaction that crosses the screen, direct the camera on the editable shot.

Fixed canvases support MP4 and WebM. To deliver a GIF, WebP or poster at the same aspect, export it from the reframed movie. A YouTube Shorts export longer than three minutes keeps its full edit. The batch manifest flags the duration so the agent can choose a cut. YouTube describes square or vertical videos of up to three minutes as eligible Shorts. [YouTube Shorts guidance](https://support.google.com/youtube/answer/15424877) · [YouTube encoding guidance](https://support.google.com/youtube/answer/1722171) · [TikTok creative playbook](https://ads.tiktok.com/business/library/SMB_Creative_Playbook_External.pdf)

A batch can also use different creative edits. If your vertical cut has a shorter introduction and repositioned titles, select it for the relevant destinations while the other formats use the main edit.

```sh
stillloom-video deliver master.mp4 -o social-final \
  --variant tiktok=vertical.mp4 --variant youtube-shorts=vertical.mp4 --variant instagram-reels=vertical.mp4
```

## From editable source

![The same orbital graphic with its title on the left in the horizontal edit and below the subject in the vertical edit](../examples/signal-layouts.jpg)

[Download the five rendered examples with their manifest](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.3.0/social-exports.zip).


```sh
stillloom-video reframe examples/weekly-launch.json --profile instagram-reels -o vertical-shot.json
stillloom-video render vertical-shot.json -o weekly-reels.mp4

stillloom-video adapt examples/signal.json --profile youtube-shorts \
  --overrides examples/signal-vertical.overrides.json -o vertical-design.json
stillloom-video compose vertical-design.json -o signal-short.mp4
```

`reframe` keeps the screen-demo timeline editable and uses the zoom and spotlight targets to choose a window crop. The four full-screen social profiles also place canvas captions inside an editable `safeRect` at `[0.07, 0.12, 0.78, 0.66]`. Existing caption bounds take precedence. `adapt` fits a general composition to a new canvas. Its optional overrides let you move the headline, resize the subject or replace layer keyframes specifically for that output. HTML scenes receive the requested viewport and can use media queries. Python scenes can choose their own layout from the canvas dimensions. [Layer override reference](artboard.md)

## Check titles against viewer controls

```sh
stillloom-video safe-area short.mp4 --at 2.1 --margins .07 .12 .15 .22 -o review.png
```

The four numbers reserve fractions of the left, top, right and bottom edges. Review the actual frame with the matte visible. The resulting PNG and pixel rectangle are inspection aids. The default margins are Stillloom editorial defaults. Platform overlays vary with the device, account, caption length and placement. The original export stays clean.
