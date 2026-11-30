# Four ways to bring a product screen into view

A laptop opening, a tilted webpage, and a camera following a cursor can all reveal the same UI. The differences show up in *when the UI becomes readable*. Mockupflo withholds the screen behind a physical lid. Kite establishes the screen shape, then jumps straight to a detail. Screenify holds one oblique composition while the headline changes, then gives two buttons separate close-ups. Dina lets the page navigation continue while the view changes scale. These observations come from five first-party files retrieved on 2026-11-30. [Mockupflo](https://mockupflo.com/) · [Kite](https://kite.video/) · [Screenify Studio](https://www.screenify.studio/) · [Dina](https://www.dina.so/)

## Kite — establish the plane, then cut to the interaction

The weather demo alternates between the editor and its output. At 18 s the pointer is over device choices, and by 22 s the weather recording sits inside a laptop in the preview. At 32 s the enlarged output shows the keyboard projecting toward the right. By 33 s the laptop faces the viewer and its base sits symmetrically under the display. The later cinematic-style example uses the desktop recording itself as a tilted plane. At 41.50 s its four corners, read clockwise from upper left on a 240 × 135 reduction, are approximately (62,22), (199,4), (186,132), (45,113), within about two reduced pixels. The right edge is visibly taller than the left. The pointer and weather window share the tilted surface. [Kite demonstration, 16–50 s](https://kite.video/new-samples/kite-zoom.mp4)

At **41.967 s**, frame 1259 replaces that wide composition with a close crop of the weather grid. The mean absolute change across decoded RGB channels jumps from 0.52 levels on the preceding frame to 97.69, then falls to 2.09. At 45 s the enlarged pointer is over the foreground weather panel. By 47 s enough surrounding desktop is visible to locate that panel again. The jump matters for reproduction: interpolating through all intermediate scales would add motion that the published cut omits. The clip demonstrates a preset inside an edited presentation, so its timing includes the maker’s edit. [Kite demonstration](https://kite.video/new-samples/kite-zoom.mp4)

## Mockupflo — reveal the glass before moving in

At 0 s the closed silver laptop occupies the lower-right portion of a landscape frame. At 1.50 s the lid is low enough for the keyboard to be visible and the screen face is still nearly edge-on. At 2 s the trading interface is legible at an oblique angle. By 2.27 s the top edge is close to the frame boundary. The view settles back slightly through 4 s. At **4.900 s** it cuts to a much more frontal, tighter view. The green control stays on the right of the trading interface as the frame slowly tightens until the end. [Lid reveal, 7.50 s](https://assets.mockupflo.com/landing/made/lid-hero.mp4)

| Time (s) | Green control, bounding box (x, y, width, height) in 1280 × 720 |
|---:|---|
| 2.00 | 976, 350, 120, 14 |
| 2.50 | 876, 290, 108, 21 |
| 4.00 | 832, 306, 106, 20 |
| 5.00 | 916, 290, 166, 24 |
| 7.467 | 934, 284, 178, 28 |

The control moves 144 px left between 2 and 4 s while its projected height increases from 14 to 20 px. A scale change alone cannot explain both its changing proportions and its path. The framing change at frame 147 produces a mean RGB difference of 28.76, against 0.79 immediately before it. The quieter movement after the cut adds only 12 px to the control’s width from 5 s to the last frame. [Measured source](https://assets.mockupflo.com/landing/made/lid-hero.mp4)

## Screenify Studio — compare two exports of the same page

Both hero files run for 307 frames at 30 fps. In the before file, the main orange button stays at (1038,1398), size 482 × 102, at every sampled time from 0 to 10 s. The rotating headline changes above it. The after file opens with the same button bounds, lowers the page against a purple patterned surround, then tips one side toward the viewer. At 2.50, 3.00 and 4.00 s the orange button’s top-left stays at (991,1370) with width 599–600 px, even as the headline changes. This gives the copy time to register while the composition holds. [Before](https://videos.screenify.studio/videos/hero/hero-before.mp4) · [After](https://videos.screenify.studio/videos/hero/hero-after.mp4)

The two orange targets serve different purposes. At 6 s the upper navigation button, “Download Free,” has bounds (1340,229,774,229). At 7 s the main “Make my next demo” button occupies (659,817,1401,319). It swells and softens until its orange region spans 1830 px at 8 s, about 3.8 times its width in the before file. By 9 s it has travelled near the top, exposing the purple surround below. At 10 s its bounds match the opening frame again. A tracker keyed only to the largest orange patch would silently switch targets at 6 s. Comparing the labels against the before file resolves the ambiguity. [Before](https://videos.screenify.studio/videos/hero/hero-before.mp4) · [After](https://videos.screenify.studio/videos/hero/hero-after.mp4)

## Dina — let the page change inside a moving view

The opening crop contains navigation text and the tops of gallery cards. Around 2–3.5 s the view withdraws enough to show three columns, their captions, and the page boundary. Around 4–5 s the thumbnails give way to pale placeholders with the pointer still visible. From about 6 s a new close-up carries the dark horizontal strip beneath the browser chrome down through the composition. Later it holds near mid-frame while content below remains partly cropped. The quiet background above the tilted browser makes the reveal legible even where the page itself is mostly white. [3D scenes demonstration](https://www.dina.so/Videos/3DScenes.mp4)

At the central column (x = 960), the dark strip occupies y = 263–292 at 6 s, 403–437 at 8 s and 557–594 at 10 s. Its upper edge travels 294 px, about 27% of frame height, in four seconds. From 11 to 15 s it moves only from y = 604 to 608, while its apparent thickness increases from 63 to 73 px. This gives a measurable end condition for a similar shot: a nearly stationary anchor can coexist with changing perspective elsewhere. [Measured source](https://www.dina.so/Videos/3DScenes.mp4)

## What the editors expose

Published US-dollar offers observed on the study date. Export limits below come from the makers’ materials. Test footage came from their public sites, and no paid export or checkout was exercised.

| Product | Author controls | Price and delivery |
|---|---|---|
| Kite | Cursor-follow zooms, device selection, transition thumbnails and one-click cinematic styles appear in the demo. | Free unlimited watermarked exports. Homepage lists Pro at $40/month billed yearly and Team at $55/seat/month billed yearly, minimum three seats. Maker’s comparison lists up to 4K, MP4 and WebM. [Plans](https://kite.video/) · [Export comparison](https://kite.video/compare/screen-studio) |
| Mockupflo | Orbit or manually place the camera, set depth of field, use a template or animate keyframes. Device and lighting belong to the 3D scene. | Free watermarked video to 720p30. Pro at $7/month, $70/year or $199 once unlocks unwatermarked video up to 4K60. Browser renders MP4 or WebM. [Product, controls and plans](https://mockupflo.com/) |
| Screenify Studio | Frame a recording inside a single device or a multi-device scene. Project exports can retain the authored stage and camera moves. | Free tier includes watermarked output. The site advertises $119/year, $149 once with one year of updates, or $249 once with lifetime updates. Pro includes watermark-free 4K. The CLI documents MP4 export. [Mockups](https://www.screenify.studio/docs/editing/mockups) · [Export](https://www.screenify.studio/docs/cli/record-and-export) · [Pricing](https://www.screenify.studio/) |
| Dina | Automatic or manual zoom, perspective presets, camera position, distance, roll and depth blur. | $58 displayed per device for the lifetime Mac license, including updates. Up to 4K60 MP4, plus an option to export the cursor separately for compositing. [Controls and price](https://www.dina.so/) · [Export options](https://www.dina.so/vs/screen-studio-alternative) |

## Reproducing the measurements

The following SHA-256 digests identify the downloaded MP4 bytes. Media and inspection images stayed in temporary storage. Each link goes directly to the maker-hosted file.

| Sample | Width × height · frames · fps | SHA-256 |
|---|---|---|
| [Kite zoom](https://kite.video/new-samples/kite-zoom.mp4) | 1920 × 1080 · 1912 · 30 | `23826ece4dc267a791facd9693d94a6c1849d99850f6f3e6fff8e9c3d85dca5f` |
| [Mockupflo lid](https://assets.mockupflo.com/landing/made/lid-hero.mp4) | 1280 × 720 · 225 · 30 | `8f6994489418a4cd176554ab36d36968d6ab1585ac092b1d25a54cdd065bc0f1` |
| [Screenify before](https://videos.screenify.studio/videos/hero/hero-before.mp4) | 2620 × 1702 · 307 · 30 | `45e2b6aa2e627015fe4c03071d65257e69deb9916a29ea239be1bbf42ec29200` |
| [Screenify after](https://videos.screenify.studio/videos/hero/hero-after.mp4) | 2620 × 1702 · 307 · 30 | `d0cb4d966739dcae148f9bc8840322a63f48b1d56ed452e635535a0af1d0a0b6` |
| [Dina 3D scenes](https://www.dina.so/Videos/3DScenes.mp4) | 1920 × 1080 · 921 · 60 | `39e93f0cdacc28da6561fad4b64c58d252b7b5a82f33072d2065f115a4775edb` |

FFprobe supplied frame count, dimensions and rate. OpenCV decoded indexed frames, with frame zero at time zero. Coordinates start at the upper left. Boxes enclose the largest 8-connected component satisfying the following tests on decoded 8-bit RGB, using signed arithmetic. Mockupflo green used G > 100, G − R > 60 and G − B > 30. Screenify orange used R > 170, 35 < G < 140, B < 85 and R − G > 90. Dina used the continuous run of grayscale values below 115 through the identified strip at x = 960. The Kite corners are manual estimates. Frame differences average absolute per-channel differences across all pixels, on a 0–255 scale.

These are projected positions in compressed promotional footage. Thresholds measure the visible colored fill and shift with blur, shading and compression. A single rendered view cannot uniquely recover camera focal length, object motion, easing parameters or the click that triggered a move. The paired Screenify files control for the underlying page layout. For the other products, attribution to a particular editor setting depends on what the maker explicitly shows.
