# Take One

A 42-second launch film for Stillloom Video. 16:9, 1920×1080, with a 9:16 cut made from the same footage.

## The idea

Most people with a product already have a demo recording. It's long, they clicked around, and they never posted it. This film starts with one of those recordings and gives it to the coding agent the person already uses. The person gives one note, and ten seconds of the agent’s roughly 20-second edit play.

The only footage is a real person's product, a real Claude Code session and the file the agent really rendered. There's no voice-over, music bed or feature cards. The prompts on screen carry the dialogue. Viewers who know Claude Code will recognise the terminal. Everyone else can follow the before and after.

### Why the earlier films felt artificial

- `stillloom-launch.mp4` (30 s, 1920×1080) narrates a list of features ("Draw every frame in code", "One edit in three formats") over a mock "Weekly summary" settings page built for the demo.
- `pull-the-thread.mp4` (18 s, 1280×720) is a crafted abstraction. A browser "loom" made for the film becomes a copper knot. It doesn't show anyone's product or anyone's problem.

Both are props. This film is built from one real take, so nothing in it is made for the camera.

## Casting the take (decide before anything is shot)

The take must be **a real product's existing screen recording**: the founder's own product, or one early user's with written permission. Do not build a demo app, and do not re-record to make the take look worse.

A good take:
- Is at least 90 seconds long and contains one action with a visible result, such as a button press that leads to a chart, an export or a sent message.
- Has the dead time real takes have, such as a loading wait or a wrong click, *if it really happened*. If the take is clean, it still works: the long running time makes the point.
- Has the system cursor visible and mic audio of the trackpad or keyboard if possible. Recording with QuickTime File › New Screen Recording, with the mic on, is enough.

Fill in these three slots everywhere below:
- `[PRODUCT]`: the product's name, as it appears in the end credit
- `[ACTION]`: the one thing the person does, in their own words (for example "click Export")
- `[RESULT]`: what appears (for example "the PDF preview")

## The cut

| Time | Picture | Sound | On screen |
|---|---|---|---|
| **0:00–0:06**<br>THE TAKE | The raw take, full frame and unedited at real speed, starting just before `[ACTION]`. The cursor moves to the control, hesitates and clicks. Whatever really happens follows (a wait or a wrong turn). At 0:04 the playhead is dragged across the whole take in one gesture so the viewer sees its length. | The take's own audio: trackpad and room tone. No music. | Bottom left, small mono type: `take.mov  0:12 / 2:47`, showing the file's real elapsed time and real duration. Nothing else. |
| **0:06–0:12**<br>THE ASK | Hard cut to Claude Code in a terminal, cropped to the input box and the last few lines so the text fills the frame. Enter the shot with the real prompt already composed. Hold it for reading and show the person pressing Return at real speed. | Real keystrokes recorded on a phone mic beside the keyboard. Silence under them. | The typed prompt, exactly:<br>`take.mov is a recording of [PRODUCT]. Cut it to about 20 seconds around the moment I [ACTION] and [RESULT] appears. Skip the waiting. Before you render, save the frame where [RESULT] lands and open it for me.` |
| **0:12–0:14**<br>THE WORK | The agent's tool calls scroll by: the real output, shown at real speed for 1 s, then a hard cut to the reply. | Keys stop. Room tone. | Top right, small mono: `+3 min` (the real elapsed time removed by the cut).<br>The agent's reply, **as captured**. The beat needs only a timestamp and a file name. Use whatever the agent actually wrote. |
| **0:14–0:18**<br>THE FRAME | Preview opens the frame the agent saved and fills most of the screen. Hold. The camera doesn't move. Let the viewer look at the frame the way the person does. | **Silence**, with no room tone, for the 4 s. The end card echoes this silence. | None. |
| **0:18–0:23**<br>THE NOTE | Back to the terminal with the note already typed. Hold on the note and show Return. This is the heart of the film: the person's taste overrides a reasonable first try. | Keystrokes. | Exactly:<br>`Don't zoom in so far, keep the sidebar so it looks like the real app. And hold on [RESULT] for two seconds.` |
| **0:23–0:26**<br>THE SECOND FRAME | `+1 min`, then the revised frame opens in Preview. The person presses ⌘W. Hard cut to the terminal, with the final instruction in the input box. Show Return. | One trackpad click and keys. | `Good. Render it, and a vertical one.` |
| **0:26–0:36**<br>THE EDIT | The agent's actual `demo.mp4`, inserted from the file at full quality (not screen-captured), full frame for 10 s, from just before `[ACTION]` through the hold on `[RESULT]`. | The rendered file's own audio, with no sweetening. If the agent added nothing, it's the take's clicks. | None. |
| **0:36–0:38**<br>THE FOLDER | Finder in list view with the Duration column turned on, showing the working folder unedited. | One room-tone breath. | The actual file list, for example: `take.mov 2:47` · `edit.json` · `frame-0014.png` · `demo.mp4 0:20` · `demo-vertical.mp4 0:20` |
| **0:38–0:42**<br>END CARD | A cream card in the serif type from the *Pull the Thread* title card. It cuts in, holds and has no animation. | Silence. | **Stillloom**<br>Your coding agent can edit the video too.<br>Open source. Runs on your machine.<br>`github.com/stillloom/demo-video-toolkit`<br><br>Small, bottom left: `Footage: [PRODUCT], used with permission.` |

The running time is 42 s. If the take's dead time is very short, trim THE TAKE to 0:05 rather than slowing anything down.

### What the viewer should take away

I already have the recording. I can say what I want in plain words, see a frame before committing, overrule it, and end up with files on my own machine.

## How to get the shots

Everything except the end card is captured once, in a single real session. Record continuously and select in the edit.

1. **Set up the screen.** Use a 1920×1080 or 2560×1440 display, the terminal at 22–24 pt with about 90 columns, one consistent terminal theme, and notifications off. Put `take.mov` alone in a fresh folder with Finder's Duration column turned on.
2. **Install.** Run `/plugin marketplace add stillloom/demo-video-toolkit` and `/plugin install stillloom-video@stillloom` in Claude Code *before* recording, then start a fresh session in the folder. The install happens off camera.
3. **Record the session.** Use QuickTime screen recording or `stillloom_video.desktop.record_desktop(output=Path("session.mp4"), duration=1200, fps=30)`. Separately, record a phone voice memo beside the keyboard for keystrokes. Clap once on camera to sync.
4. **Type the two prompts above verbatim**, with the slots filled. Don't coach the agent and don't retry for a better answer. If the session fails or the frame is unusable, fix the cause and reshoot the whole session from the start. Never stitch takes together or edit the agent's text.
5. **If the first frame is already good**, still give the note if it's genuinely true (most automatic zooms do crop the context). If it isn't true, write a different one-line note the person actually means. The film needs one honest correction, not a scripted one.
6. **Get the deliverable.** Copy the agent's real `demo.mp4` and `demo-vertical.mp4` out of the folder. These files appear in THE EDIT and in the 9:16 cut.
7. **Make the end card** as a single still with Stillloom: a JSON composition (`docs/composition.md`) rendered to a PNG. Reuse the fonts and colours from `launch/product-hunt/thread_poster.py`.

### Assembling the film

- Assemble with Stillloom's sequence (`docs/sequence.md`). Crop the terminal and Preview by applying a fixed `cover` camera with `scale` about 1.6 to the session recording (`docs/camera.md`), so the prompts read on a phone. Use hard cuts throughout, no transitions, and no camera moves except that fixed crop.
- The `take.mov 0:12 / 2:47` and `+3 min` labels are overlays (`docs/overlays.md`). Their numbers must match the real files and the real removed time.
- For the 9:16 cut, use the same beats. Crop the terminal to the input box. THE EDIT uses the agent's own `demo-vertical.mp4`, not a reframe of the horizontal film.
- Captions (`take-one.vtt`) contain only the two prompts, the agent's captured reply and `[silence]` for THE FRAME. They're needed because Product Hunt autoplays muted.

## Rules for this film

- Nothing on screen is written after the fact. The only authored text is the end card and the two time labels.
- Elapsed time is always marked when it's removed (`+3 min`). Typing may be trimmed but never sped up or faked.
- No voice-over, music, feature names, CLI command montage or Stillloom output other than what this one session produced.
- If the person typing is visible at any point, it's their hands only. The film is about their note, not their face.

## Existing material vs. planned capture

**Already exists (inspected):**
- `pull-the-thread.mp4`: 18 s, 1280×720, stereo score and captions. Its cream serif title card is the only element reused, as type and colour.
- `stillloom-launch.mp4`: 30 s, 1920×1080. It uses the mock "Notification settings / Weekly summary" page from `examples/settings-demo.mp4`. **Nothing from it is reused.**
- The toolkit features the session relies on exist and are documented: importing a local recording, cut, sequence speed-up and hold, camera zoom, frame preview to PNG, render, and vertical delivery (`README.md`, `docs/camera.md`, `docs/agents.md`, `docs/social.md`).

**Must be captured (does not exist yet):**
- A real product take and permission to use it, the full recorded Claude Code session, a keystroke audio track, the agent's real `demo.mp4` and `demo-vertical.mp4`, the Finder shot and the end-card still.
- The agent's reply text and the frames it returns are unknown until the session runs. This script fixes only what they have to show (a timestamp, a frame file and a revised frame), not what they say.
