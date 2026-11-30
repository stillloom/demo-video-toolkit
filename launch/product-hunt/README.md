# Stillloom Video launch kit


**Pull the Thread** is the 18-second launch film. A real interaction with a browser instrument unravels into a trefoil knot, casts a scissor-shaped shadow, separates into three playing prints and turns over to reveal the title. A stereo score follows the tension and release. The portrait cut has its own camera framing and print layout.

[Watch the film](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.4.0/pull-the-thread.mp4) · [Portrait cut](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.4.0/pull-the-thread-portrait.mp4) · [Download launch kit](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.4.0/product-hunt-kit.zip) · [Draft listing](listing.md)

From a checkout with the toolkit installed, run `python launch/product-hunt/pull_the_thread.py -o film.mp4`. Add `--aspect portrait` for the phone cut. The [browser instrument](loom-instrument.html), capture recipe, recorded take, frame program and [original score](thread_score.py) are included. The [weave recipe](weave.recipe.json) exposes the source, print title, ink and strip count.

To give an agent its own editable copy from the installed wheel, run `stillloom-video start weave -o my-film`. To preview the knot, run `stillloom-video recipe my-film/weave.recipe.json --frame film --at 7 -o knot.png`. Render with `stillloom-video recipe my-film/weave.recipe.json --bind source=/path/to/take.mp4 -o delivery`.

Run `python launch/product-hunt/thread_poster.py film.mp4` to build the cover from the finished picture. Place the two MP4s together as `pull-the-thread.mp4` and `pull-the-thread-portrait.mp4`, then run `python launch/product-hunt/package_kit.py DIRECTORY` to verify both masters and assemble the kit.

The original 30-second walkthrough and supplementary product gallery remain available in the [previous launch kit](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.3.0/product-hunt-kit.zip).
