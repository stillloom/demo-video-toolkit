# Stillloom Video launch kit

[Watch the launch film](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.3.0/stillloom-launch.mp4) · [Download the media kit](https://github.com/stillloom/demo-video-toolkit/releases/download/v0.3.0/product-hunt-kit.zip) · [Read the draft listing](listing.md)

The kit contains a horizontal H.264 film with sound, independently composed vertical and square teasers, an English WebVTT track, a square thumbnail, three gallery images and draft maker copy. The gallery shows how an agent edits a recording, draws a scene from code and delivers multiple aspect ratios. [Gallery files](media) · [Film source](film.py) · [Gallery source](gallery.py)

Rebuild the horizontal film from a clone with `python launch/product-hunt/film.py -o film.mp4`. To regenerate the gallery, run `python launch/product-hunt/gallery.py`. Install the toolkit and FFmpeg first. The default build uses the bundled recording. Pass `--recapture` when you want a fresh Chromium take.

## Using the assets

Use `media/thumbnail.png` for the listing logo. The numbered gallery images are in viewing order. The movie is the master for an external video host. Preview the hosted link in the Product Hunt editor before scheduling. The copy file contains the product name, tagline, description, pricing and first maker comment.

The thumbnail measures 240 × 240 and the gallery images measure 1270 × 760, following Product Hunt’s launch guide. The listing uses the public repository as the product URL. Maker accounts, the hosted video link and the launch date are selected at submission. [Product Hunt’s page-building guide](https://help.producthunt.com/en/articles/17834537-4-build-your-product-page)


## Social teasers

The vertical and square cuts open on the brief, show the click and its confirmation, and close on the repository link. The vertical edit places the caption above the bottom controls. Rebuild both from a clone with `python launch/product-hunt/teasers.py -o teasers`.
