# Wrap a frame around two curves

`draw_ribbon(canvas, texture, top, bottom, *, shade=None)` paints a texture into a writable NumPy RGB canvas. Both images use three uint8 channels in RGB order. It modifies the canvas in place. Use `open_clip(...).frame_at(t)[:, :, :3]` to get the texture from a recording.

```python
import numpy as np
from stillloom_video.ribbons import draw_ribbon

u = np.linspace(0, 1, 48)
top = np.column_stack((80 + 850*u, 180 + 95*np.sin(2*np.pi*u + time)))
bottom = top + np.column_stack((12*np.sin(np.pi*u), 70*np.cos(2*np.pi*u)))
lighting = .65 + .45*(1 + np.cos(2*np.pi*u))/2
draw_ribbon(canvas, source_rgb, top, bottom, shade=lighting)
```

Each row of `top` and `bottom` describes one station in canvas pixels. The texture runs from left to right along the stations and from top to bottom between each pair of rails. Shade values from 0 to 2 multiply brightness along the texture. Increase the number of stations to describe tighter curves. The renderer draws convex sections with a perspective transform and divides twisted sections into triangles. It clips coverage to the canvas and supersamples the silhouette.

Later stations paint over earlier ones. For a knot, split the source strip into short matching sections and submit the sections in depth order. The editable [Pull the Thread program](../launch/product-hunt/pull_the_thread.py) uses this technique. Run `stillloom-video start weave -o cut` to get the program, its footage and score. The returned preview call lets an agent inspect the geometry before rendering the movie.
