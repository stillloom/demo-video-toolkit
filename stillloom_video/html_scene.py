"""Deterministic HTML/CSS/SVG/Canvas/WebGL frame renderer backed by headless Chromium."""

from __future__ import annotations

import hmac
import http.server
import math
import mimetypes
import os
from pathlib import Path
import secrets
import threading
from typing import Any
from urllib.parse import quote, unquote, urlsplit

import cv2
import numpy as np

from .project import MAX_DIMENSION

_TOKEN_HEADER = "X-Stillloom-Token"
_DEFAULT_LOAD_TIMEOUT_MS = 30_000

_MIME_OVERRIDES: dict[str, str] = {
    ".css": "text/css; charset=utf-8",
    ".gif": "image/gif",
    ".htm": "text/html; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".jpeg": "image/jpeg",
    ".jpg": "image/jpeg",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".otf": "font/otf",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ttf": "font/ttf",
    ".wasm": "application/wasm",
    ".webp": "image/webp",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}

_INIT_SCRIPT = """(() => {
  const tracked = new Set();

  if (typeof Element !== "undefined" && Element.prototype && typeof Element.prototype.animate === "function") {
    const origAnimate = Element.prototype.animate;
    Element.prototype.animate = function stillloomAnimate(...args) {
      const anim = origAnimate.apply(this, args);
      if (anim) tracked.add(anim);
      return anim;
    };
  }

  const injectPauseStyle = () => {
    const parent = document.head || document.documentElement;
    if (!parent || document.querySelector("style[data-stillloom-pause]")) return;
    const style = document.createElement("style");
    style.setAttribute("data-stillloom-pause", "");
    style.textContent = "*, *::before, *::after { animation-play-state: paused !important; }";
    parent.appendChild(style);
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", injectPauseStyle, { once: true });
  } else {
    injectPauseStyle();
  }

  const collectAnimations = () => {
    if (typeof document.getAnimations === "function") {
      for (const anim of document.getAnimations({ subtree: true })) {
        tracked.add(anim);
      }
    }
    return tracked;
  };

  const pauseAll = () => {
    injectPauseStyle();
    for (const anim of collectAnimations()) {
      const target = anim.effect && anim.effect.target;
      if (target && target.isConnected === false) {
        tracked.delete(anim);
        continue;
      }
      if (anim.playState === "idle") continue;
      try {
        anim.pause();
      } catch {}
    }
    for (const svg of document.querySelectorAll("svg")) {
      try {
        if (typeof svg.pauseAnimations === "function") svg.pauseAnimations();
      } catch {}
    }
  };

  const seek = (timeSeconds) => {
    injectPauseStyle();
    const tMs = timeSeconds * 1000.0;
    for (const anim of collectAnimations()) {
      const target = anim.effect && anim.effect.target;
      if (target && target.isConnected === false) {
        tracked.delete(anim);
        continue;
      }
      if (anim.playState === "idle") continue;
      try {
        anim.pause();
        anim.currentTime = tMs;
      } catch {}
    }
    for (const svg of document.querySelectorAll("svg")) {
      try {
        if (typeof svg.pauseAnimations === "function") svg.pauseAnimations();
        if (typeof svg.setCurrentTime === "function") svg.setCurrentTime(timeSeconds);
      } catch {}
    }
  };

  const awaitAssets = async () => {
    if (document.fonts && document.fonts.ready) {
      try {
        await document.fonts.ready;
      } catch {}
    }
    const imgs = Array.from(document.images || []);
    await Promise.all(
      imgs.map((img) => {
        if (img.loading === "lazy" && !img.complete) return Promise.resolve();
        if (!img.currentSrc && !img.getAttribute("src")) return Promise.resolve();
        if (img.complete) {
          if (img.naturalWidth > 0 && typeof img.decode === "function") {
            return img.decode().catch(() => {});
          }
          return Promise.resolve();
        }
        return new Promise((resolve) => {
          const finish = () => resolve();
          img.addEventListener(
            "load",
            () => {
              if (typeof img.decode === "function") {
                img.decode().catch(() => {}).finally(finish);
              } else {
                finish();
              }
            },
            { once: true }
          );
          img.addEventListener("error", finish, { once: true });
        });
      })
    );
  };

  const nextPaint = () =>
    new Promise((resolve) => {
      requestAnimationFrame(() => resolve());
    });

  Object.defineProperty(window, "__stillloom", {
    value: Object.freeze({ pauseAll, seek, awaitAssets, nextPaint }),
    configurable: false,
    enumerable: false,
    writable: false,
  });
})();
"""

_PREPARE_INITIAL_JS = """async () => {
  window.__stillloom.pauseAll();
  await window.__stillloom.awaitAssets();
}"""

_RENDER_FRAME_JS = """async (state) => {
  window.__stillloom.seek(state.time);
  if (typeof window.renderFrame === "function") {
    await window.renderFrame(state);
  }
  await window.__stillloom.awaitAssets();
  await window.__stillloom.nextPaint();
}"""


def _import_playwright() -> Any:
    try:
        from playwright.sync_api import sync_playwright
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Playwright is required for HTML scene rendering. Install the optional capture "
            "dependency and Chromium browser (for example: "
            "pip install 'stillloom-video[capture]' && playwright install chromium)."
        ) from exc
    return sync_playwright


def _validate_path(path: Path | str) -> Path:
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("HTML scene path must be a non-empty file path")
    if "\x00" in raw:
        raise ValueError("HTML scene path must not contain null bytes")
    candidate = Path(raw)
    if not candidate.exists():
        raise FileNotFoundError(f"HTML scene file not found: {candidate}")
    if not candidate.is_file():
        raise ValueError(f"HTML scene path is not a file: {candidate}")
    return candidate.resolve(strict=True)


def _validate_dimension(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 1 or value > MAX_DIMENSION:
        raise ValueError(f"{name} must be between 1 and {MAX_DIMENSION}, got {value}")
    return value


def _validate_fps(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"fps must be a finite positive number, got {type(value).__name__}")
    try:
        fps = float(value)
    except OverflowError as exc:
        raise ValueError("fps exceeds the finite numeric range") from exc
    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"fps must be a finite positive number, got {value!r}")
    return fps


def _validate_frame_args(frame_index: int, time: float) -> tuple[int, float]:
    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        raise ValueError(f"frame_index must be an integer, got {type(frame_index).__name__}")
    if frame_index < 0:
        raise ValueError(f"frame_index must be >= 0, got {frame_index}")
    if isinstance(time, bool) or not isinstance(time, (int, float)):
        raise ValueError(f"time must be a finite number, got {type(time).__name__}")
    try:
        t = float(time)
    except OverflowError as exc:
        raise ValueError("time exceeds the finite numeric range") from exc
    if not math.isfinite(t) or t < 0.0:
        raise ValueError(f"time must be finite and >= 0, got {time!r}")
    return frame_index, 0.0 if t == 0.0 else t


def _guess_mime_type(file_path: Path) -> str:
    override = _MIME_OVERRIDES.get(file_path.suffix.lower())
    if override is not None:
        return override
    guessed, _ = mimetypes.guess_type(str(file_path))
    return guessed or "application/octet-stream"


class _ThreadedLoopbackServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False


class _LocalAssetServer:
    """Loopback-only HTTP server serving files strictly inside a scene directory."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve(strict=True)
        self.token = secrets.token_hex(24)

        root = self.root_dir
        expected_token = self.token

        class _Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def _resolve_safe_file(self) -> Path | None:
                raw_path = urlsplit(self.path).path
                decoded = unquote(raw_path)
                if "\x00" in decoded or "\\" in decoded:
                    return None
                rel = decoded.lstrip("/")
                if not rel:
                    return None
                parts = rel.split("/")
                if any(part == ".." for part in parts):
                    return None
                try:
                    candidate = (root / rel).resolve(strict=True)
                except OSError:
                    return None
                if not candidate.is_relative_to(root) or not candidate.is_file():
                    return None
                return candidate

            def _serve(self, send_body: bool) -> None:
                provided = self.headers.get(_TOKEN_HEADER, "")
                if not hmac.compare_digest(provided, expected_token):
                    self.send_error(403, "Forbidden")
                    return
                file_path = self._resolve_safe_file()
                if file_path is None:
                    self.send_error(404, "Not Found")
                    return
                try:
                    data = file_path.read_bytes()
                except OSError:
                    self.send_error(404, "Not Found")
                    return
                self.send_response(200)
                self.send_header("Content-Type", _guess_mime_type(file_path))
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                if send_body:
                    try:
                        self.wfile.write(data)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        pass

            def do_GET(self) -> None:
                self._serve(send_body=True)

            def do_HEAD(self) -> None:
                self._serve(send_body=False)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

        self._server = _ThreadedLoopbackServer(("127.0.0.1", 0), _Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()
        self._closed = False

    def url_for(self, filename: str) -> str:
        return f"http://127.0.0.1:{self.port}/{quote(filename)}"

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._server.shutdown()
        except Exception:
            pass
        try:
            self._server.server_close()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _decode_png_rgba(png_bytes: bytes, width: int, height: int) -> np.ndarray:
    buf = np.frombuffer(png_bytes, dtype=np.uint8)
    raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise RuntimeError("failed to decode rendered HTML frame PNG")
    if raw.ndim == 2:
        rgba = cv2.cvtColor(raw, cv2.COLOR_GRAY2RGBA)
    elif raw.shape[2] == 3:
        rgba = cv2.cvtColor(raw, cv2.COLOR_BGR2RGBA)
    elif raw.shape[2] == 4:
        rgba = cv2.cvtColor(raw, cv2.COLOR_BGRA2RGBA)
    else:
        raise RuntimeError(f"unexpected decoded PNG shape: {raw.shape}")
    if rgba.shape[1] != width or rgba.shape[0] != height:
        rgba = cv2.resize(rgba, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgba, dtype=np.uint8)


class HtmlScene:
    """Callable deterministic HTML scene renderer returning RGBA uint8 frames."""

    def __init__(
        self,
        *,
        path: Path,
        width: int,
        height: int,
        fps: float,
        server: _LocalAssetServer,
        playwright: Any,
        browser: Any,
        context: Any,
        page: Any,
    ) -> None:
        self.path = path
        self.width = width
        self.height = height
        self.fps = fps
        self._server = server
        self._playwright = playwright
        self._browser = browser
        self._context = context
        self._page = page
        self._closed = False

    def __call__(self, frame_index: int, time: float) -> np.ndarray:
        if self._closed:
            raise RuntimeError("HTML scene is closed")
        idx, t = _validate_frame_args(frame_index, time)
        payload = {
            "frame": idx,
            "time": t,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
        }
        try:
            self._page.evaluate(_RENDER_FRAME_JS, payload)
            png_bytes = self._page.screenshot(type="png", omit_background=True)
        except Exception as exc:
            raise RuntimeError(
                f"HTML scene failed rendering frame {idx} (t={t:g}s) for {self.path.name}: {exc}"
            ) from exc
        return _decode_png_rgba(png_bytes, self.width, self.height)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for resource, method in (
            (self._page, "close"),
            (self._context, "close"),
            (self._browser, "close"),
            (self._playwright, "stop"),
            (self._server, "close"),
        ):
            if resource is None:
                continue
            try:
                getattr(resource, method)()
            except Exception:
                pass

    def __enter__(self) -> HtmlScene:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def open_html(path: Path, width: int, height: int, fps: float) -> HtmlScene:
    """Open a local HTML scene in isolated headless Chromium for frame rendering.

    Returns a callable ``scene(frame_index, time) -> uint8 RGBA ndarray`` of
    shape ``(height, width, 4)`` with a ``.close()`` method (and context
    manager support).
    """
    entry_path = _validate_path(path)
    out_w = _validate_dimension(width, "width")
    out_h = _validate_dimension(height, "height")
    out_fps = _validate_fps(fps)

    sync_playwright = _import_playwright()

    server: _LocalAssetServer | None = None
    playwright: Any = None
    browser: Any = None
    context: Any = None
    page: Any = None

    try:
        server = _LocalAssetServer(entry_path.parent)
        playwright = sync_playwright().start()
        try:
            browser = playwright.chromium.launch(headless=True)
        except Exception as exc:
            raise RuntimeError(
                "failed to launch headless Chromium via Playwright "
                "(run `playwright install chromium` if browsers are not installed): "
                f"{exc}"
            ) from exc

        context = browser.new_context(
            viewport={"width": out_w, "height": out_h},
            device_scale_factor=1,
        )
        def local_request(route):
            route.continue_(headers={**route.request.headers, _TOKEN_HEADER: server.token})

        context.route(f"http://127.0.0.1:{server.port}/**", local_request)
        page = context.new_page()
        page.add_init_script(_INIT_SCRIPT)

        entry_url = server.url_for(entry_path.name)
        try:
            response = page.goto(
                entry_url,
                wait_until="load",
                timeout=_DEFAULT_LOAD_TIMEOUT_MS,
            )
        except Exception as exc:
            raise RuntimeError(f"failed to load HTML scene {entry_path}: {exc}") from exc

        if response is not None and response.status >= 400:
            raise RuntimeError(
                f"loading HTML scene {entry_path} returned HTTP {response.status}"
            )

        try:
            page.evaluate(_PREPARE_INITIAL_JS)
        except Exception as exc:
            raise RuntimeError(f"failed initializing HTML scene {entry_path}: {exc}") from exc

        return HtmlScene(
            path=entry_path,
            width=out_w,
            height=out_h,
            fps=out_fps,
            server=server,
            playwright=playwright,
            browser=browser,
            context=context,
            page=page,
        )
    except Exception:
        for resource, method in (
            (page, "close"),
            (context, "close"),
            (browser, "close"),
            (playwright, "stop"),
            (server, "close"),
        ):
            if resource is None:
                continue
            try:
                getattr(resource, method)()
            except Exception:
                pass
        raise
