"""Report installed backends without opening capture devices or downloading models."""

from importlib.metadata import PackageNotFoundError, version
import shutil
import subprocess
import sys


def doctor():
    paths = {tool: shutil.which(tool) for tool in ("ffmpeg", "ffprobe")}
    encoders = set()
    if paths["ffmpeg"]:
        output = subprocess.run([paths["ffmpeg"], "-v", "quiet", "-encoders"],
                                capture_output=True, text=True, check=True)
        for line in output.stdout.splitlines():
            fields = line.split()
            if len(fields) >= 2 and len(fields[0]) == 6:
                encoders.add(fields[1])
    optional = {}
    for package in ("playwright", "mcp", "faster-whisper"):
        try:
            optional[package] = version(package)
        except PackageNotFoundError:
            optional[package] = None
    available = {name: name in encoders for name in
                 ("libx264", "aac", "libvpx-vp9", "libopus", "gif", "libwebp_anim", "png")}
    voice = (shutil.which("say") if sys.platform == "darwin" else None) or shutil.which("espeak-ng") or shutil.which("espeak")
    return {"render_ready": bool(all(paths.values()) and available["libx264"] and available["aac"]),
            "python": sys.version.split()[0], "executables": paths, "encoders": available,
            "packages": optional, "voice_engine": voice}
