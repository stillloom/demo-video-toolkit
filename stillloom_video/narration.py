"""Generate a mono narration stem with an installed offline system voice."""

import os
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path


def narrate(script: Path, output: Path, voice: str | None = None, rate: int = 170) -> dict:
    script = script.resolve(strict=True)
    output = output.absolute()
    if output.suffix.lower() != ".wav":
        raise ValueError("narration output must end in .wav")
    if output.exists() and output.samefile(script):
        raise ValueError("script and output must be different files")
    if not script.read_text(encoding="utf-8-sig").strip():
        raise ValueError("narration script is empty")
    if isinstance(rate, bool) or not isinstance(rate, int) or not 80 <= rate <= 400:
        raise ValueError("rate must be an integer from 80 to 400 words per minute")
    engine = shutil.which("say") if sys.platform == "darwin" else None
    engine = engine or shutil.which("espeak-ng") or shutil.which("espeak")
    if not engine:
        raise ValueError("install eSpeak NG or use an installed macOS system voice")
    with tempfile.TemporaryDirectory(prefix=".stillloom-voice-", dir=output.parent) as directory:
        stem = Path(directory) / "speech.wav"
        if Path(engine).name == "say":
            cmd = [engine, "-r", str(rate), "-o", str(stem), "--file-format=WAVE",
                   "--data-format=LEI16@22050"]
        else:
            cmd = [engine, "-s", str(rate), "-w", str(stem)]
        if voice:
            cmd.extend(["-v", voice])
        proc = subprocess.run([*cmd, "-f", str(script)], capture_output=True, text=True)
        if proc.returncode:
            raise ValueError(f"speech engine failed: {proc.stderr.strip() or proc.stdout.strip()}")
        try:
            with wave.open(str(stem), "rb") as wav:
                duration = wav.getnframes() / wav.getframerate()
        except (FileNotFoundError, wave.Error, EOFError) as exc:
            raise ValueError("speech engine did not produce a valid PCM WAV file") from exc
        if duration <= 0:
            raise ValueError("speech engine produced an empty narration")
        os.replace(stem, output)
    return {"output": str(output), "duration": duration, "engine": Path(engine).name}
