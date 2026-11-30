"""Subtitle parsing, formatting, project import, and optional local Whisper transcription."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from decimal import Decimal, ROUND_HALF_UP
import html
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any
import wave

from .project import load_project

SUPPORTED_CAPTION_SUFFIXES = frozenset({".srt", ".vtt"})

SPEECH_INSTALL_HINT = (
    "Local transcription requires the optional 'speech' extra (faster-whisper>=1.1,<2). "
    "Install it with: pip install 'stillloom-video[speech]'"
)

DEFAULT_MODEL = "tiny"
DEFAULT_DEVICE = "cpu"
DEFAULT_COMPUTE_TYPE = "int8"

_SRT_TS_RE = re.compile(r"^(?P<h>\d{2,}):(?P<m>[0-5]\d):(?P<s>[0-5]\d),(?P<ms>\d{3})$")
_VTT_TS_RE = re.compile(r"^(?:(?P<h>\d{2,}):)?(?P<m>[0-5]\d):(?P<s>[0-5]\d)\.(?P<ms>\d{3})$")
_SRT_INDEX_RE = re.compile(r"^\d+$")
_SRT_COORD_RE = re.compile(r"^[XY][12]:\d+$")
_VTT_SETTING_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*:[^\s]+$")
_VTT_HEADER_RE = re.compile(r"^WEBVTT(?:[ \t].*)?$")
_INLINE_TAG_RE = re.compile(
    r"</?(?:[ibu]|font|c|v|lang|ruby|rt)\b[^>]*>|<\d{2,}:\d{2}(?::\d{2})?\.\d{3}>",
    re.IGNORECASE,
)


def _seconds_to_ms(seconds: float) -> int:
    """Round finite non-negative seconds to integer milliseconds (half-up)."""
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise ValueError(f"timestamp must be a finite number, got {seconds!r}")
    value = float(seconds)
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"timestamp must be finite and >= 0, got {seconds!r}")
    if value == 0.0:
        return 0
    return int(
        (Decimal(str(value)) * Decimal(1000)).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )


def _format_ms(total_ms: int, sep: str) -> str:
    if total_ms < 0:
        raise ValueError(f"milliseconds must be >= 0, got {total_ms}")
    total_seconds, millis = divmod(total_ms, 1000)
    total_minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def format_timestamp(seconds: float, fmt: str = "srt") -> str:
    """Format seconds as an SRT ('HH:MM:SS,mmm') or WebVTT ('HH:MM:SS.mmm') timestamp."""
    kind = fmt.lower().lstrip(".")
    if kind == "srt":
        sep = ","
    elif kind == "vtt":
        sep = "."
    else:
        raise ValueError(f"unsupported subtitle format {fmt!r} (expected 'srt' or 'vtt')")
    return _format_ms(_seconds_to_ms(seconds), sep)


def _clean_cue_text(lines: Iterable[str]) -> str:
    cleaned: list[str] = []
    for raw_line in lines:
        line = _INLINE_TAG_RE.sub("", raw_line)
        line = html.unescape(line).replace("\u00a0", " ").strip()
        if line:
            cleaned.append(line)
    return "\n".join(cleaned)


def _normalize_cue_for_format(cue: dict[str, Any], index: int) -> tuple[int, int, str]:
    if not isinstance(cue, dict):
        raise ValueError(f"cue[{index}] must be a dict")
    if "start" not in cue or "end" not in cue or "text" not in cue:
        raise ValueError(f"cue[{index}] must define 'start', 'end', and 'text'")
    start_ms = cue["start_ms"] if isinstance(cue.get("start_ms"), int) else _seconds_to_ms(cue["start"])
    end_ms = cue["end_ms"] if isinstance(cue.get("end_ms"), int) else _seconds_to_ms(cue["end"])
    if end_ms <= start_ms:
        raise ValueError(f"cue[{index}] end time must be greater than start time")
    text = str(cue["text"]).replace("\r\n", "\n").replace("\r", "\n")
    text_lines = [line.strip() for line in text.split("\n") if line.strip()]
    normalized = "\n".join(text_lines)
    if not normalized:
        raise ValueError(f"cue[{index}] text must be non-empty")
    return start_ms, end_ms, normalized


def format_srt(cues: Iterable[dict[str, Any]]) -> str:
    """Serialize cues as SubRip (.srt) text with exact millisecond rollover."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues, start=1):
        start_ms, end_ms, text = _normalize_cue_for_format(cue, idx - 1)
        blocks.append(
            f"{idx}\n{_format_ms(start_ms, ',')} --> {_format_ms(end_ms, ',')}\n{text}"
        )
    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def format_vtt(cues: Iterable[dict[str, Any]]) -> str:
    """Serialize cues as WebVTT (.vtt) text with exact millisecond rollover."""
    blocks: list[str] = []
    for idx, cue in enumerate(cues):
        start_ms, end_ms, text = _normalize_cue_for_format(cue, idx)
        blocks.append(
            f"{_format_ms(start_ms, '.')} --> {_format_ms(end_ms, '.')}\n{text}"
        )
    if not blocks:
        return "WEBVTT\n"
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"


def _parse_timestamp_ms(token: str, pattern: re.Pattern[str], label: str) -> int:
    match = pattern.match(token)
    if not match:
        raise ValueError(f"invalid {label} timestamp {token!r}")
    hours = int(match.group("h")) if match.group("h") is not None else 0
    minutes = int(match.group("m"))
    secs = int(match.group("s"))
    millis = int(match.group("ms"))
    return ((hours * 3600 + minutes * 60 + secs) * 1000) + millis


def _normalize_subtitle_text(text: str) -> str:
    if "\x00" in text:
        raise ValueError("subtitle text must not contain null bytes")
    if text.startswith("\ufeff"):
        text = text[1:]
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_srt(text: str) -> list[dict[str, Any]]:
    """Parse SubRip (.srt) text into validated cue dicts with start/end seconds and text."""
    normalized = _normalize_subtitle_text(text)
    stripped = normalized.strip("\n")
    if not stripped.strip():
        return []

    raw_blocks = re.split(r"\n[ \t]*\n+", stripped)
    cues: list[dict[str, Any]] = []
    for block_idx, raw_block in enumerate(raw_blocks, start=1):
        lines = [line for line in raw_block.split("\n")]
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            continue
        if len(lines) < 3:
            raise ValueError(
                f"invalid SRT cue {block_idx}: expected index, timing line, and caption text"
            )
        if not _SRT_INDEX_RE.match(lines[0].strip()):
            raise ValueError(
                f"invalid SRT cue {block_idx}: expected numeric cue index, got {lines[0]!r}"
            )

        timing_line = lines[1].strip()
        parts = timing_line.split("-->")
        if len(parts) != 2:
            raise ValueError(f"invalid SRT cue {block_idx}: malformed timing line {lines[1]!r}")
        start_token = parts[0].strip()
        right_tokens = parts[1].strip().split()
        if not start_token or not right_tokens:
            raise ValueError(f"invalid SRT cue {block_idx}: malformed timing line {lines[1]!r}")
        end_token = right_tokens[0]
        for extra in right_tokens[1:]:
            if not _SRT_COORD_RE.match(extra):
                raise ValueError(
                    f"invalid SRT cue {block_idx}: unexpected timing token {extra!r}"
                )

        start_ms = _parse_timestamp_ms(start_token, _SRT_TS_RE, f"SRT cue {block_idx} start")
        end_ms = _parse_timestamp_ms(end_token, _SRT_TS_RE, f"SRT cue {block_idx} end")
        if end_ms <= start_ms:
            raise ValueError(
                f"invalid SRT cue {block_idx}: end time ({end_ms / 1000.0:g}s) "
                f"must be greater than start time ({start_ms / 1000.0:g}s)"
            )

        cue_text = _clean_cue_text(lines[2:])
        if not cue_text:
            raise ValueError(f"invalid SRT cue {block_idx}: caption text is empty")

        cues.append(
            {
                "start": start_ms / 1000.0,
                "end": end_ms / 1000.0,
                "text": cue_text,
            }
        )
    return cues


def parse_vtt(text: str) -> list[dict[str, Any]]:
    """Parse WebVTT (.vtt) text into validated cue dicts with start/end seconds and text."""
    normalized = _normalize_subtitle_text(text)
    if not normalized.strip():
        raise ValueError("WebVTT file is empty; expected a 'WEBVTT' header")

    first_line = normalized.split("\n", 1)[0]
    if not _VTT_HEADER_RE.match(first_line):
        raise ValueError("WebVTT file must start with a 'WEBVTT' header")

    raw_blocks = re.split(r"\n[ \t]*\n+", normalized.rstrip("\n"))
    header_lines = raw_blocks[0].split("\n")
    for header_line in header_lines[1:]:
        if "-->" in header_line:
            raise ValueError("WebVTT header must be followed by a blank line before cues")

    cues: list[dict[str, Any]] = []
    cue_num = 0
    for block_idx, raw_block in enumerate(raw_blocks[1:], start=1):
        lines = raw_block.split("\n")
        while lines and not lines[0].strip():
            lines.pop(0)
        while lines and not lines[-1].strip():
            lines.pop()
        if not lines:
            continue

        lead = lines[0].strip()
        if lead == "NOTE" or lead.startswith(("NOTE ", "NOTE\t")):
            continue
        if lead in ("STYLE", "REGION") or lead.startswith(("STYLE ", "STYLE\t", "REGION ", "REGION\t")):
            continue

        cue_num += 1
        if "-->" in lines[0]:
            timing_raw = lines[0]
            text_lines = lines[1:]
        elif len(lines) >= 2 and "-->" in lines[1]:
            timing_raw = lines[1]
            text_lines = lines[2:]
        else:
            raise ValueError(
                f"invalid WebVTT block {block_idx}: missing timing line ('-->')"
            )

        parts = timing_raw.strip().split("-->")
        if len(parts) != 2:
            raise ValueError(
                f"invalid WebVTT cue {cue_num}: malformed timing line {timing_raw!r}"
            )
        start_token = parts[0].strip()
        right_tokens = parts[1].strip().split()
        if not start_token or not right_tokens:
            raise ValueError(
                f"invalid WebVTT cue {cue_num}: malformed timing line {timing_raw!r}"
            )
        end_token = right_tokens[0]
        for setting in right_tokens[1:]:
            if not _VTT_SETTING_RE.match(setting):
                raise ValueError(
                    f"invalid WebVTT cue {cue_num}: malformed cue setting {setting!r}"
                )

        start_ms = _parse_timestamp_ms(start_token, _VTT_TS_RE, f"WebVTT cue {cue_num} start")
        end_ms = _parse_timestamp_ms(end_token, _VTT_TS_RE, f"WebVTT cue {cue_num} end")
        if end_ms <= start_ms:
            raise ValueError(
                f"invalid WebVTT cue {cue_num}: end time ({end_ms / 1000.0:g}s) "
                f"must be greater than start time ({start_ms / 1000.0:g}s)"
            )

        cue_text = _clean_cue_text(text_lines)
        if not cue_text:
            raise ValueError(f"invalid WebVTT cue {cue_num}: caption text is empty")

        cues.append(
            {
                "start": start_ms / 1000.0,
                "end": end_ms / 1000.0,
                "text": cue_text,
            }
        )
    return cues


def parse_subtitles(path: Path) -> list[dict[str, Any]]:
    """Load and parse a local .srt or .vtt subtitle file."""
    captions_path = Path(path)
    if not str(captions_path).strip():
        raise ValueError("captions path must be non-empty")
    if not captions_path.exists():
        raise FileNotFoundError(f"captions file not found: {captions_path}")
    if not captions_path.is_file():
        raise ValueError(f"captions path is not a file: {captions_path}")

    suffix = captions_path.suffix.lower()
    if suffix not in SUPPORTED_CAPTION_SUFFIXES:
        raise ValueError("captions file must end in .srt or .vtt")

    try:
        raw_text = captions_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"captions file must be valid UTF-8: {captions_path}") from exc

    return parse_srt(raw_text) if suffix == ".srt" else parse_vtt(raw_text)


def _check_separate_output(output_path: Path, forbidden: Iterable[tuple[Path, str]]) -> None:
    if not str(output_path).strip():
        raise ValueError("output path must be non-empty")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    output_resolved = output_path.resolve()
    for target, label in forbidden:
        target_resolved = target.resolve()
        if output_resolved == target_resolved:
            raise ValueError(f"output must be separate from the {label} file: {output_path}")
        if output_path.exists() and target.exists():
            try:
                if os.path.samefile(output_path, target):
                    raise ValueError(
                        f"output must be separate from the {label} file: {output_path}"
                    )
            except OSError:
                pass


def _write_text_atomic(
    output_path: Path,
    content: str,
    *,
    suffix: str = ".tmp",
    validate: Callable[[Path], Any] | None = None,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    replaced = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=suffix,
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(content)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        if validate is not None:
            validate(tmp_path)
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            tmp_path.unlink(missing_ok=True)


def _load_whisper_model_class() -> Any:
    try:
        from faster_whisper import WhisperModel
    except ModuleNotFoundError as exc:
        if exc.name == "faster_whisper":
            raise RuntimeError(SPEECH_INSTALL_HINT) from exc
        raise
    return WhisperModel


def _require_audio_stream(source_resolved: Path) -> None:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "a",
        "-show_entries",
        "stream=index,codec_type",
        "-of",
        "json",
        "--",
        str(source_resolved),
    ]
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffprobe is not installed or not found on PATH") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise RuntimeError(f"ffprobe failed for {source_resolved}: {detail}")

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON for {source_resolved}") from exc

    streams = payload.get("streams") if isinstance(payload, dict) else None
    if not isinstance(streams, list) or not streams:
        raise ValueError(f"no audio stream found in {source_resolved}")


def _extract_audio_wav(source_resolved: Path, wav_path: Path) -> float:
    """Extract the first audio stream to 16 kHz mono 16-bit PCM WAV and return its duration."""
    _require_audio_stream(source_resolved)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-xerror",
        "-y",
        "-i",
        str(source_resolved),
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(wav_path),
    ]
    try:
        completed = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("ffmpeg is not installed or not found on PATH") from exc

    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise RuntimeError(f"ffmpeg audio extraction failed for {source_resolved}: {detail}")

    try:
        with wave.open(str(wav_path), "rb") as wav:
            frames = wav.getnframes()
            rate = wav.getframerate()
            channels = wav.getnchannels()
    except (FileNotFoundError, wave.Error, EOFError) as exc:
        raise RuntimeError(
            f"ffmpeg did not produce a valid PCM WAV for {source_resolved}"
        ) from exc

    if channels != 1 or rate <= 0 or frames <= 0:
        raise ValueError(f"extracted audio track is empty for {source_resolved}")
    return frames / float(rate)


def _segment_field(segment: Any, field: str) -> Any:
    if isinstance(segment, dict):
        if field not in segment:
            raise RuntimeError(f"transcription segment is missing {field!r}")
        return segment[field]
    if not hasattr(segment, field):
        raise RuntimeError(f"transcription segment is missing attribute {field!r}")
    return getattr(segment, field)


def _collect_segments(segments: Iterable[Any], duration: float) -> list[dict[str, Any]]:
    cues: list[dict[str, Any]] = []
    for seg in segments:
        raw_text = _segment_field(seg, "text")
        if not isinstance(raw_text, str):
            continue
        lines = [
            line.strip()
            for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if line.strip()
        ]
        cleaned = "\n".join(lines)
        if not cleaned:
            continue

        raw_start = _segment_field(seg, "start")
        raw_end = _segment_field(seg, "end")
        if (
            isinstance(raw_start, bool)
            or isinstance(raw_end, bool)
            or not isinstance(raw_start, (int, float))
            or not isinstance(raw_end, (int, float))
        ):
            raise RuntimeError("transcription segment timestamps must be numeric")
        start = float(raw_start)
        end = float(raw_end)
        if not math.isfinite(start) or not math.isfinite(end):
            raise RuntimeError("transcription segment timestamps must be finite")
        start = max(0.0, start)
        if end <= start:
            continue

        start_ms = _seconds_to_ms(start)
        end_ms = min(math.floor(duration * 1000), max(start_ms + 1, _seconds_to_ms(end)))
        if end_ms <= start_ms:
            continue

        cues.append(
            {
                "start": start_ms / 1000.0,
                "end": end_ms / 1000.0,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "text": cleaned,
            }
        )
    return cues


def transcribe(
    source: Path,
    output: Path,
    model: str = DEFAULT_MODEL,
    language: str | None = None,
) -> dict[str, Any]:
    """Transcribe a local audio/video file to .srt or .vtt using optional faster-whisper.

    Defaults to CPU execution with int8 quantization. Invoking this function with a
    model name that is not cached locally intentionally triggers a one-time model
    download via faster-whisper.
    """
    source_path = Path(source)
    output_path = Path(output)

    if not str(source_path).strip():
        raise ValueError("source path must be non-empty")
    if not source_path.exists():
        raise FileNotFoundError(f"source media not found: {source_path}")
    if not source_path.is_file():
        raise ValueError(f"source media path is not a file: {source_path}")

    suffix = output_path.suffix.lower()
    if suffix not in SUPPORTED_CAPTION_SUFFIXES:
        raise ValueError("subtitle output must end in .srt or .vtt")

    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    model_name = model.strip()

    language_code: str | None
    if language is None:
        language_code = None
    elif isinstance(language, str) and language.strip():
        language_code = language.strip()
    else:
        raise ValueError("language must be a non-empty string or None")

    source_resolved = source_path.resolve(strict=True)
    _check_separate_output(output_path, [(source_resolved, "source")])

    whisper_cls = _load_whisper_model_class()

    with tempfile.TemporaryDirectory(prefix="stillloom-transcribe-") as tmp_dir:
        wav_path = Path(tmp_dir) / "audio.wav"
        duration = _extract_audio_wav(source_resolved, wav_path)

        engine = whisper_cls(
            model_name,
            device=DEFAULT_DEVICE,
            compute_type=DEFAULT_COMPUTE_TYPE,
        )
        # FFmpeg already decoded to the mono PCM format Whisper expects.
        # Passing samples also avoids a second decode through PyAV.
        import numpy as np
        with wave.open(str(wav_path), "rb") as stream:
            pcm = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
        audio = pcm.astype(np.float32) / 32768.0
        segments_iter, info = engine.transcribe(audio, language=language_code)
        cues = _collect_segments(segments_iter, duration)

    info_language = (
        info.get("language")
        if isinstance(info, dict)
        else getattr(info, "language", None)
    )
    resolved_language = language_code or (str(info_language) if info_language else None)

    fmt = suffix.lstrip(".")
    rendered = format_srt(cues) if fmt == "srt" else format_vtt(cues)
    _write_text_atomic(output_path, rendered)

    return {
        "output": str(output_path.resolve()),
        "format": fmt,
        "model": model_name,
        "device": DEFAULT_DEVICE,
        "compute_type": DEFAULT_COMPUTE_TYPE,
        "language": resolved_language,
        "duration": duration,
        "cues": len(cues),
    }


def _cue_to_overlay(cue: dict[str, Any]) -> dict[str, Any]:
    """Convert a parsed subtitle cue into a timed Stillloom caption overlay."""
    return {
        "type": "caption",
        "start": cue["start"],
        "end": cue["end"],
        "text": cue["text"],
    }


def import_subtitles(project: Path, captions: Path, output: Path) -> dict[str, Any]:
    """Import .srt or .vtt cues as timed caption overlays into a validated project copy.

    Preserves all existing project layers (including existing overlays), rebases the
    source path relative to the output JSON directory, and validates the output copy
    with load_project before atomically replacing the destination path.
    """
    project_path = Path(project)
    captions_path = Path(captions)
    output_path = Path(output)

    if not str(project_path).strip():
        raise ValueError("project path must be non-empty")
    if not project_path.exists():
        raise FileNotFoundError(f"project file not found: {project_path}")
    if not project_path.is_file():
        raise ValueError(f"project path is not a file: {project_path}")

    if output_path.suffix.lower() != ".json":
        raise ValueError("import-subtitles output must end in .json")

    loaded = load_project(project_path)
    source_resolved = Path(loaded["source"]).resolve()
    project_resolved = project_path.resolve(strict=True)

    cues = parse_subtitles(captions_path)
    if not cues:
        raise ValueError(f"subtitle file contains no cues: {captions_path}")
    captions_resolved = captions_path.resolve(strict=True)

    _check_separate_output(
        output_path,
        [
            (project_resolved, "project"),
            (captions_resolved, "captions"),
            (source_resolved, "source"),
        ],
    )

    raw_project = json.loads(project_resolved.read_text(encoding="utf-8"))
    copied = dict(raw_project)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_parent = output_path.parent.resolve()
    try:
        rebased_source = os.path.relpath(source_resolved, output_parent)
    except ValueError:
        rebased_source = str(source_resolved)
    copied["source"] = rebased_source

    existing_overlays = list(copied.get("overlays") or [])
    imported_overlays = [_cue_to_overlay(cue) for cue in cues]
    copied["overlays"] = [*existing_overlays, *imported_overlays]

    serialized = json.dumps(copied, ensure_ascii=False, indent=2) + "\n"
    # Validate the exact output JSON (with rebased source and imported overlays).
    _write_text_atomic(output_path, serialized, suffix=".tmp.json", validate=load_project)

    return {
        "project": str(output_path.resolve()),
        "source": rebased_source,
        "captions": str(captions_resolved),
        "imported": len(imported_overlays),
        "overlays": len(copied["overlays"]),
    }


def select_cues(source: Path, captions: Path, output: Path, cues: list[int]) -> dict[str, Any]:
    """Create an editable sequence from SRT or VTT cues in the requested playback order."""
    from .audio import _canvas_dim, _probe_fps
    from .media import _inspect
    from .sequence import SCHEMA_VERSION, _validate_scene_timing, load_sequence

    output = Path(output)
    captions = Path(captions)
    if output.suffix.lower() != ".json":
        raise ValueError("select-cues output must end in .json")
    _check_separate_output(output, [(Path(source), "source"), (captions, "captions")])
    if not isinstance(cues, list) or not cues:
        raise ValueError("cues must be a non-empty list of 1-based cue numbers")

    transcript = parse_subtitles(captions)
    media = _inspect(source)
    fps = _probe_fps(media)
    try:
        source_ref = os.path.relpath(media.path, output.parent.resolve())
    except ValueError:  # Windows paths on different drives
        source_ref = media.path

    scenes = []
    for position, number in enumerate(cues, start=1):
        if type(number) is not int or not 1 <= number <= len(transcript):
            raise ValueError(f"expected a cue number from 1 to {len(transcript)}, got {number!r}")
        cue = transcript[number - 1]
        scenes.append({
            "name": f"{position}. {cue['text']}",
            "file": source_ref,
            "trimStart": cue["start"],
            "trimEnd": cue["end"],
        })

    sequence = {
        "version": SCHEMA_VERSION,
        "canvas": {"width": _canvas_dim(media.width), "height": _canvas_dim(media.height), "fps": fps},
        "scenes": scenes,
    }

    def validate(path: Path) -> None:
        for scene in load_sequence(path)["scenes"]:
            _validate_scene_timing(scene, media.duration, fps)

    serialized = json.dumps(sequence, ensure_ascii=False, indent=2) + "\n"
    _write_text_atomic(output, serialized, suffix=".tmp.json", validate=validate)
    return {"sequence": str(output.resolve()), "cues": cues, "scenes": scenes}
