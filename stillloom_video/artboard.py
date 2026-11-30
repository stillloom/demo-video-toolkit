"""Editable art-direction adaptation for general layered JSON compositions.

Adapts a validated ``stillloom_video.composition`` JSON file to a new delivery
canvas size (named profile or custom even dimensions) by applying a uniform
contain layout that preserves aspect ratio, effects, typography, strokes,
clips, and keyframes while centering the authored original canvas inside the
target canvas.

External asset paths (``audio``, ``image.src``, ``video.src``, ``text.font``)
are rebased relative to the output document's directory. An optional JSON
overrides file maps layer IDs to per-target raw property patches applied after
automatic layout, allowing intentional rearrangement (repositioning captions,
enlarging subjects, replacing clips or keyframes at exact target coordinates).
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from .composition import (
    MAX_DIMENSION,
    MAX_SCALE,
    MIN_DIMENSION,
    MIN_SCALE,
    SCHEMA_VERSION,
    load_composition,
)
from .profiles import resolve_size
from .project import _reject_duplicate_keys, _reject_nonfinite, _type_name

_EPS = 1e-9
_FONT_MIN = 4.0
_FONT_MAX = 1000.0
_TEXT_STROKE_MAX = 100.0


def _read_json_strict(path: Path, label: str) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"{label} file not found: {path}")
    if not path.is_file():
        raise ValueError(f"{label} path is not a file: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{label} file is not valid UTF-8 ({path}): {exc}") from exc
    try:
        return json.loads(
            text,
            parse_constant=_reject_nonfinite,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"invalid JSON in {label} ({path}): {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from exc


def _clean_number(
    value: float,
    *,
    lo: float | None = None,
    hi: float | None = None,
    positive: bool = False,
) -> int | float:
    """Round a float cleanly for editable JSON without crossing schema bounds."""
    rounded = round(float(value), 6)
    if positive and value > 0.0 and rounded <= 0.0:
        rounded = float(value)
    if lo is not None and rounded < lo:
        rounded = lo
    if hi is not None and rounded > hi:
        rounded = hi
    if abs(rounded) <= _EPS:
        return 0
    if abs(rounded - round(rounded)) <= _EPS:
        as_int = int(round(rounded))
        if (lo is None or as_int >= lo) and (hi is None or as_int <= hi):
            if not (positive and as_int <= 0):
                return as_int
    return rounded


def _is_same_path(output_path: Path, protected: Path) -> bool:
    try:
        if output_path.resolve() == protected.resolve():
            return True
    except OSError:
        pass
    try:
        if output_path.exists() and protected.exists() and output_path.samefile(protected):
            return True
    except OSError:
        pass
    return False


def _collect_spec_assets(spec: dict[str, Any]) -> list[tuple[str, Path]]:
    assets: list[tuple[str, Path]] = []
    audio = spec.get("audio")
    if isinstance(audio, str) and audio:
        assets.append(("audio", Path(audio)))
    for idx, layer in enumerate(spec.get("layers", [])):
        for key in ("src", "font"):
            val = layer.get(key)
            if isinstance(val, str) and val:
                assets.append((f"layers[{idx}].{key}", Path(val)))
    return assets


def _guard_output_not_input(
    output_path: Path,
    protected: list[tuple[str, Path]],
) -> None:
    for label, path in protected:
        if _is_same_path(output_path, path):
            raise ValueError(f"output cannot overwrite {label} ({path})")


def _rebase_path(asset_abs: str | Path, output_dir: Path) -> str:
    resolved = Path(asset_abs).resolve()
    try:
        return os.path.relpath(resolved, output_dir)
    except ValueError:
        return str(resolved)


def _rebase_override_asset(
    raw_value: Any,
    overrides_dir: Path,
    comp_dir: Path,
    output_dir: Path,
) -> Any:
    if not isinstance(raw_value, str) or not raw_value.strip() or "\x00" in raw_value:
        return raw_value
    candidate = Path(raw_value)
    if candidate.is_absolute():
        return _rebase_path(candidate, output_dir) if candidate.exists() else raw_value
    for base in (overrides_dir, comp_dir):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return _rebase_path(resolved, output_dir)
    return raw_value


def _transform_clip(
    raw_clip: Any,
    scale: float,
    ox: float,
    oy: float,
) -> Any:
    if raw_clip is None:
        return None
    if isinstance(raw_clip, list):
        x, y, w, h = raw_clip
        return [
            _clean_number(ox + scale * float(x)),
            _clean_number(oy + scale * float(y)),
            _clean_number(scale * float(w), lo=0.0),
            _clean_number(scale * float(h), lo=0.0),
        ]
    if isinstance(raw_clip, dict):
        out = copy.deepcopy(raw_clip)
        out["x"] = _clean_number(ox + scale * float(raw_clip["x"]))
        out["y"] = _clean_number(oy + scale * float(raw_clip["y"]))
        out["width"] = _clean_number(scale * float(raw_clip["width"]), lo=0.0)
        out["height"] = _clean_number(scale * float(raw_clip["height"]), lo=0.0)
        if "radius" in raw_clip:
            out["radius"] = _clean_number(scale * float(raw_clip["radius"]), lo=0.0)
        return out
    return copy.deepcopy(raw_clip)


def _compute_layer_scale(layer_spec: dict[str, Any], s: float) -> tuple[float, float]:
    """Choose (geom_s, scale_mul) with geom_s * scale_mul == s within schema limits."""
    ltype = layer_spec["type"]
    lo_s = 0.0
    hi_s = float("inf")

    if ltype in ("solid", "rectangle", "ellipse", "image", "video"):
        for key in ("width", "height"):
            val = layer_spec.get(key)
            if val is not None and val > 0.0:
                hi_s = min(hi_s, MAX_DIMENSION / float(val))
        if ltype in ("rectangle", "ellipse"):
            sw = float(layer_spec.get("strokeWidth", 0.0))
            if sw > 0.0:
                hi_s = min(hi_s, MAX_DIMENSION / sw)
        if ltype in ("rectangle", "image", "video"):
            rad = float(layer_spec.get("radius", 0.0))
            if rad > 0.0:
                hi_s = min(hi_s, MAX_DIMENSION / rad)
    elif ltype == "text":
        fs = float(layer_spec["fontSize"])
        lo_s = max(lo_s, _FONT_MIN / fs)
        hi_s = min(hi_s, _FONT_MAX / fs)
        sw = float(layer_spec.get("strokeWidth", 0.0))
        if sw > 0.0:
            hi_s = min(hi_s, _TEXT_STROKE_MAX / sw)
        for key in ("width", "height", "maxWidth", "radius"):
            val = layer_spec.get(key)
            if val is not None and val > 0.0:
                hi_s = min(hi_s, MAX_DIMENSION / float(val))
        for pad_val in layer_spec.get("padding", (0.0, 0.0)):
            if pad_val > 0.0:
                hi_s = min(hi_s, MAX_DIMENSION / float(pad_val))

    if lo_s <= s <= hi_s:
        return s, 1.0
    geom_s = hi_s if lo_s > hi_s else min(max(s, lo_s), hi_s)
    return geom_s, s / geom_s


def _multiply_scale_fields(obj: dict[str, Any], scale_mul: float, *, is_layer: bool) -> None:
    if abs(scale_mul - 1.0) <= _EPS:
        return
    if "scale" in obj:
        raw = obj["scale"]
        if isinstance(raw, list):
            obj["scale"] = [
                _clean_number(float(raw[0]) * scale_mul, lo=MIN_SCALE, hi=MAX_SCALE),
                _clean_number(float(raw[1]) * scale_mul, lo=MIN_SCALE, hi=MAX_SCALE),
            ]
        else:
            obj["scale"] = _clean_number(float(raw) * scale_mul, lo=MIN_SCALE, hi=MAX_SCALE)
    elif "scaleX" in obj or "scaleY" in obj:
        if "scaleX" in obj:
            obj["scaleX"] = _clean_number(
                float(obj["scaleX"]) * scale_mul, lo=MIN_SCALE, hi=MAX_SCALE
            )
        elif is_layer:
            obj["scaleX"] = _clean_number(scale_mul, lo=MIN_SCALE, hi=MAX_SCALE)
        if "scaleY" in obj:
            obj["scaleY"] = _clean_number(
                float(obj["scaleY"]) * scale_mul, lo=MIN_SCALE, hi=MAX_SCALE
            )
        elif is_layer:
            obj["scaleY"] = _clean_number(scale_mul, lo=MIN_SCALE, hi=MAX_SCALE)
    elif is_layer:
        obj["scale"] = _clean_number(scale_mul, lo=MIN_SCALE, hi=MAX_SCALE)


def _adapt_layer(
    raw_layer: dict[str, Any],
    layer_spec: dict[str, Any],
    *,
    scale: float,
    ox: float,
    oy: float,
    target_w: int,
    target_h: int,
    output_dir: Path,
) -> tuple[dict[str, Any], bool]:
    """Adapt a single layer into the uniform contain target canvas.

    Returns ``(adapted_layer, synthesized_media_dims)`` where
    ``synthesized_media_dims`` is True when both ``width`` and ``height`` were
    auto-populated on an ``image`` or ``video`` layer that omitted them.
    """
    layer = copy.deepcopy(raw_layer)
    ltype = layer_spec["type"]
    geom_s, scale_mul = _compute_layer_scale(layer_spec, scale)
    identity_geom = abs(geom_s - 1.0) <= _EPS
    synthesized_media_dims = False

    if "x" in layer:
        layer["x"] = _clean_number(ox + scale * float(layer["x"]))
    if "y" in layer:
        layer["y"] = _clean_number(oy + scale * float(layer["y"]))
    if "clip" in layer:
        layer["clip"] = _transform_clip(layer["clip"], scale, ox, oy)

    _multiply_scale_fields(layer, scale_mul, is_layer=True)

    if ltype == "solid":
        orig_w = float(layer_spec["width"])
        orig_h = float(layer_spec["height"])
        scaled_w = orig_w * geom_s
        scaled_h = orig_h * geom_s
        if "width" in layer:
            layer["width"] = _clean_number(scaled_w, hi=MAX_DIMENSION, positive=True)
        elif abs(scaled_w - target_w) > 1e-6 or abs(scaled_h - target_h) > 1e-6:
            layer["width"] = _clean_number(scaled_w, hi=MAX_DIMENSION, positive=True)
        if "height" in layer:
            layer["height"] = _clean_number(scaled_h, hi=MAX_DIMENSION, positive=True)
        elif abs(scaled_w - target_w) > 1e-6 or abs(scaled_h - target_h) > 1e-6:
            layer["height"] = _clean_number(scaled_h, hi=MAX_DIMENSION, positive=True)

    elif ltype in ("rectangle", "ellipse"):
        layer["width"] = _clean_number(
            float(layer_spec["width"]) * geom_s, hi=MAX_DIMENSION, positive=True
        )
        layer["height"] = _clean_number(
            float(layer_spec["height"]) * geom_s, hi=MAX_DIMENSION, positive=True
        )
        if "strokeWidth" in layer:
            raw_sw = float(layer["strokeWidth"])
            layer["strokeWidth"] = _clean_number(
                raw_sw * geom_s, lo=0.0, hi=MAX_DIMENSION, positive=raw_sw > 0.0
            )
        elif layer_spec.get("stroke") is not None and not identity_geom:
            raw_sw = float(layer_spec["strokeWidth"])
            layer["strokeWidth"] = _clean_number(
                raw_sw * geom_s, lo=0.0, hi=MAX_DIMENSION, positive=raw_sw > 0.0
            )
        if ltype == "rectangle" and "radius" in layer:
            layer["radius"] = _clean_number(
                float(layer["radius"]) * geom_s, lo=0.0, hi=MAX_DIMENSION
            )

    elif ltype == "text":
        if "fontSize" in layer or not identity_geom:
            layer["fontSize"] = _clean_number(
                float(layer_spec["fontSize"]) * geom_s, lo=_FONT_MIN, hi=_FONT_MAX
            )
        if layer_spec.get("font") is not None:
            layer["font"] = _rebase_path(layer_spec["font"], output_dir)
        for dim_key in ("maxWidth", "width", "height"):
            if dim_key in layer and layer[dim_key] is not None:
                layer[dim_key] = _clean_number(
                    float(layer[dim_key]) * geom_s, hi=MAX_DIMENSION, positive=True
                )
        if "padding" in layer:
            raw_pad = layer["padding"]
            if isinstance(raw_pad, list):
                layer["padding"] = [
                    _clean_number(float(raw_pad[0]) * geom_s, lo=0.0, hi=MAX_DIMENSION),
                    _clean_number(float(raw_pad[1]) * geom_s, lo=0.0, hi=MAX_DIMENSION),
                ]
            else:
                layer["padding"] = _clean_number(
                    float(raw_pad) * geom_s, lo=0.0, hi=MAX_DIMENSION
                )
        if "radius" in layer:
            layer["radius"] = _clean_number(
                float(layer["radius"]) * geom_s, lo=0.0, hi=MAX_DIMENSION
            )
        if "strokeWidth" in layer:
            layer["strokeWidth"] = _clean_number(
                float(layer["strokeWidth"]) * geom_s, lo=0.0, hi=_TEXT_STROKE_MAX
            )
        elif layer_spec.get("stroke") is not None and not identity_geom:
            layer["strokeWidth"] = _clean_number(
                float(layer_spec["strokeWidth"]) * geom_s, lo=0.0, hi=_TEXT_STROKE_MAX
            )

    elif ltype in ("image", "video"):
        layer["src"] = _rebase_path(layer_spec["src"], output_dir)
        has_w = "width" in layer and layer["width"] is not None
        has_h = "height" in layer and layer["height"] is not None
        if has_w:
            layer["width"] = _clean_number(
                float(layer["width"]) * geom_s, hi=MAX_DIMENSION, positive=True
            )
        if has_h:
            layer["height"] = _clean_number(
                float(layer["height"]) * geom_s, hi=MAX_DIMENSION, positive=True
            )
        if not has_w and not has_h and not identity_geom:
            layer["width"] = _clean_number(
                float(layer_spec["width"]) * geom_s, hi=MAX_DIMENSION, positive=True
            )
            layer["height"] = _clean_number(
                float(layer_spec["height"]) * geom_s, hi=MAX_DIMENSION, positive=True
            )
            synthesized_media_dims = True
        if "radius" in layer:
            layer["radius"] = _clean_number(
                float(layer["radius"]) * geom_s, lo=0.0, hi=MAX_DIMENSION
            )

    if "keyframes" in layer and isinstance(layer["keyframes"], list):
        adapted_kfs: list[dict[str, Any]] = []
        for kf in layer["keyframes"]:
            kf_out = copy.deepcopy(kf)
            if "x" in kf_out:
                kf_out["x"] = _clean_number(ox + scale * float(kf_out["x"]))
            if "y" in kf_out:
                kf_out["y"] = _clean_number(oy + scale * float(kf_out["y"]))
            if "clip" in kf_out:
                kf_out["clip"] = _transform_clip(kf_out["clip"], scale, ox, oy)
            _multiply_scale_fields(kf_out, scale_mul, is_layer=False)
            adapted_kfs.append(kf_out)
        layer["keyframes"] = adapted_kfs

    return layer, synthesized_media_dims


def _load_overrides(
    overrides_path: Path,
    known_ids: set[str],
) -> dict[str, dict[str, Any]]:
    raw = _read_json_strict(overrides_path, "overrides")
    if not isinstance(raw, dict):
        raise ValueError(f"overrides must be a JSON object mapping layer IDs to patches, got {_type_name(raw)}")

    unknown = sorted(set(raw) - known_ids)
    if unknown:
        unknown_list = ", ".join(repr(k) for k in unknown)
        available = ", ".join(repr(k) for k in sorted(known_ids)) or "(none)"
        raise ValueError(
            f"unknown layer id(s) in overrides: {unknown_list} (available: {available})"
        )

    parsed: dict[str, dict[str, Any]] = {}
    for layer_id, patch in raw.items():
        if not isinstance(patch, dict):
            raise ValueError(
                f"overrides[{layer_id!r}] must be a JSON object, got {_type_name(patch)}"
            )
        if "scale" in patch and ("scaleX" in patch or "scaleY" in patch):
            raise ValueError(
                f"overrides[{layer_id!r}] cannot specify both 'scale' and 'scaleX'/'scaleY'"
            )
        parsed[layer_id] = patch
    return parsed


def _apply_layer_patch(
    layer: dict[str, Any],
    patch: dict[str, Any],
    *,
    layer_id: str,
    synthesized_media_dims: bool,
    overrides_dir: Path,
    comp_dir: Path,
    output_dir: Path,
) -> dict[str, Any]:
    out = copy.deepcopy(layer)
    if "id" in patch and patch["id"] != layer_id:
        raise ValueError(
            f"overrides[{layer_id!r}] cannot change layer 'id' to {patch['id']!r}"
        )
    if "type" in patch and patch["type"] != out["type"]:
        raise ValueError(
            f"overrides[{layer_id!r}] cannot change layer 'type' from {out['type']!r} to {patch['type']!r}"
        )

    # Reconcile mutually exclusive scale vs scaleX/scaleY across base and patch.
    if "scale" in patch:
        out.pop("scaleX", None)
        out.pop("scaleY", None)
    elif "scaleX" in patch or "scaleY" in patch:
        if "scale" in out:
            prev_scale = out.pop("scale")
            if isinstance(prev_scale, list) and len(prev_scale) == 2:
                out["scaleX"] = prev_scale[0]
                out["scaleY"] = prev_scale[1]
            else:
                out["scaleX"] = prev_scale
                out["scaleY"] = prev_scale

    # If media dimensions were auto-synthesized and patch overrides only one axis,
    # drop the other synthesized axis so composition preserves natural aspect.
    if synthesized_media_dims:
        patch_has_w = "width" in patch
        patch_has_h = "height" in patch
        if patch_has_w and not patch_has_h:
            out.pop("height", None)
        elif patch_has_h and not patch_has_w:
            out.pop("width", None)

    for key, value in patch.items():
        if key in ("id", "type"):
            continue
        if key in ("src", "font") and value is not None:
            out[key] = _rebase_override_asset(value, overrides_dir, comp_dir, output_dir)
        else:
            out[key] = copy.deepcopy(value)

    return out


def adapt(
    composition: Path,
    output: Path,
    profile: str | None = None,
    width: int | None = None,
    height: int | None = None,
    overrides: Path | None = None,
) -> dict[str, Any]:
    """Adapt a layered JSON composition to a target delivery size with optional art-direction overrides.

    Parameters:
        composition: Path to the source composition JSON file.
        output: Destination ``.json`` path (must be distinct from all input files).
        profile: Optional named delivery profile from ``stillloom_video.profiles``.
        width: Optional target canvas width in even pixels.
        height: Optional target canvas height in even pixels.
        overrides: Optional JSON file mapping layer IDs to raw property patches
            applied after automatic uniform-contain layout.

    Returns:
        JSON-serializable summary dict describing the written adapted composition.
    """
    comp_path = Path(composition)
    output_path = Path(output)
    overrides_path = Path(overrides) if overrides is not None else None

    if output_path.suffix.lower() != ".json":
        raise ValueError("artboard output must end in .json")
    if output_path.exists() and output_path.is_dir():
        raise ValueError(f"output path is a directory: {output_path}")

    target_w, target_h = resolve_size(profile, width, height)
    if target_w < MIN_DIMENSION or target_h < MIN_DIMENSION:
        raise ValueError(
            f"composition canvas dimensions must be at least {MIN_DIMENSION} pixels, "
            f"got {target_w}x{target_h}"
        )

    source_spec = load_composition(comp_path)
    comp_resolved = comp_path.resolve(strict=True)
    comp_dir = comp_resolved.parent
    raw_doc = _read_json_strict(comp_resolved, "composition")

    protected_inputs: list[tuple[str, Path]] = [("source composition", comp_resolved)]
    protected_inputs.extend(_collect_spec_assets(source_spec))

    known_ids = {
        layer["id"]
        for layer in source_spec["layers"]
        if isinstance(layer.get("id"), str)
    }

    overrides_map: dict[str, dict[str, Any]] = {}
    overrides_dir: Path | None = None
    if overrides_path is not None:
        if not overrides_path.exists():
            raise FileNotFoundError(f"overrides file not found: {overrides_path}")
        if not overrides_path.is_file():
            raise ValueError(f"overrides path is not a file: {overrides_path}")
        overrides_resolved = overrides_path.resolve(strict=True)
        overrides_dir = overrides_resolved.parent
        protected_inputs.append(("overrides file", overrides_resolved))
        overrides_map = _load_overrides(overrides_resolved, known_ids)

    output_abs = output_path.absolute()
    _guard_output_not_input(output_abs, protected_inputs)

    src_w = int(source_spec["width"])
    src_h = int(source_spec["height"])
    scale = min(target_w / src_w, target_h / src_h)
    ox = (target_w - src_w * scale) * 0.5
    oy = (target_h - src_h * scale) * 0.5

    output_abs.parent.mkdir(parents=True, exist_ok=True)
    output_dir = output_abs.parent.resolve()

    raw_canvas = copy.deepcopy(raw_doc["canvas"])
    raw_canvas["width"] = target_w
    raw_canvas["height"] = target_h

    adapted_doc: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "canvas": raw_canvas,
    }
    if "audio" in raw_doc:
        if source_spec["audio"] is not None:
            adapted_doc["audio"] = _rebase_path(source_spec["audio"], output_dir)
        else:
            adapted_doc["audio"] = None

    adapted_layers: list[dict[str, Any]] = []
    applied_override_ids: list[str] = []
    for raw_layer, layer_spec in zip(raw_doc["layers"], source_spec["layers"]):
        adapted_layer, synthesized_media_dims = _adapt_layer(
            raw_layer,
            layer_spec,
            scale=scale,
            ox=ox,
            oy=oy,
            target_w=target_w,
            target_h=target_h,
            output_dir=output_dir,
        )
        layer_id = layer_spec.get("id")
        if isinstance(layer_id, str) and layer_id in overrides_map:
            assert overrides_dir is not None
            adapted_layer = _apply_layer_patch(
                adapted_layer,
                overrides_map[layer_id],
                layer_id=layer_id,
                synthesized_media_dims=synthesized_media_dims,
                overrides_dir=overrides_dir,
                comp_dir=comp_dir,
                output_dir=output_dir,
            )
            applied_override_ids.append(layer_id)
        adapted_layers.append(adapted_layer)

    adapted_doc["layers"] = adapted_layers

    payload = json.dumps(adapted_doc, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    staged: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output_dir,
            prefix=".stillloom-artboard-",
            suffix=".json",
            mode="w",
            encoding="utf-8",
            delete=False,
        ) as handle:
            staged = Path(handle.name)
            handle.write(payload)

        adapted_spec = load_composition(staged)
        _guard_output_not_input(output_abs, _collect_spec_assets(adapted_spec))
        os.replace(staged, output_abs)
        staged = None
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)

    return {
        "output": str(output_abs.resolve()),
        "source": str(comp_resolved),
        "profile": profile,
        "width": target_w,
        "height": target_h,
        "source_width": src_w,
        "source_height": src_h,
        "scale": _clean_number(scale),
        "offset": [_clean_number(ox), _clean_number(oy)],
        "layers": len(adapted_spec["layers"]),
        "overrides_applied": applied_override_ids,
    }
