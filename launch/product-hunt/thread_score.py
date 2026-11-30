"""Procedural 18-second stereo foley score for the film "Pull the Thread".

Synthesizes all physical sounds deterministically from scratch using NumPy and
Python's standard `wave` module (48 kHz, 16-bit PCM, stereo, exactly 18.0 s).

Beat architecture:
    0.0 -  2.0 s : Quiet dark studio ambience and an intimate contact click at 1.80 s.
    2.0 -  6.0 s : Rising fabric unravel and rosin-coated taut thread tension.
    6.0 - 10.5 s : Distinctive vibrating stereo harp string sweep with coupled
                   dual-polarization shimmer and warm soundboard resonance.
   10.5 - 14.0 s : Mechanical brass/film-gate latch followed by three closely spaced
                   celluloid strip snaps settling straight across the stereo field.
   14.0 - 16.0 s : Final low resonant pull with braided-cord friction and bass body bloom.
   16.0 - 18.0 s : Whisper-quiet studio tail decaying cleanly to digital silence.

Usage:
    from pathlib import Path
    from thread_score import write_score

    write_score(Path("pull-the-thread.wav"))
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import wave

import numpy as np

SAMPLE_RATE = 48_000
DURATION = 18.0
CHANNELS = 2
N_FRAMES = int(round(SAMPLE_RATE * DURATION))  # 864,000 frames (exact 18.000 s)


# ---------------------------------------------------------------------------
# Core DSP & physical-acoustics utilities
# ---------------------------------------------------------------------------


def _next_pow2(n: int) -> int:
    return 1 << max(1, (n - 1).bit_length())


def _smooth_fade(length: int, fade_in: int = 0, fade_out: int = 0) -> np.ndarray:
    env = np.ones(length, dtype=np.float64)
    if fade_in > 0:
        k = min(fade_in, length)
        env[:k] *= 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, k, dtype=np.float64))
    if fade_out > 0:
        k = min(fade_out, length)
        env[-k:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, k, dtype=np.float64))
    return env


def fft_filter(
    signal: np.ndarray,
    sr: int = SAMPLE_RATE,
    lowcut: float | None = None,
    highcut: float | None = None,
    order: int = 2,
) -> np.ndarray:
    """Zero-phase smooth Butterworth-magnitude filter via zero-padded FFT."""
    n = len(signal)
    if n == 0:
        return signal.copy()
    pad = min(8192, max(1024, n // 4))
    n_fft = _next_pow2(n + pad)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    spec = np.fft.rfft(signal, n=n_fft)

    gain = np.ones_like(freqs)
    if lowcut is not None and lowcut > 0.0:
        ratio = np.divide(lowcut, np.maximum(freqs, 1e-9))
        gain /= np.sqrt(1.0 + np.power(ratio, 2 * order))
        gain[0] = 0.0
    if highcut is not None and highcut > 0.0:
        ratio = freqs / highcut
        gain /= np.sqrt(1.0 + np.power(ratio, 2 * order))

    out = np.fft.irfft(spec * gain, n=n_fft)[:n]
    return out


def fft_peak_eq(
    signal: np.ndarray,
    center_hz: float,
    q: float,
    gain_db: float,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Smooth bell EQ filter in the frequency domain."""
    n = len(signal)
    if n == 0 or abs(gain_db) < 1e-4:
        return signal.copy()
    pad = min(4096, max(1024, n // 4))
    n_fft = _next_pow2(n + pad)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    spec = np.fft.rfft(signal, n=n_fft)

    bw = center_hz / max(q, 0.25)
    dist = (freqs - center_hz) / max(bw, 1.0)
    bell = 1.0 / (1.0 + dist * dist)
    linear_gain = 10.0 ** ((gain_db * bell) / 20.0)
    return np.fft.irfft(spec * linear_gain, n=n_fft)[:n]


def fft_convolve_1d(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Exact linear 1D convolution via radix-2 FFT, returning len(signal) samples."""
    n = len(signal)
    m = len(kernel)
    n_fft = _next_pow2(n + m - 1)
    y = np.fft.irfft(np.fft.rfft(signal, n=n_fft) * np.fft.rfft(kernel, n=n_fft), n=n_fft)
    return y[:n]


def pan_stereo(mono: np.ndarray, pan: float | np.ndarray) -> np.ndarray:
    """Constant-power stereo panning (-1.0 left, 0.0 center, +1.0 right)."""
    p = np.clip(pan, -1.0, 1.0)
    angle = (p + 1.0) * (math.pi * 0.25)
    left = mono * np.cos(angle)
    right = mono * np.sin(angle)
    return np.column_stack((left, right))


def mix_at(
    bus: np.ndarray,
    clip: np.ndarray,
    start_sec: float,
    gain: float = 1.0,
    sr: int = SAMPLE_RATE,
) -> None:
    """Add a stereo clip onto a stereo bus at `start_sec` with sample accuracy."""
    idx = int(round(start_sec * sr))
    if idx >= len(bus):
        return
    src_start = 0
    if idx < 0:
        src_start = -idx
        idx = 0
    n = min(len(clip) - src_start, len(bus) - idx)
    if n <= 0:
        return
    bus[idx : idx + n] += clip[src_start : src_start + n] * gain


def colored_noise(
    n: int,
    rng: np.random.Generator,
    exponent: float = 1.0,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Generate unit-RMS 1/f^exponent noise deterministically via spectral shaping."""
    white = rng.standard_normal(n)
    n_fft = _next_pow2(n)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    spec = np.fft.rfft(white, n=n_fft)
    scale = np.zeros_like(freqs)
    scale[1:] = np.power(freqs[1:], -0.5 * exponent)
    shaped = np.fft.irfft(spec * scale, n=n_fft)[:n]
    rms = float(np.sqrt(np.mean(shaped * shaped)) + 1e-12)
    return shaped / rms


def modal_ping(
    duration: float,
    modes: list[tuple[float, float, float]],
    sr: int = SAMPLE_RATE,
    attack_ms: float = 0.6,
) -> np.ndarray:
    """Sum of exponentially damped physical resonances: (freq_hz, amp, decay_sec)."""
    n = max(1, int(round(duration * sr)))
    t = np.arange(n, dtype=np.float64) / sr
    out = np.zeros(n, dtype=np.float64)
    for freq, amp, decay in modes:
        out += amp * np.sin(2.0 * math.pi * freq * t) * np.exp(-t / max(decay, 1e-4))
    attack_samples = max(1, int(round(attack_ms * 1e-3 * sr)))
    out *= _smooth_fade(n, fade_in=attack_samples, fade_out=min(n // 6, 480))
    return out


def wooden_body_ir(sr: int = SAMPLE_RATE) -> np.ndarray:
    """Compact acoustic wooden soundboard impulse response (~95 ms)."""
    n = int(round(0.095 * sr))
    t = np.arange(n, dtype=np.float64) / sr
    ir = np.zeros(n, dtype=np.float64)
    ir[0] = 0.72
    # Spruce/maple soundboard resonant modes (D-tuned dark chamber)
    modes = [
        (110.0, 0.16, 0.032),
        (184.0, 0.14, 0.026),
        (292.0, 0.11, 0.020),
        (458.0, 0.08, 0.015),
        (715.0, 0.05, 0.010),
        (1180.0, 0.028, 0.006),
    ]
    for freq, amp, decay in modes:
        ir += amp * np.sin(2.0 * math.pi * freq * t) * np.exp(-t / decay)
    ir *= _smooth_fade(n, fade_in=0, fade_out=int(0.025 * sr))
    ir /= np.sqrt(np.sum(ir * ir)) + 1e-12
    return ir


def karplus_strong_single(
    freq: float,
    duration: float,
    rng: np.random.Generator,
    brightness: float = 0.55,
    decay_time: float = 3.2,
    pluck_pos: float = 0.18,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Block-wise Karplus-Strong waveguide with zero-phase damping and exact pitch."""
    n_samples = int(round(duration * sr))
    period_f = sr / max(freq, 25.0)
    period = max(4, int(math.floor(period_f)))
    frac = period_f - period

    # Initial string displacement excitation: warm burst + soft flesh impulse
    exc = rng.standard_normal(period)
    exc = fft_filter(exc, sr=sr, lowcut=55.0, highcut=1400.0 + 5200.0 * brightness, order=2)
    flesh = np.sin(np.linspace(0.0, math.pi, period, dtype=np.float64)) ** 1.6
    exc = 0.78 * (exc / (np.max(np.abs(exc)) + 1e-9)) + 0.22 * flesh

    # Pluck-position comb notch (authentic harp finger placement along string)
    comb_shift = max(1, min(period - 1, int(round(pluck_pos * period))))
    exc = exc - 0.72 * np.roll(exc, comb_shift)
    exc -= np.mean(exc)
    exc /= np.max(np.abs(exc)) + 1e-9

    # Per-period loss factor tuned to achieve `decay_time` (-60 dB = 1e-3)
    cycles_per_sec = freq
    loop_gain = math.exp(math.log(0.0012) / max(decay_time * cycles_per_sec, 1.0))
    loop_gain = min(0.9995, max(0.92, loop_gain))

    # Zero-phase symmetric 3-tap lowpass weight (controls high-frequency damping)
    smooth_a = np.clip(0.035 + (1.0 - brightness) * 0.14, 0.02, 0.22)

    out = np.zeros(n_samples, dtype=np.float64)
    buf = exc.copy()
    prev_tail = 0.0
    pos = 0

    while pos < n_samples:
        chunk = min(period, n_samples - pos)
        out[pos : pos + chunk] = buf[:chunk]
        pos += chunk

        # Fractional-delay linear interpolation (preserves exact tuning)
        shifted = np.empty_like(buf)
        shifted[0] = prev_tail
        shifted[1:] = buf[:-1]
        prev_tail = float(buf[-1])
        delayed = (1.0 - frac) * buf + frac * shifted

        # Zero-phase 3-tap symmetric smoothing (no pitch detuning)
        left_nb = np.empty_like(delayed)
        left_nb[0] = delayed[0]
        left_nb[1:] = delayed[:-1]
        right_nb = np.empty_like(delayed)
        right_nb[-1] = delayed[-1]
        right_nb[:-1] = delayed[1:]

        buf = loop_gain * ((1.0 - 2.0 * smooth_a) * delayed + smooth_a * (left_nb + right_nb))
        buf -= 0.0005 * np.mean(buf)  # gentle DC stabilization

    # Subtle attack ramp (finger releasing string) + clean end fade
    out *= _smooth_fade(n_samples, fade_in=max(12, int(0.0018 * sr)), fade_out=int(0.18 * sr))
    return out


def synth_vibrating_harp_string(
    freq: float,
    duration: float,
    pan: float,
    velocity: float,
    rng: np.random.Generator,
    body_ir: np.ndarray,
    pluck_pos: float = 0.18,
    decay_time: float = 3.4,
    brightness: float = 0.55,
    shimmer_hz: float = 0.36,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Dual-polarization plucked harp string with physical beating and finger brush."""
    # Two orthogonal polarization modes (parallel & perpendicular to soundboard)
    detune_ratio = shimmer_hz / max(freq, 40.0)
    mode_a = karplus_strong_single(
        freq=freq,
        duration=duration,
        rng=rng,
        brightness=brightness,
        decay_time=decay_time,
        pluck_pos=pluck_pos,
        sr=sr,
    )
    mode_b = karplus_strong_single(
        freq=freq * (1.0 + detune_ratio),
        duration=duration,
        rng=rng,
        brightness=max(0.2, brightness * 0.86),
        decay_time=decay_time * 1.16,
        pluck_pos=min(0.45, pluck_pos + 0.045),
        sr=sr,
    )

    # Combine modes + gentle sympathetic harmonic bloom
    n = len(mode_a)
    t = np.arange(n, dtype=np.float64) / sr
    # Subtle amplitude undulation from bridge coupling
    bridge_motion = 1.0 + 0.07 * np.sin(2.0 * math.pi * (shimmer_hz * 1.6 + 0.2) * t)
    core = (0.62 * mode_a + 0.44 * mode_b) * bridge_motion

    # Soundboard wooden body coupling
    body = fft_convolve_1d(core, body_ir)
    string_sig = 0.56 * core + 0.44 * body

    # Intimate fingertip-on-gut-string brush transient right at pluck onset
    brush_len = int(0.022 * sr)
    if brush_len < n:
        bt = np.arange(brush_len, dtype=np.float64) / sr
        brush_noise = rng.standard_normal(brush_len)
        brush_noise = fft_filter(brush_noise, sr=sr, lowcut=1200.0, highcut=5200.0, order=2)
        brush_env = np.sin(math.pi * bt / (brush_len / sr)) ** 2 * np.exp(-bt / 0.008)
        brush_sig = brush_noise / (np.max(np.abs(brush_noise)) + 1e-9) * brush_env * 0.095
        string_sig[:brush_len] += brush_sig

    # Slight stereo spread between the two physical polarizations (mono-safe)
    peak = float(np.max(np.abs(string_sig)) + 1e-9)
    string_sig = (string_sig / peak) * velocity

    pan_l = float(np.clip(pan - 0.14, -0.86, 0.86))
    pan_r = float(np.clip(pan + 0.14, -0.86, 0.86))
    stereo = 0.60 * pan_stereo(string_sig, pan) + 0.20 * pan_stereo(
        (mode_a / (np.max(np.abs(mode_a)) + 1e-9)) * velocity, pan_l
    ) + 0.20 * pan_stereo(
        (mode_b / (np.max(np.abs(mode_b)) + 1e-9)) * velocity, pan_r
    )
    return stereo


# ---------------------------------------------------------------------------
# Section builders (each aligned to the film's exact frame beats)
# ---------------------------------------------------------------------------


def build_dark_studio_ambience(rng: np.random.Generator) -> np.ndarray:
    """0.0 - 18.0 s: Quiet dark studio room tone and subtle wooden chamber stillness."""
    t = np.arange(N_FRAMES, dtype=np.float64) / SAMPLE_RATE

    # Coherent low-frequency dark studio air (centered for clean mono)
    low_air = colored_noise(N_FRAMES, rng, exponent=1.55)
    low_air = fft_filter(low_air, lowcut=28.0, highcut=155.0, order=2)

    # Gentle stereo room presence (decorrelated mid-air, dark rolloff above 1.2 kHz)
    air_mid = colored_noise(N_FRAMES, rng, exponent=1.2)
    air_mid = fft_filter(air_mid, lowcut=140.0, highcut=1150.0, order=2)
    air_side = colored_noise(N_FRAMES, rng, exponent=1.25)
    air_side = fft_filter(air_side, lowcut=220.0, highcut=950.0, order=2)

    # Slow organic air breath modulation
    breath_l = 0.88 + 0.12 * np.sin(2.0 * math.pi * 0.11 * t + 0.3)
    breath_r = 0.88 + 0.12 * np.sin(2.0 * math.pi * 0.13 * t + 1.4)

    # Barely-there dark chamber sympathetic hum (D2 + A2) felt as stillness
    chamber = (
        0.55 * np.sin(2.0 * math.pi * 73.42 * t + 0.4)
        + 0.30 * np.sin(2.0 * math.pi * 110.0 * t + 1.1)
    ) * (0.75 + 0.25 * np.sin(2.0 * math.pi * 0.08 * t))

    left = 0.0155 * low_air + 0.0062 * (air_mid + 0.48 * air_side) * breath_l + 0.0022 * chamber
    right = 0.0155 * low_air + 0.0062 * (air_mid - 0.48 * air_side) * breath_r + 0.0022 * chamber
    stereo = np.column_stack((left, right))

    # Gentle narrative contour: quiet intro, slight lift during tension, whisper-quiet tail
    contour = np.ones(N_FRAMES, dtype=np.float64)
    # Fade in smoothly over 0.0 - 0.55 s
    fi = int(0.55 * SAMPLE_RATE)
    contour[:fi] = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fi))
    # Subtle dip during 16.0 - 18.0 s tail, ending cleanly at zero by 17.95 s
    tail_start = int(15.8 * SAMPLE_RATE)
    tail_end = int(17.95 * SAMPLE_RATE)
    tail_n = tail_end - tail_start
    contour[tail_start:tail_end] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, tail_n))
    contour[tail_end:] = 0.0

    return stereo * contour[:, None]


def build_contact_click(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """1.80 s: Intimate close-mic small contact click as fingers catch the thread."""
    dur = 0.42
    n = int(round(dur * SAMPLE_RATE))
    sig = np.zeros(n, dtype=np.float64)

    # Pre-touch tiny dry-skin / thread-eyelets graze (14 ms before the click)
    pre_len = int(0.016 * SAMPLE_RATE)
    pre_noise = fft_filter(rng.standard_normal(pre_len), lowcut=1800.0, highcut=6800.0, order=2)
    pre_noise /= np.max(np.abs(pre_noise)) + 1e-9
    pre_env = np.linspace(0.0, 1.0, pre_len) ** 2.2 * np.exp(-np.linspace(0.0, 2.0, pre_len))
    sig[:pre_len] += 0.042 * pre_noise * pre_env

    # Crisp primary contact transient at +15 ms (so caller places clip at 1.785 s -> peak at 1.800 s)
    c0 = int(0.015 * SAMPLE_RATE)
    imp_len = int(0.006 * SAMPLE_RATE)
    imp_noise = fft_filter(rng.standard_normal(imp_len), lowcut=2400.0, highcut=9500.0, order=2)
    imp_noise /= np.max(np.abs(imp_noise)) + 1e-9
    it = np.arange(imp_len, dtype=np.float64) / SAMPLE_RATE
    imp_env = np.exp(-it / 0.00095) * _smooth_fade(imp_len, fade_in=6, fade_out=32)
    sig[c0 : c0 + imp_len] += 0.28 * imp_noise * imp_env

    # Small physical wooden/brass eyelet body knock
    knock = modal_ping(
        duration=0.14,
        modes=[
            (315.0, 0.15, 0.016),
            (890.0, 0.22, 0.012),
            (2180.0, 0.19, 0.008),
            (4350.0, 0.11, 0.0045),
        ],
        attack_ms=0.25,
    )
    sig[c0 : c0 + len(knock)] += 0.34 * knock

    # Subtle ghost ping of the touched taut thread (foreshadowing D / A harmony)
    ghost = modal_ping(
        duration=0.38,
        modes=[
            (587.33, 0.032, 0.14),
            (880.00, 0.018, 0.11),
            (1760.0, 0.008, 0.065),
        ],
        attack_ms=1.2,
    )
    sig[c0 : c0 + len(ghost)] += ghost

    stereo = pan_stereo(sig, -0.08)
    return stereo, 1.785


def build_fabric_and_rosin_tension(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """2.0 - 6.0 s: Rising fabric unraveling micro-fibers and bowed rosin tension."""
    start_sec = 2.02
    dur = 3.96  # ends cleanly at 5.98 s with a brief dramatic poise before 6.04 s harp
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    u = t / dur  # normalized tension progress 0 -> 1

    # --- Layer 1: Fabric unraveling (woven linen rub + accelerating stitch pops) ---
    fabric_l = np.zeros(n, dtype=np.float64)
    fabric_r = np.zeros(n, dtype=np.float64)

    # Accelerating discrete fiber/stitch release ticks from sparse -> dense
    cur_t = 0.06
    while cur_t < dur - 0.10:
        prog = cur_t / dur
        # Rate accelerates from ~5.5 ticks/s to ~36 ticks/s with organic jitter
        rate = 5.5 + 31.0 * (prog ** 1.65)
        step = rng.exponential(1.0 / rate)
        step = float(np.clip(step, 0.011, 0.24))
        cur_t += step
        if cur_t >= dur - 0.08:
            break

        idx = int(round(cur_t * SAMPLE_RATE))
        # Each stitch pop: tiny damped fiber snap with rising centroid
        base_f = rng.uniform(950.0, 2100.0) * (1.0 + 0.85 * prog)
        pop_len = int(round(rng.uniform(0.005, 0.016) * SAMPLE_RATE))
        if idx + pop_len >= n:
            continue
        pt = np.arange(pop_len, dtype=np.float64) / SAMPLE_RATE
        decay = rng.uniform(0.0012, 0.0038)
        grain = (
            0.55 * np.sin(2.0 * math.pi * base_f * pt)
            + 0.30 * np.sin(2.0 * math.pi * (base_f * 1.63) * pt + 0.9)
            + 0.45 * rng.standard_normal(pop_len)
        ) * np.exp(-pt / decay)
        grain *= _smooth_fade(pop_len, fade_in=4, fade_out=min(24, pop_len // 3))
        amp = (0.022 + 0.095 * (prog ** 1.35)) * rng.uniform(0.55, 1.35)

        # Thread slowly draws from slightly left (-0.30) toward center-right (+0.22)
        pan_pos = float(np.clip(-0.30 + 0.52 * prog + rng.uniform(-0.14, 0.14), -0.58, 0.58))
        ang = (pan_pos + 1.0) * (math.pi * 0.25)
        fabric_l[idx : idx + pop_len] += grain * amp * math.cos(ang)
        fabric_r[idx : idx + pop_len] += grain * amp * math.sin(ang)

    # Continuous woven cloth / silk thread glide (dual-band rising brightness)
    raw_cloth = rng.standard_normal(n)
    cloth_low = fft_filter(raw_cloth, lowcut=750.0, highcut=2600.0, order=2)
    cloth_high = fft_filter(raw_cloth, lowcut=2400.0, highcut=6800.0, order=2)
    cloth_low /= np.sqrt(np.mean(cloth_low * cloth_low)) + 1e-9
    cloth_high /= np.sqrt(np.mean(cloth_high * cloth_high)) + 1e-9

    # Hand-pull speed micro-fluctuations (human organic pull, not a machine ramp)
    pull_mod = (
        0.78
        + 0.14 * np.sin(2.0 * math.pi * 1.15 * t + 0.2)
        + 0.08 * np.sin(2.0 * math.pi * 2.75 * t + 1.5)
    )
    cloth_sig = (
        cloth_low * (0.010 + 0.036 * (u ** 1.1))
        + cloth_high * (0.004 + 0.042 * (u ** 2.0))
    ) * pull_mod
    cloth_pan = -0.26 + 0.44 * u
    cloth_stereo = pan_stereo(cloth_sig, cloth_pan)

    fabric_stereo = np.column_stack((fabric_l, fabric_r)) + cloth_stereo
    fabric_stereo[:, 0] = fft_filter(fabric_stereo[:, 0], lowcut=260.0, highcut=8200.0, order=2)
    fabric_stereo[:, 1] = fft_filter(fabric_stereo[:, 1], lowcut=260.0, highcut=8200.0, order=2)

    # --- Layer 2: Rosin-coated taut thread stick-slip friction tension ---
    # Pitch tightens continuously from warm D3 (146.8 Hz) up an octave to D4 (293.66 Hz)
    # with subtle realistic hand-tremor vibrato and stick-slip grit.
    jitter_noise = fft_filter(rng.standard_normal(n), lowcut=0.5, highcut=11.0, order=2)
    jitter_noise /= np.max(np.abs(jitter_noise)) + 1e-9

    f_inst = 146.83 * np.power(2.0, 0.96 * (u ** 1.55)) * (1.0 + 0.008 * jitter_noise)
    phase = 2.0 * math.pi * np.cumsum(f_inst) / SAMPLE_RATE

    # Band-limited bowed stick-slip waveform (rich odd/even bowed harmonics with soft rolloff)
    bow_tone = np.zeros(n, dtype=np.float64)
    for k in range(1, 13):
        # Higher harmonics blossom as bow/pull pressure intensifies
        harm_env = np.clip((u * 1.25 - (k - 1) * 0.055), 0.0, 1.0) ** 1.1
        amp_k = (1.0 / (k ** 1.18)) * (0.45 + 0.55 * harm_env)
        # Subtle phase offset for realistic asymmetric stick-slip teeth
        bow_tone += amp_k * np.sin(k * phase + 0.15 * k)

    # Rosin scratchy micro-grit coupled to the stick-slip phase
    rosin_grit = fft_filter(rng.standard_normal(n), lowcut=1400.0, highcut=5400.0, order=2)
    rosin_grit /= np.sqrt(np.mean(rosin_grit * rosin_grit)) + 1e-9
    stick_gate = 0.55 + 0.45 * np.maximum(0.0, np.sin(phase))
    rosin_raw = bow_tone * 0.115 + rosin_grit * stick_gate * (0.015 + 0.048 * (u ** 1.4))

    # Acoustic wooden body resonance around cello/harp chamber formants
    rosin_raw = fft_peak_eq(rosin_raw, center_hz=285.0, q=2.2, gain_db=4.5)
    rosin_raw = fft_peak_eq(rosin_raw, center_hz=640.0, q=2.6, gain_db=3.0)
    rosin_raw = fft_peak_eq(rosin_raw, center_hz=2350.0, q=1.8, gain_db=2.0)

    # Rosin tension envelope: enters quietly around +0.35 s (t=2.37 s), swells to peak at 5.84 s,
    # then catches sharply at 5.95 s (a tight thread-taut breath before the harp blooms)
    rosin_env = np.zeros(n, dtype=np.float64)
    r_start = int(0.32 * SAMPLE_RATE)
    r_peak = int(3.78 * SAMPLE_RATE)
    r_end = int(3.93 * SAMPLE_RATE)
    rise_x = np.linspace(0.0, 1.0, r_peak - r_start)
    rosin_env[r_start:r_peak] = (rise_x ** 1.75) * (0.86 + 0.14 * np.sin(2.0 * math.pi * 1.4 * rise_x))
    rosin_env[r_peak:r_end] = 0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, r_end - r_peak))

    rosin_sig = rosin_raw * rosin_env
    # Gentle stereo movement opposite fabric slightly for spacious depth, staying mono-safe
    rosin_pan = 0.18 - 0.34 * u
    rosin_stereo = pan_stereo(rosin_sig, rosin_pan)

    # Tiny taut-thread final wood creak right at tension apex (5.80 s -> offset 3.78 s)
    creak_offset = int(3.74 * SAMPLE_RATE)
    creak_clicks = [0.0, 0.028, 0.052, 0.071]
    creak_bus = np.zeros(n, dtype=np.float64)
    for j, dt in enumerate(creak_clicks):
        ci = creak_offset + int(round(dt * SAMPLE_RATE))
        tick = modal_ping(
            duration=0.045,
            modes=[
                (420.0 + j * 45.0, 0.16, 0.010),
                (1280.0 + j * 110.0, 0.14, 0.007),
                (2950.0, 0.08, 0.004),
            ],
            attack_ms=0.35,
        )
        end_ci = min(n, ci + len(tick))
        creak_bus[ci:end_ci] += tick[: end_ci - ci] * (0.14 + 0.05 * j)

    combined = fabric_stereo + rosin_stereo + pan_stereo(creak_bus, -0.05)
    # Clean outer envelope
    env = _smooth_fade(n, fade_in=int(0.18 * SAMPLE_RATE), fade_out=int(0.09 * SAMPLE_RATE))
    return combined * env[:, None], start_sec


def build_stereo_harp_sweep(
    rng: np.random.Generator, body_ir: np.ndarray
) -> tuple[np.ndarray, float]:
    """6.0 - 10.5 s: Distinctive vibrating harp string sweep in stereo.

    Designed as a single organic, expressive physical gesture (NOT a repetitive
    synth arpeggio):
      1. Warm low-to-high stereophonic string sweep (6.05 - 7.55 s) traveling
         left -> right across a lush D-minor-9 / Dorian acoustic voicing.
      2. A lingering resonant counter-touch (8.18 - 9.12 s) that lands on a
         vibrating high-mid hero string (A4 + sympathetic D3/E5) shimmering
         until the mechanical latch engages at 10.58 s.
    """
    start_sec = 6.02
    dur = 4.95  # allows natural damped bleed right into the 10.58 s latch
    bus = np.zeros((int(round(dur * SAMPLE_RATE)), 2), dtype=np.float64)

    # Non-uniform organic sweep timings (seconds relative to start_sec = 6.02 s)
    # Voicing: D2, A2, D3, E3, F3, A3, C4, E4, F4, A4, D5 (dark cinematic D minor 9)
    primary_sweep = [
        # (offset_s, freq_hz, pan, velocity, decay_s, brightness, pluck_pos, shimmer_hz)
        (0.03, 73.42,  -0.38, 0.36, 4.3, 0.44, 0.22, 0.26),  # D2 warm anchor
        (0.19, 110.00, -0.74, 0.31, 4.0, 0.48, 0.20, 0.30),  # A2 far left
        (0.37, 146.83, -0.62, 0.34, 3.8, 0.52, 0.19, 0.34),  # D3
        (0.52, 164.81, -0.44, 0.28, 3.6, 0.56, 0.18, 0.38),  # E3 (9th color)
        (0.66, 174.61, -0.22, 0.30, 3.5, 0.58, 0.18, 0.40),  # F3
        (0.79, 220.00,  0.02, 0.35, 3.5, 0.60, 0.17, 0.44),  # A3 center
        (0.91, 261.63,  0.26, 0.33, 3.4, 0.63, 0.16, 0.47),  # C4
        (1.04, 329.63,  0.48, 0.37, 3.3, 0.66, 0.16, 0.52),  # E4
        (1.19, 349.23,  0.62, 0.34, 3.2, 0.65, 0.15, 0.55),  # F4
        (1.36, 440.00,  0.74, 0.44, 3.5, 0.70, 0.15, 0.59),  # A4 bright right bloom
        (1.56, 587.33,  0.78, 0.42, 3.4, 0.68, 0.14, 0.64),  # D5 airy right crest
    ]

    # Delicate answering pluck gesture sweeping subtly back toward center-left,
    # ending in a single unmistakable vibrating string singing through 9.1 - 10.5 s.
    answering_touch = [
        (2.18, 659.25,  0.58, 0.25, 2.7, 0.58, 0.15, 0.66),  # E5 delicate harmonic brush
        (2.44, 523.25,  0.28, 0.23, 2.6, 0.54, 0.16, 0.55),  # C5
        (2.74, 440.00, -0.28, 0.35, 2.9, 0.62, 0.17, 0.52),  # A4 vibrating focal string
        (3.08, 293.66, -0.46, 0.38, 2.7, 0.54, 0.19, 0.42),  # D4 resonant center-left settle
        (3.11, 146.83,  0.12, 0.26, 2.7, 0.40, 0.24, 0.31),  # D3 sympathetic low octave
    ]

    for note in primary_sweep + answering_touch:
        offset_s, freq, pan, vel, decay_s, bright, ppos, shimmer = note
        remaining = max(0.4, dur - offset_s)
        note_dur = min(decay_s + 0.35, remaining)
        string_clip = synth_vibrating_harp_string(
            freq=freq,
            duration=note_dur,
            pan=pan,
            velocity=vel,
            rng=rng,
            body_ir=body_ir,
            pluck_pos=ppos,
            decay_time=decay_s,
            brightness=bright,
            shimmer_hz=shimmer,
        )
        mix_at(bus, string_clip, offset_s, gain=1.0)

    # Subtle hand-across-strings acoustic air sweep beneath the primary glissando (6.05 - 7.60 s)
    gliss_n = int(1.65 * SAMPLE_RATE)
    gt = np.arange(gliss_n, dtype=np.float64) / SAMPLE_RATE
    gliss_air = fft_filter(rng.standard_normal(gliss_n), lowcut=900.0, highcut=4200.0, order=2)
    gliss_air /= np.sqrt(np.mean(gliss_air * gliss_air)) + 1e-9
    gliss_env = np.sin(math.pi * gt / 1.65) ** 1.7 * 0.012
    gliss_pan = np.linspace(-0.55, 0.62, gliss_n)
    mix_at(bus, pan_stereo(gliss_air * gliss_env, gliss_pan), 0.02, gain=1.0)

    # Gentle felt-damper attenuation starting at 10.55 s (offset 4.53 s) when the latch catches
    damp_start = int(4.53 * SAMPLE_RATE)
    damp_len = len(bus) - damp_start
    if damp_len > 0:
        damp_curve = np.exp(-np.linspace(0.0, 5.2, damp_len))
        damp_curve *= _smooth_fade(damp_len, fade_in=0, fade_out=min(damp_len, 1800))
        bus[damp_start:] *= damp_curve[:, None]

    return bus, start_sec


def build_latch_and_film_strips(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """10.5 - 14.0 s: Mechanical latch and 3 closely spaced film strips snapping straight."""
    start_sec = 10.50
    dur = 3.55
    bus = np.zeros((int(round(dur * SAMPLE_RATE)), 2), dtype=np.float64)

    # --- 1. Mechanical Latch at 10.60 s (offset 0.10 s) ---
    # Two-stage precision brass/film-gate latch: spring lift (0.08 s) -> decisive seat (0.125 s)
    pre_tick = modal_ping(
        duration=0.045,
        modes=[
            (1420.0, 0.16, 0.0045),
            (3650.0, 0.14, 0.0032),
            (6100.0, 0.08, 0.0022),
        ],
        attack_ms=0.18,
    )
    mix_at(bus, pan_stereo(pre_tick * 0.42, -0.06), 0.080)

    # Main metallic/chassis latch engagement
    latch_len = int(0.18 * SAMPLE_RATE)
    lt = np.arange(latch_len, dtype=np.float64) / SAMPLE_RATE
    latch_burst = fft_filter(rng.standard_normal(latch_len), lowcut=1500.0, highcut=9200.0, order=2)
    latch_burst /= np.max(np.abs(latch_burst)) + 1e-9
    latch_click = latch_burst * np.exp(-lt / 0.0018) * 0.42
    latch_body = modal_ping(
        duration=0.18,
        modes=[
            (132.0, 0.34, 0.024),   # solid chassis thud
            (460.0, 0.24, 0.015),   # brass pin seat
            (1680.0, 0.26, 0.010),  # detent click
            (3820.0, 0.22, 0.006),  # metallic sheen
            (5940.0, 0.12, 0.004),
        ],
        attack_ms=0.22,
    )
    latch_sig = latch_click + 0.55 * latch_body
    # Tiny spring settle micro-click 34 ms after engagement
    spring_settle = modal_ping(
        duration=0.06,
        modes=[(1120.0, 0.11, 0.008), (2840.0, 0.09, 0.005)],
        attack_ms=0.2,
    )
    mix_at(bus, pan_stereo(latch_sig * 0.64, -0.04), 0.125)
    mix_at(bus, pan_stereo(spring_settle * 0.28, 0.03), 0.160)

    # --- 2. Three closely spaced film strips snapping straight ---
    # Placed at 11.28 s, 11.79 s, 12.28 s (offsets 0.78 s, 1.29 s, 1.78 s),
    # spaced ~0.50 s apart across Left (-0.46), Center (0.00), Right (+0.46).
    strips = [
        # (offset_s, pan, pitch_scale, gain)
        (0.78, -0.46, 0.94, 0.68),
        (1.29,  0.00, 1.00, 0.72),
        (1.78,  0.46, 1.08, 0.76),
    ]

    for idx_s, (offset_s, pan, pscale, gain) in enumerate(strips):
        strip_dur = 0.72
        sn = int(round(strip_dur * SAMPLE_RATE))
        sig = np.zeros(sn, dtype=np.float64)

        # (a) Celluloid ribbon whip-flick (32 ms lead-in right before taut snap)
        whip_n = int(0.036 * SAMPLE_RATE)
        wt = np.arange(whip_n, dtype=np.float64) / SAMPLE_RATE
        whip_noise = fft_filter(rng.standard_normal(whip_n), lowcut=750.0, highcut=4400.0, order=2)
        whip_noise /= np.max(np.abs(whip_noise)) + 1e-9
        whip_env = (wt / (whip_n / SAMPLE_RATE)) ** 2.3 * np.exp(-np.maximum(0.0, wt - 0.028) / 0.005)
        sig[:whip_n] += 0.16 * whip_noise * whip_env

        # (b) Crisp taut acetate/celluloid snap at +32 ms
        s0 = int(0.032 * SAMPLE_RATE)
        snap_n = int(0.018 * SAMPLE_RATE)
        st = np.arange(snap_n, dtype=np.float64) / SAMPLE_RATE
        # Rapid pitch-down membrane pop (film snapping taut across tension rollers)
        f_pop = (380.0 * pscale) * np.exp(-st / 0.0045) + (145.0 * pscale)
        pop_tone = np.sin(2.0 * math.pi * np.cumsum(f_pop) / SAMPLE_RATE) * np.exp(-st / 0.009)
        pop_crack = fft_filter(rng.standard_normal(snap_n), lowcut=1200.0, highcut=7800.0, order=2)
        pop_crack /= np.max(np.abs(pop_crack)) + 1e-9
        pop_crack *= np.exp(-st / 0.0019)

        # Celluloid ribbon ring + wooden rail stop
        ribbon_body = modal_ping(
            duration=0.22,
            modes=[
                (165.0 * pscale, 0.28, 0.024),
                (310.0 * pscale, 0.26, 0.018),
                (790.0 * pscale, 0.22, 0.014),
                (1720.0 * pscale, 0.20, 0.009),
                (3480.0 * pscale, 0.13, 0.005),
            ],
            attack_ms=0.20,
        )
        sig[s0 : s0 + snap_n] += 0.42 * pop_tone + 0.34 * pop_crack
        sig[s0 : s0 + len(ribbon_body)] += 0.46 * ribbon_body

        # (c) Micro-flutter settling rebounds (film strip damping straight into frame)
        rebounds = [
            (0.023, 0.26, 1.15),
            (0.054, 0.14, 1.28),
            (0.095, 0.075, 1.40),
        ]
        if idx_s == 2:
            # Final third strip adds one tiny decisive settle lock at +145 ms
            rebounds.append((0.145, 0.065, 1.55))

        for r_dt, r_amp, r_pitch in rebounds:
            r0 = s0 + int(round(r_dt * SAMPLE_RATE))
            r_ping = modal_ping(
                duration=0.08,
                modes=[
                    (280.0 * pscale * r_pitch, 0.22, 0.011),
                    (1180.0 * pscale * r_pitch, 0.24, 0.007),
                    (2850.0 * pscale, 0.14, 0.004),
                ],
                attack_ms=0.25,
            )
            rn = min(sn - r0, len(r_ping))
            if rn > 0:
                sig[r0 : r0 + rn] += r_amp * r_ping[:rn]

        # Subtle air settle tail after each strip locks
        settle_n = int(0.18 * SAMPLE_RATE)
        settle_air = fft_filter(rng.standard_normal(settle_n), lowcut=600.0, highcut=2800.0, order=2)
        settle_air /= np.max(np.abs(settle_air)) + 1e-9
        at = np.arange(settle_n, dtype=np.float64) / SAMPLE_RATE
        sig[s0 : s0 + settle_n] += 0.032 * settle_air * np.exp(-at / 0.055)

        sig *= _smooth_fade(sn, fade_in=16, fade_out=int(0.06 * SAMPLE_RATE))
        mix_at(bus, pan_stereo(sig, pan), offset_s - 0.032, gain=gain)

    return bus, start_sec


def build_final_resonant_pull(
    rng: np.random.Generator, body_ir: np.ndarray
) -> tuple[np.ndarray, float]:
    """14.0 - 16.0 s: Final low resonant pull with physical cord tension and deep bloom."""
    start_sec = 14.00
    dur = 3.75  # main pull 14.0-16.0 s, natural acoustic decay extends softly into 16-17.75 s tail
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # --- Layer 1: Low braided-thread / rosin pull draw (14.02 - 14.88 s) ---
    draw_len = int(0.95 * SAMPLE_RATE)
    dt = np.arange(draw_len, dtype=np.float64) / SAMPLE_RATE
    u = dt / 0.95

    # Pitch pulls steadily upward under tension into locked D2 (69.5 Hz -> 73.42 Hz)
    f_draw = 69.5 + 3.92 * (1.0 - np.exp(-3.4 * u))
    ph = 2.0 * math.pi * np.cumsum(f_draw) / SAMPLE_RATE
    draw_tone = (
        0.58 * np.sin(ph)
        + 0.30 * np.sin(2.0 * ph + 0.3)
        + 0.16 * np.sin(3.0 * ph + 0.7)
        + 0.08 * np.sin(4.0 * ph + 1.1)
    )
    # Braided-cord tactile friction texture
    cord_grit = fft_filter(rng.standard_normal(draw_len), lowcut=240.0, highcut=1900.0, order=2)
    cord_grit /= np.sqrt(np.mean(cord_grit * cord_grit)) + 1e-9
    cord_env = (np.sin(math.pi * np.clip(u / 0.92, 0.0, 1.0)) ** 1.3) * np.exp(
        -np.maximum(0.0, u - 0.78) / 0.08
    )
    draw_sig = (draw_tone * 0.14 + cord_grit * (0.036 * (0.4 + 0.6 * u))) * cord_env
    draw_sig = fft_convolve_1d(draw_sig, body_ir)
    draw_sig /= (np.max(np.abs(draw_sig)) + 1e-9) / 0.34

    # --- Layer 2: Deep tactile wood-bridge lock & resonant bass string bloom at 14.76 s ---
    lock_offset = 0.76
    bloom_dur = dur - lock_offset

    # Sub-bass + fundamental D2 (73.42 Hz) waveguide string (centered, massive warmth)
    bass_d2 = karplus_strong_single(
        freq=73.42,
        duration=bloom_dur,
        rng=rng,
        brightness=0.34,
        decay_time=3.1,
        pluck_pos=0.26,
    )
    # Coupled sympathetic fifth A2 (110.0 Hz) + warm octave D3 (146.83 Hz)
    symp_a2 = karplus_strong_single(
        freq=110.00,
        duration=bloom_dur,
        rng=rng,
        brightness=0.38,
        decay_time=2.8,
        pluck_pos=0.22,
    )
    symp_d3 = synth_vibrating_harp_string(
        freq=146.83,
        duration=bloom_dur,
        pan=0.0,
        velocity=0.22,
        rng=rng,
        body_ir=body_ir,
        pluck_pos=0.20,
        decay_time=2.5,
        brightness=0.40,
        shimmer_hz=0.28,
    )

    # Low wooden body thump at pull release (14.76 s)
    thump_n = int(0.45 * SAMPLE_RATE)
    tt = np.arange(thump_n, dtype=np.float64) / SAMPLE_RATE
    f_thump = 86.0 * np.exp(-tt / 0.045) + 52.0
    thump = np.sin(2.0 * math.pi * np.cumsum(f_thump) / SAMPLE_RATE) * np.exp(-tt / 0.14)
    thump *= _smooth_fade(thump_n, fade_in=int(0.004 * SAMPLE_RATE), fade_out=int(0.08 * SAMPLE_RATE))

    # Shape bass waveguide with wooden soundboard body
    bass_body = 0.55 * bass_d2 + 0.45 * fft_convolve_1d(bass_d2, body_ir)
    bass_body /= np.max(np.abs(bass_body)) + 1e-9
    symp_body = 0.50 * symp_a2 + 0.50 * fft_convolve_1d(symp_a2, body_ir)
    symp_body /= np.max(np.abs(symp_body)) + 1e-9

    # Smooth bloom envelope so the pull breathes organically and settles quietly by 16.0 s
    bt = np.arange(len(bass_body), dtype=np.float64) / SAMPLE_RATE
    bloom_env = (1.0 - np.exp(-bt / 0.032)) * np.exp(-bt / 1.05)

    bus = np.zeros((n, 2), dtype=np.float64)
    mix_at(bus, pan_stereo(draw_sig, -0.06), 0.02, gain=0.92)
    mix_at(bus, pan_stereo(bass_body * bloom_env, 0.0), lock_offset, gain=0.46)
    mix_at(bus, pan_stereo(thump, 0.0), lock_offset, gain=0.22)
    mix_at(bus, pan_stereo(symp_body * bloom_env, 0.24), lock_offset + 0.015, gain=0.20)
    mix_at(bus, symp_d3 * bloom_env[:, None], lock_offset + 0.025, gain=0.72)

    # Gentle high harmonic whisper (A3 = 220 Hz, D4 = 293.66 Hz) blooming in stereo
    harm_n = len(bass_body)
    ht = np.arange(harm_n, dtype=np.float64) / SAMPLE_RATE
    whisper_harm = (
        0.028 * np.sin(2.0 * math.pi * 220.0 * ht + 0.5) * np.exp(-ht / 1.25)
        + 0.016 * np.sin(2.0 * math.pi * 293.66 * ht + 1.2) * np.exp(-ht / 1.10)
    ) * (1.0 - np.exp(-ht / 0.18))
    mix_at(bus, pan_stereo(whisper_harm, -0.32), lock_offset + 0.04, gain=1.0)

    # Ensure clean tail fade well before 17.90 s
    bus *= _smooth_fade(n, fade_in=int(0.02 * SAMPLE_RATE), fade_out=int(0.65 * SAMPLE_RATE))[:, None]
    return bus, start_sec


def build_whisper_tail_settle(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """16.0 - 18.0 s: Delicate final silk-thread breath settling into quiet."""
    start_sec = 16.05
    dur = 1.65
    n = int(round(dur * SAMPLE_RATE))
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE

    # Feather-light thread silk exhale settling around 16.25 s
    silk = fft_filter(rng.standard_normal(n), lowcut=1100.0, highcut=3600.0, order=2)
    silk /= np.sqrt(np.mean(silk * silk)) + 1e-9
    silk_env = (
        np.exp(-((t - 0.28) ** 2) / (2.0 * 0.16 * 0.16)) * 0.0055
        + np.exp(-t / 0.55) * 0.0018
    )
    silk_env *= _smooth_fade(n, fade_in=int(0.10 * SAMPLE_RATE), fade_out=int(0.45 * SAMPLE_RATE))

    pan_curve = np.linspace(0.14, 0.0, n)
    return pan_stereo(silk * silk_env, pan_curve), start_sec


# ---------------------------------------------------------------------------
# Dark wooden studio room reverb & mastering chain
# ---------------------------------------------------------------------------


def build_studio_room_ir(rng: np.random.Generator, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Stereo dark wooden studio impulse response (~1.15 s), mono-compatible."""
    dur = 1.15
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # Shared coherent early reflections + gently decorrelated late diffuse tail
    shared_diffuse = colored_noise(n, rng, exponent=0.85, sr=sr)
    side_diffuse = colored_noise(n, rng, exponent=0.95, sr=sr)

    # Dark acoustic absorption: faster high-frequency decay than low-mid decay
    low_tail = fft_filter(shared_diffuse, sr=sr, lowcut=75.0, highcut=900.0, order=2) * np.exp(-t / 0.34)
    mid_tail = fft_filter(shared_diffuse, sr=sr, lowcut=800.0, highcut=3200.0, order=2) * np.exp(-t / 0.22)
    side_tail = fft_filter(side_diffuse, sr=sr, lowcut=240.0, highcut=2600.0, order=2) * np.exp(-t / 0.24)

    # Smooth pre-delay onset (~11 ms)
    onset = 1.0 - np.exp(-np.maximum(0.0, t - 0.010) / 0.018)
    onset[t < 0.010] = 0.0

    ir_l = (0.50 * low_tail + 0.30 * mid_tail + 0.36 * side_tail) * onset
    ir_r = (0.50 * low_tail + 0.30 * mid_tail - 0.36 * side_tail) * onset

    # Subtle studio early reflections (positive polarity for solid mono folddown)
    early_taps = [
        (0.0085, 0.22, 0.16),
        (0.0142, 0.14, 0.21),
        (0.0215, 0.15, 0.12),
        (0.0310, 0.10, 0.13),
        (0.0445, 0.08, 0.07),
    ]
    for tap_t, amp_l, amp_r in early_taps:
        idx = int(round(tap_t * sr))
        if idx < n:
            ir_l[idx] += amp_l
            ir_r[idx] += amp_r

    fade_out = _smooth_fade(n, fade_in=0, fade_out=int(0.18 * sr))
    ir_l = fft_filter(ir_l * fade_out, sr=sr, lowcut=60.0, highcut=4400.0, order=2)
    ir_r = fft_filter(ir_r * fade_out, sr=sr, lowcut=60.0, highcut=4400.0, order=2)

    norm = math.sqrt(float(np.sum(ir_l * ir_l) + np.sum(ir_r * ir_r)) * 0.5) + 1e-12
    return np.column_stack((ir_l / norm, ir_r / norm))


def mono_below_cutoff(stereo: np.ndarray, cutoff_hz: float = 135.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Keep sub/low frequencies mono-centered while preserving stereo air above cutoff."""
    n = len(stereo)
    mid = 0.5 * (stereo[:, 0] + stereo[:, 1])
    side = 0.5 * (stereo[:, 0] - stereo[:, 1])
    side_hp = fft_filter(side, sr=sr, lowcut=cutoff_hz, highcut=None, order=2)
    return np.column_stack((mid + side_hp, mid - side_hp))


def master_stereo(stereo: np.ndarray, target_peak: float = 0.86) -> np.ndarray:
    """Clean studio mastering: subsonic DC filter, low-end mono cohesion, transparent limiter."""
    # 1. Remove subsonic rumble & DC offset
    out = np.column_stack(
        (
            fft_filter(stereo[:, 0], lowcut=24.0, highcut=19_500.0, order=2),
            fft_filter(stereo[:, 1], lowcut=24.0, highcut=19_500.0, order=2),
        )
    )

    # 2. Mono-center bass below 135 Hz for rock-solid headphones + mono playback
    out = mono_below_cutoff(out, cutoff_hz=135.0)

    # 3. Calibrated gain staging (preserve expressive foley dynamics)
    raw_peak = float(np.max(np.abs(out)) + 1e-12)
    if raw_peak > 0.0:
        out = out * (target_peak / raw_peak)

    # 4. Gentle soft-knee safety ceiling (leaves signal untouched below 0.72, rounds peaks smoothly)
    ceiling = 0.89
    knee = 0.72
    mag = np.abs(out)
    over = mag > knee
    if np.any(over):
        excess = (mag[over] - knee) / (ceiling - knee)
        shaped = knee + (ceiling - knee) * np.tanh(excess)
        out[over] = np.sign(out[over]) * shaped

    # 5. Exact edge fades: 4 ms opening ramp, clean 17.25 - 17.95 s whisper fade to digital zero
    fade_in = int(0.004 * SAMPLE_RATE)
    out[:fade_in] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade_in)))[:, None]

    end_fade_start = int(17.25 * SAMPLE_RATE)
    end_fade_stop = int(17.95 * SAMPLE_RATE)
    ef_n = end_fade_stop - end_fade_start
    out[end_fade_start:end_fade_stop] *= (
        0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, ef_n))
    )[:, None]
    out[end_fade_stop:] = 0.0

    return np.clip(out, -1.0, 1.0)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_score(seed: int = 20261130) -> np.ndarray:
    """Render the complete 18.0-second stereo foley score as a float64 (N, 2) array."""
    rng = np.random.default_rng(seed)
    body_ir = wooden_body_ir(SAMPLE_RATE)
    room_ir = build_studio_room_ir(rng, SAMPLE_RATE)

    dry_bus = np.zeros((N_FRAMES, CHANNELS), dtype=np.float64)
    verb_send = np.zeros((N_FRAMES, CHANNELS), dtype=np.float64)

    # 0.0 - 18.0 s: Quiet dark studio ambience (mostly dry room air)
    ambience = build_dark_studio_ambience(rng)
    dry_bus += ambience

    # 1.80 s: Intimate small contact click
    click, click_t = build_contact_click(rng)
    mix_at(dry_bus, click, click_t, gain=0.95)
    mix_at(verb_send, click, click_t, gain=0.14)

    # 2.0 - 6.0 s: Rising fabric unravel & rosin tension
    tension, tension_t = build_fabric_and_rosin_tension(rng)
    mix_at(dry_bus, tension, tension_t, gain=0.92)
    mix_at(verb_send, tension, tension_t, gain=0.22)

    # 6.0 - 10.5 s: Distinctive vibrating stereo harp string sweep
    harp, harp_t = build_stereo_harp_sweep(rng, body_ir)
    mix_at(dry_bus, harp, harp_t, gain=0.96)
    mix_at(verb_send, harp, harp_t, gain=0.34)

    # 10.5 - 14.0 s: Latch + 3 closely spaced film strips snapping straight
    strips, strips_t = build_latch_and_film_strips(rng)
    mix_at(dry_bus, strips, strips_t, gain=1.00)
    mix_at(verb_send, strips, strips_t, gain=0.18)

    # 14.0 - 16.0 s: Final low resonant pull
    pull, pull_t = build_final_resonant_pull(rng, body_ir)
    mix_at(dry_bus, pull, pull_t, gain=1.02)
    mix_at(verb_send, pull, pull_t, gain=0.28)

    # 16.0 - 18.0 s: Whisper quiet tail settle
    tail_settle, tail_t = build_whisper_tail_settle(rng)
    mix_at(dry_bus, tail_settle, tail_t, gain=1.00)
    mix_at(verb_send, tail_settle, tail_t, gain=0.20)

    # Convolve shared studio room reverb send
    wet = np.column_stack(
        (
            fft_convolve_1d(verb_send[:, 0], room_ir[:, 0]),
            fft_convolve_1d(verb_send[:, 1], room_ir[:, 1]),
        )
    )

    mixed = dry_bus + 0.58 * wet
    return master_stereo(mixed, target_peak=0.86)


def write_score(path: Path) -> Path:
    """Render the 18-second stereo foley score and write a 16-bit 48 kHz WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stereo = render_score()
    assert stereo.shape == (N_FRAMES, CHANNELS), f"Unexpected score shape: {stereo.shape}"

    # Deterministic TPDF-like micro-dither (0.5 LSB) before 16-bit quantization
    dither_rng = np.random.default_rng(7719)
    dither = (dither_rng.random(stereo.shape) - dither_rng.random(stereo.shape)) / 32768.0
    pcm = np.round(np.clip(stereo + dither, -1.0, 1.0) * 32767.0).astype("<i2")
    # True digital zero on the final 40 ms tail
    pcm[-int(0.04 * SAMPLE_RATE) :] = 0

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("pull-the-thread.wav"),
        help="Output WAV path (default: pull-the-thread.wav)",
    )
    args = parser.parse_args()
    written = write_score(args.output)
    print(f"Wrote {written} ({DURATION:.1f}s, {SAMPLE_RATE} Hz, stereo 16-bit PCM)")
