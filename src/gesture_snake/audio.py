"""Procedural in-memory PCM synth SFX (zero external audio files needed)."""

from __future__ import annotations

import contextlib
import io
import math
import struct
import wave


def _synth_tone_wav(
    notes: list[tuple[float, float, float]],
    sample_rate: int = 22050,
    waveform: str = "sine",
) -> bytes:
    """Build a short mono 16-bit WAV byte stream from (freq_hz, duration_sec, volume) notes."""
    frames = bytearray()
    for freq, duration, volume in notes:
        total = max(1, int(sample_rate * duration))
        for i in range(total):
            t = i / sample_rate
            phase = 2.0 * math.pi * freq * t
            if waveform == "square":
                raw = 1.0 if math.sin(phase) >= 0 else -1.0
            elif waveform == "triangle":
                raw = (2.0 / math.pi) * math.asin(math.sin(phase))
            else:
                raw = math.sin(phase)
            # Smooth attack/release envelope to avoid clicks
            env = 1.0
            fade = max(1, int(total * 0.12))
            if i < fade:
                env = i / fade
            elif i > total - fade:
                env = max(0.0, (total - i) / fade)
            sample = max(-32767, min(32767, int(raw * env * volume * 32767)))
            frames.extend(struct.pack("<h", sample))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(frames))
    return buf.getvalue()


class SoundBank:
    """Optional procedural sound engine with safe fallback if no audio device exists."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self._available = False
        self._sounds: dict[str, object] = {}

        if not enabled:
            return
        try:
            import pygame

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            specs = {
                "eat": ([(520, 0.055, 0.22), (760, 0.065, 0.20)], "triangle"),
                "bonus": (
                    [(660, 0.055, 0.22), (880, 0.055, 0.24), (1180, 0.095, 0.22)],
                    "sine",
                ),
                "turn": ([(300, 0.025, 0.07)], "sine"),
                "pause": ([(420, 0.05, 0.16), (320, 0.07, 0.14)], "triangle"),
                "calibrate": ([(540, 0.06, 0.18), (810, 0.08, 0.18)], "sine"),
                "game_over": (
                    [(300, 0.11, 0.24), (240, 0.12, 0.24), (165, 0.22, 0.22)],
                    "square",
                ),
            }
            for name, (notes, wave_type) in specs.items():
                wav_bytes = _synth_tone_wav(notes, waveform=wave_type)
                self._sounds[name] = pygame.mixer.Sound(file=io.BytesIO(wav_bytes))
            self._available = True
        except Exception:
            self._available = False

    def toggle(self) -> bool:
        self.enabled = not self.enabled
        return self.enabled

    def play(self, name: str) -> None:
        if not self.enabled or not self._available:
            return
        sound = self._sounds.get(name)
        if sound is not None:
            with contextlib.suppress(Exception):
                sound.play()  # type: ignore[attr-defined]
