#!/usr/bin/env python3
"""
Language Shazam: record audio from a microphone (or read a file) and detect
the spoken language using OpenAI Whisper.
"""

from __future__ import annotations

import argparse
from typing import Dict, Tuple

import numpy as np
import sounddevice as sd
import torch
import whisper
from whisper.tokenizer import LANGUAGES


def _list_devices() -> None:
    try:
        print(sd.query_devices())
    except Exception as exc:  # pragma: no cover - depends on host audio stack
        raise SystemExit(f"Failed to list audio devices: {exc}") from exc


def _record_audio(seconds: float, sample_rate: int, device: str | int | None) -> np.ndarray:
    try:
        frames = int(seconds * sample_rate)
        print(f"Recording {seconds:.1f}s at {sample_rate}Hz...")
        audio = sd.rec(
            frames,
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
        )
        sd.wait()
    except Exception as exc:  # pragma: no cover - depends on host audio stack
        raise SystemExit(f"Failed to record audio: {exc}") from exc
    return audio.reshape(-1)


def _detect_language(
    model: whisper.Whisper, audio: np.ndarray, sample_rate: int
) -> Tuple[str, Dict[str, float]]:
    if sample_rate != 16000:
        # Whisper expects 16kHz; resample with linear interpolation.
        original_length = audio.shape[0]
        target_length = int(original_length * 16000 / sample_rate)
        audio = np.interp(
            np.linspace(0, original_length, target_length, endpoint=False),
            np.arange(original_length),
            audio,
        ).astype(np.float32)

    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio).to(model.device)
    _, probs = model.detect_language(mel)
    best_lang = max(probs, key=probs.get)
    return best_lang, probs


def _format_language(code: str) -> str:
    name = LANGUAGES.get(code, "Unknown").title()
    return f"{name} ({code})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Detect the spoken language from microphone audio."
    )
    parser.add_argument(
        "--seconds",
        type=float,
        default=6.0,
        help="Recording duration in seconds (default: 6).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Sample rate for recording (default: 16000).",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Input device index or name (see --list-devices).",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List audio devices and exit.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Optional path to an audio file instead of microphone recording.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="base",
        help="Whisper model size (tiny, base, small, medium, large).",
    )
    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU even if CUDA is available.",
    )
    parser.add_argument(
        "--top",
        type=int,
        default=5,
        help="Show top-N language candidates (default: 5).",
    )

    args = parser.parse_args(argv)

    if args.list_devices:
        _list_devices()
        return 0

    device: str | int | None
    if args.device is None:
        device = None
    else:
        try:
            device = int(args.device)
        except ValueError:
            device = args.device

    torch_device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    print(f"Loading Whisper model '{args.model}' on {torch_device}...")
    model = whisper.load_model(args.model, device=torch_device)

    if args.input:
        print(f"Loading audio file: {args.input}")
        audio = whisper.load_audio(args.input)
        sample_rate = 16000
    else:
        audio = _record_audio(args.seconds, args.sample_rate, device)
        sample_rate = args.sample_rate

    language, probs = _detect_language(model, audio, sample_rate)

    sorted_probs = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_n = sorted_probs[: max(args.top, 1)]

    best_prob = probs[language]
    print("")
    print(f"Detected language: {_format_language(language)} ({best_prob:.2%})")
    print("Top candidates:")
    for idx, (code, prob) in enumerate(top_n, start=1):
        print(f"{idx}. {_format_language(code)} - {prob:.2%}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
