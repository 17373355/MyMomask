#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from transformers import pipeline


DEFAULT_MODEL = "openai/whisper-tiny.en"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Transcribe an audio file into text for the MoMask demo.")
    parser.add_argument("--audio-path", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_json.parent.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("TRANSFORMERS_CACHE", "/tmp/hf_transformers")
    asr = pipeline("automatic-speech-recognition", model=args.model)
    result = asr(str(args.audio_path))
    payload = {
        "audio_path": str(args.audio_path.resolve()),
        "model": args.model,
        "text": result["text"].strip(),
    }
    args.output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("transcript_ready")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
