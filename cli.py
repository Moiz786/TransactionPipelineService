"""
Simple CLI for transcribing a local audio file without spinning up the API.

Usage:
    python cli.py path/to/audio.mp3
"""
import sys
import json

from app.transcriber import transcribe_audio


def main():
    if len(sys.argv) != 2:
        print("Usage: python cli.py <audio_file>")
        sys.exit(1)

    audio_path = sys.argv[1]
    result = transcribe_audio(audio_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
