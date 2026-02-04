# Language Shazam

Detect the spoken language from microphone audio (or an audio file) using OpenAI Whisper.

## Requirements
- Python 3.10-3.12 (PyTorch does not yet support 3.13).
- `ffmpeg` installed if you want to analyze audio files (not required for mic recording).
- Microphone access allowed for your terminal app.

## Install
```bash
pip install -r requirements.txt
```

## Use (microphone)
```bash
python language_shazam.py --seconds 6
```

## Use (audio file)
```bash
python language_shazam.py --input path/to/audio.wav
```

## Tips
- List audio devices with:
```bash
python language_shazam.py --list-devices
```
- Use a faster model on CPU (`tiny` or `base`) if the model load is slow:
```bash
python language_shazam.py --model tiny
```
