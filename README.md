# Real-Time Voice AI Demos

Real-time voice conversation with **barge-in** (interrupt while AI speaks). Three demos from cheapest cloud to fully free local.

## Quick Start

```bash
# Clone
git clone https://github.com/hungson175/realtime-voice-ai-demos.git
cd realtime-voice-ai-demos

# System dependency (Linux)
sudo apt-get install portaudio19-dev

# Install Python packages
pip install -r requirements.txt

# Copy your API keys
cp .env.example .env
# Edit .env with your OPENAI_API_KEY (and optionally ANTHROPIC_API_KEY)
```

## Demo 1: Pipecat + OpenAI (Simplest)

**Cost:** ~$0.01-0.02/min | **Latency:** ~800ms | **Barge-in:** Yes

Uses OpenAI Whisper (STT) + GPT-4o-mini (LLM) + OpenAI TTS (voice).

```bash
cd demo1_pipecat
python main.py
# Speak into your mic - AI responds with voice
# Start talking while AI speaks to interrupt it (barge-in)
```

**Requires:** `OPENAI_API_KEY` in `.env`

## Demo 2: Whisper Voice + Claude Brain

**Cost:** ~$0.005-0.01/min | **Latency:** ~800ms | **Barge-in:** Yes

Soft, gentle voice style. Uses Claude Haiku as the brain (cheaper than GPT).

```bash
cd demo2_whisper_voice
python main.py                    # Claude + shimmer voice (default)
python main.py --voice nova       # Try warmer voice
python main.py --llm openai       # Use GPT instead of Claude
```

**Voices:** `shimmer` (soft), `nova` (warm), `echo` (deep), `alloy`, `fable`, `onyx`

**Requires:** `OPENAI_API_KEY` + `ANTHROPIC_API_KEY` in `.env`

## Demo 3: Fully Local (ZERO Cost)

**Cost:** $0 | **Latency:** ~1-2s | **Barge-in:** Yes

Everything runs locally. No API keys needed.

```bash
# Prerequisites: Ollama
curl -fsSL https://ollama.ai/install.sh | sh
ollama serve &                     # Start Ollama server
ollama pull qwen2.5:3b             # Pull a small, fast model

# Run
cd demo3_local_free
python main.py
python main.py --model gemma3:4b              # Different LLM
python main.py --whisper-model small           # Better STT accuracy
```

**Requires:** NVIDIA GPU (for faster-whisper CUDA). CPU works but slower.

## How Barge-in Works

All demos detect when you start speaking and immediately:
1. **Stop** the current AI audio playback
2. **Listen** to your new input
3. **Process** and respond

This creates a natural conversation flow - no waiting for the AI to finish.

## Architecture

```
Demo 1 & 2 (Pipecat pipeline):
  Mic → [Silero VAD] → [OpenAI Whisper STT] → [LLM] → [OpenAI TTS] → Speaker
                ↑ barge-in detection

Demo 3 (Custom local pipeline):
  Mic → [RMS VAD] → [faster-whisper] → [Ollama] → [Kokoro TTS] → Speaker
              ↑ barge-in detection
```

## Cost Comparison

| Demo | STT | LLM | TTS | Total/min |
|------|-----|-----|-----|-----------|
| Demo 1 | OpenAI Whisper ($0.006/min) | GPT-4o-mini (~$0.005) | OpenAI TTS (~$0.003) | ~$0.015 |
| Demo 2 | OpenAI Whisper ($0.006/min) | Claude Haiku (~$0.001) | OpenAI TTS (~$0.003) | ~$0.010 |
| Demo 3 | faster-whisper (local) | Ollama (local) | Kokoro (local) | **$0.000** |

vs. OpenAI Realtime API: **$0.02-0.05/min** (and less flexible)

## System Requirements

- **OS:** Linux (tested on Ubuntu 22.04) or macOS
- **Python:** 3.10+
- **Audio:** Microphone + speakers
- **GPU:** Recommended for Demo 3 (NVIDIA with CUDA)
- **RAM:** 4GB+ (Demo 3 needs 8GB+ for Whisper + Ollama)

## Research

See [docs/research.md](docs/research.md) for detailed analysis of all models evaluated.
