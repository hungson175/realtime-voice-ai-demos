# Real-Time Voice AI Research (April 2026)

## Models & Frameworks Evaluated

### End-to-End Voice Models

| Model | Barge-in | Open Source | Local Deploy | Latency | Cost |
|-------|----------|-------------|--------------|---------|------|
| **Moshi** (Kyutai) | Native full-duplex | Apache 2.0 | 24GB VRAM (Linux) / M-series Mac | ~200ms | Free |
| **Ultravox** (Fixie) | Yes (60ms buffer) | Yes (GitHub) | Yes (GPU needed) | ~600ms | Free (self-hosted) |
| **mini-omni** | No | Yes | Yes | Medium | Free |
| **Qwen3.5-Omni** | Yes | No (API only) | No | Low | API pricing |

> Moshi and Ultravox sources below table. mini-omni from [GitHub](https://github.com/gpt-omni/mini-omni). Qwen3.5-Omni from [Alibaba announcement](https://apidog.com/blog/qwen-3-5-omni/).

### Pipeline Frameworks (STT + LLM + TTS)

| Framework | Barge-in | Providers | Setup | Notes |
|-----------|----------|-----------|-------|-------|
| **Pipecat** (Daily.co) | Native VAD | 40+ services | Easy (pip) | Best for custom pipelines |
| **LiveKit Agents** | Yes | Many | Easy (pip) | WebRTC-based, good for multi-user |

> Pipecat: [GitHub](https://github.com/pipecat-ai/pipecat), [Docs](https://docs.pipecat.ai). LiveKit: [GitHub](https://github.com/livekit/agents).

### TTS Models (for voice quality)

| TTS | Open Source | Latency | Quality | Whisper Voice |
|-----|-------------|---------|---------|---------------|
| **Kokoro** | Yes (82M params) | 25-50ms | #9 on ELO leaderboard | Via prompt coaching |
| **Orpheus** (Canopy AI) | Yes (Llama-based) | ~130ms TTFB | Emotional, natural | Yes (emotion tags) |
| **Fish Speech** | Yes | <150ms | Excellent (720K hrs trained) | 60+ emotion tags |
| **OpenAI TTS** | No (API) | ~200ms | Very good | Via voice selection (shimmer) |

> Kokoro: [Review](https://reviewnexa.com/kokoro-tts-review/). Orpheus: [GitHub](https://github.com/canopyai/Orpheus-TTS). Fish Speech: [fish.audio](https://fish.audio).

### Microsoft VibeVoice (Jan 2026)

- **VibeVoice-ASR**: Long-form STT (60-min single pass, structured output)
- **VibeVoice-Realtime-0.5B**: Streaming TTS, 11 voices, 9 languages
- Open-source on [HuggingFace](https://huggingface.co/microsoft/VibeVoice-Realtime-0.5B)
- Not a full conversation system - just ASR + TTS components

### Cost Comparison (per minute of conversation)

| Approach | Cost/min | Notes |
|----------|----------|-------|
| OpenAI Realtime API | $0.02-0.05 | Simplest but expensive |
| Pipecat + OpenAI (STT+LLM+TTS) | $0.01-0.02 | Good balance |
| Pipecat + Claude Haiku + OpenAI TTS | $0.005-0.01 | Cheaper LLM |
| Groq + Deepgram + Kokoro | <$0.005 | Very cheap |
| Local (Whisper + Ollama + Kokoro) | $0 | Free, GPU needed |

## Decision: Pipecat Framework

**Why Pipecat over alternatives:**
1. Native barge-in via Silero VAD
2. Local audio transport (no WebRTC server needed for demos)
3. Pluggable: swap STT/LLM/TTS without rewriting code
4. Python-native, well-documented
5. Supports Claude (Anthropic) as LLM

**3 Demos Built:**
1. Pipecat + OpenAI (STT + GPT-4o-mini + TTS) - simplest
2. Pipecat + Claude Haiku + OpenAI TTS shimmer voice - soft/whisper
3. Custom local pipeline (faster-whisper + Ollama + Kokoro) - zero cost
