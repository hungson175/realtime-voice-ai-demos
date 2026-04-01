"""
Demo 3: Fully Local Voice Conversation - ZERO API Cost
========================================================
Uses: faster-whisper (STT) + Ollama (LLM) + Kokoro (TTS)
Cost: $0 (everything runs locally)
Barge-in: Yes - custom VAD + interrupt on speech detection

Requirements:
  - Ollama running: ollama serve
  - Model pulled: ollama pull qwen2.5:3b  (or any small model)
  - GPU recommended for fast inference

Run: python main.py
     python main.py --model gemma3:4b
     python main.py --whisper-model medium  # better accuracy
"""

import argparse
import asyncio
import io
import os
import queue
import struct
import sys
import threading
import time
import wave

import numpy as np
import pyaudio
import requests
import sounddevice  # noqa: F401 - ensures audio backend is initialized

# Suppress verbose logs
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION_MS = 30
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)
FORMAT = pyaudio.paInt16

# VAD settings
SILENCE_THRESHOLD = 500  # RMS threshold for silence detection
SPEECH_FRAMES_NEEDED = 10  # ~300ms of speech to trigger
SILENCE_FRAMES_NEEDED = 30  # ~900ms of silence to stop


class AudioPlayer:
    """Non-blocking audio player with interrupt support."""

    def __init__(self):
        self.pa = pyaudio.PyAudio()
        self._playing = False
        self._interrupt = threading.Event()

    def play(self, audio_data: np.ndarray, sample_rate: int = 24000):
        """Play audio. Can be interrupted by calling interrupt()."""
        self._interrupt.clear()
        self._playing = True

        stream = self.pa.open(
            format=pyaudio.paFloat32,
            channels=1,
            rate=sample_rate,
            output=True,
        )

        # Play in small chunks so we can check for interrupts
        chunk_size = 1024
        audio_bytes = audio_data.astype(np.float32).tobytes()

        for i in range(0, len(audio_bytes), chunk_size * 4):
            if self._interrupt.is_set():
                break
            chunk = audio_bytes[i : i + chunk_size * 4]
            stream.write(chunk)

        stream.stop_stream()
        stream.close()
        self._playing = False

    def interrupt(self):
        """Stop current playback immediately."""
        self._interrupt.set()

    @property
    def is_playing(self):
        return self._playing

    def cleanup(self):
        self.pa.terminate()


def rms(data: bytes) -> float:
    """Calculate RMS of audio data."""
    count = len(data) // 2
    shorts = struct.unpack(f"{count}h", data)
    sum_squares = sum(s * s for s in shorts)
    return (sum_squares / count) ** 0.5


def record_speech(
    pa: pyaudio.PyAudio,
    on_speech_start=None,
    interrupt_check=None,
) -> bytes:
    """Record until silence is detected. Returns PCM audio bytes."""
    stream = pa.open(
        format=FORMAT,
        channels=CHANNELS,
        rate=SAMPLE_RATE,
        input=True,
        frames_per_buffer=CHUNK_SIZE,
    )

    frames = []
    speech_started = False
    speech_count = 0
    silence_count = 0

    try:
        while True:
            data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
            level = rms(data)

            if level > SILENCE_THRESHOLD:
                speech_count += 1
                silence_count = 0

                if not speech_started and speech_count >= SPEECH_FRAMES_NEEDED:
                    speech_started = True
                    if on_speech_start:
                        on_speech_start()

                if speech_started:
                    frames.append(data)
            else:
                silence_count += 1
                speech_count = max(0, speech_count - 1)

                if speech_started:
                    frames.append(data)
                    if silence_count >= SILENCE_FRAMES_NEEDED:
                        break

            if interrupt_check and interrupt_check():
                break
    finally:
        stream.stop_stream()
        stream.close()

    return b"".join(frames)


def audio_to_wav(audio_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Convert raw PCM to WAV format."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio_bytes)
    return buf.getvalue()


class LocalVoiceAssistant:
    def __init__(self, ollama_model: str, whisper_model: str):
        self.ollama_model = ollama_model
        self.whisper_model_name = whisper_model
        self.player = AudioPlayer()
        self.pa = pyaudio.PyAudio()
        self.conversation = []

        print(f"  Loading Whisper model ({whisper_model})...", end=" ", flush=True)
        from faster_whisper import WhisperModel

        self.whisper = WhisperModel(
            whisper_model,
            device="cuda",
            compute_type="float16",
        )
        print("OK")

        print("  Loading Kokoro TTS...", end=" ", flush=True)
        from kokoro import KPipeline

        self.tts = KPipeline(lang_code="a")  # American English
        print("OK")

        # Verify Ollama
        print(f"  Checking Ollama ({ollama_model})...", end=" ", flush=True)
        try:
            r = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": ollama_model, "prompt": "hi", "stream": False},
                timeout=30,
            )
            r.raise_for_status()
            print("OK")
        except Exception as e:
            print(f"FAILED: {e}")
            print(
                f"\n  Make sure Ollama is running: ollama serve"
                f"\n  And model is pulled: ollama pull {ollama_model}"
            )
            sys.exit(1)

    def transcribe(self, audio_bytes: bytes) -> str:
        """Transcribe audio using faster-whisper."""
        wav = audio_to_wav(audio_bytes)
        buf = io.BytesIO(wav)
        segments, _ = self.whisper.transcribe(buf, language="en")
        return " ".join(seg.text for seg in segments).strip()

    def chat(self, user_text: str) -> str:
        """Send message to Ollama and get response."""
        self.conversation.append({"role": "user", "content": user_text})

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful voice assistant. "
                    "Keep responses very short - 1-2 sentences. "
                    "Be conversational and natural. "
                    "Don't use markdown or formatting."
                ),
            },
        ] + self.conversation[-10:]  # Keep last 10 turns

        r = requests.post(
            "http://localhost:11434/api/chat",
            json={
                "model": self.ollama_model,
                "messages": messages,
                "stream": False,
            },
            timeout=60,
        )
        r.raise_for_status()
        reply = r.json()["message"]["content"]
        self.conversation.append({"role": "assistant", "content": reply})
        return reply

    def speak(self, text: str):
        """Convert text to speech with Kokoro and play it."""
        # Generate audio
        audio_chunks = []
        for _, _, audio in self.tts(text):
            audio_chunks.append(audio)

        if not audio_chunks:
            return

        full_audio = np.concatenate(audio_chunks)
        # Play (can be interrupted)
        self.player.play(full_audio, sample_rate=24000)

    def run(self):
        """Main conversation loop."""
        print("\n  Listening... (speak to begin, Ctrl+C to quit)\n")

        try:
            while True:
                # Record speech (with barge-in: if user speaks during playback, stop it)
                audio = record_speech(
                    self.pa,
                    on_speech_start=lambda: (
                        self.player.interrupt() if self.player.is_playing else None,
                        print("  [Listening...]", flush=True),
                    )
                    and None,
                )

                if len(audio) < CHUNK_SIZE * 2:
                    continue

                # Transcribe
                print("  [Transcribing...]", end=" ", flush=True)
                t0 = time.time()
                text = self.transcribe(audio)
                t1 = time.time()

                if not text or len(text.strip()) < 2:
                    print("(empty)")
                    continue

                print(f'"{text}" ({t1 - t0:.1f}s)')

                # LLM response
                print("  [Thinking...]", end=" ", flush=True)
                t0 = time.time()
                reply = self.chat(text)
                t1 = time.time()
                print(f'"{reply}" ({t1 - t0:.1f}s)')

                # Speak (interruptible)
                print("  [Speaking...]")
                self.speak(reply)

        except KeyboardInterrupt:
            print("\n\n  Goodbye!")
        finally:
            self.player.cleanup()
            self.pa.terminate()


def main():
    parser = argparse.ArgumentParser(description="Local Voice AI (zero API cost)")
    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
        help="Ollama model name (default: qwen2.5:3b)",
    )
    parser.add_argument(
        "--whisper-model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size (default: base)",
    )
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  DEMO 3: Fully Local Voice AI (ZERO API Cost)")
    print(f"  STT: faster-whisper ({args.whisper_model})")
    print(f"  LLM: Ollama ({args.model})")
    print("  TTS: Kokoro")
    print("  Barge-in: ENABLED (speak to interrupt)")
    print("=" * 60)

    assistant = LocalVoiceAssistant(args.model, args.whisper_model)
    assistant.run()


if __name__ == "__main__":
    main()
