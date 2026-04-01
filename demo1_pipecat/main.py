"""
Demo 1: Real-time Voice Conversation with Barge-in
====================================================
Uses: Pipecat + OpenAI Whisper STT + OpenAI GPT-4o-mini + OpenAI TTS
Cost: ~$0.01-0.02/min (much cheaper than OpenAI Realtime API at $0.05+/min)
Barge-in: Yes - Silero VAD detects when you speak and interrupts the AI

Run: python main.py
"""

import asyncio
import os
import sys

from dotenv import load_dotenv
from loguru import logger

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)

logger.remove(0)
logger.add(sys.stderr, level="DEBUG")


async def main():
    # --- Transport: Local mic + speaker ---
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            vad_audio_passthrough=True,
        )
    )

    # --- STT: OpenAI Whisper ---
    stt = OpenAISTTService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="whisper-1",
    )

    # --- LLM: GPT-4o-mini (cheap + fast) ---
    llm = OpenAILLMService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="gpt-4o-mini",
    )

    # --- TTS: OpenAI TTS ---
    tts = OpenAITTSService(
        api_key=os.getenv("OPENAI_API_KEY"),
        voice="alloy",  # Options: alloy, echo, fable, onyx, nova, shimmer
        model="tts-1",  # Use tts-1 for lower latency, tts-1-hd for quality
    )

    # --- LLM Context (conversation history) ---
    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful, friendly AI voice assistant. "
                "Keep responses concise and natural - aim for 1-3 sentences. "
                "You're having a real-time voice conversation, so be conversational. "
                "Don't use markdown, bullet points, or formatting - just speak naturally."
            ),
        },
    ]
    context = OpenAILLMContext(messages)
    context_aggregator = llm.create_context_aggregator(context)

    # --- Pipeline: STT -> LLM -> TTS ---
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            context_aggregator.user(),
            llm,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(
        pipeline,
        PipelineParams(
            allow_interruptions=True,  # BARGE-IN: stops TTS when user speaks
            enable_metrics=True,
        ),
    )

    runner = PipelineRunner()

    print("\n" + "=" * 60)
    print("  DEMO 1: Real-time Voice Conversation")
    print("  Model: GPT-4o-mini | Voice: alloy")
    print("  Barge-in: ENABLED (just start talking to interrupt)")
    print("=" * 60)
    print("\n  Speak into your microphone... (Ctrl+C to quit)\n")

    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
