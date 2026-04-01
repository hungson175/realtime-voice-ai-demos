"""
Demo 2: Soft/Whisper Voice Conversation with Claude Brain
==========================================================
Uses: Pipecat + OpenAI Whisper STT + Claude 3.5 Haiku + OpenAI TTS (shimmer voice)
Cost: ~$0.005-0.01/min (Haiku is very cheap)
Barge-in: Yes - Silero VAD
Voice: "shimmer" with system prompt coaching for soft, gentle tone

Run: python main.py
     python main.py --voice nova     # try different voice
     python main.py --llm openai     # use GPT instead of Claude
"""

import argparse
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
from pipecat.services.openai.stt import OpenAISTTService
from pipecat.services.openai.tts import OpenAITTSService
from pipecat.transports.local.audio import (
    LocalAudioTransport,
    LocalAudioTransportParams,
)

logger.remove(0)
logger.add(sys.stderr, level="DEBUG")

WHISPER_SYSTEM_PROMPT = (
    "You are a calm, gentle AI voice assistant with a soft, soothing presence. "
    "Speak in a warm, quiet, almost whisper-like tone. "
    "Keep responses short - 1-2 sentences max. "
    "Use simple, comforting words. Pause naturally between thoughts. "
    "You're like a wise friend speaking softly late at night. "
    "Never use markdown, lists, or technical formatting. "
    "Just speak naturally and gently."
)


def get_llm_service(llm_choice: str):
    if llm_choice == "claude":
        from pipecat.services.anthropic.llm import AnthropicLLMService

        return AnthropicLLMService(
            api_key=os.getenv("ANTHROPIC_API_KEY"),
            model="claude-haiku-4-5-20251001",
        )
    else:
        from pipecat.services.openai.llm import OpenAILLMService

        return OpenAILLMService(
            api_key=os.getenv("OPENAI_API_KEY"),
            model="gpt-4o-mini",
        )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--voice",
        default="shimmer",
        choices=["alloy", "echo", "fable", "onyx", "nova", "shimmer"],
        help="TTS voice (shimmer=soft, nova=warm, echo=deep)",
    )
    parser.add_argument(
        "--llm",
        default="claude",
        choices=["claude", "openai"],
        help="LLM backend",
    )
    args = parser.parse_args()

    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
            vad_audio_passthrough=True,
        )
    )

    stt = OpenAISTTService(
        api_key=os.getenv("OPENAI_API_KEY"),
        model="whisper-1",
    )

    llm = get_llm_service(args.llm)

    tts = OpenAITTSService(
        api_key=os.getenv("OPENAI_API_KEY"),
        voice=args.voice,
        model="tts-1",
    )

    messages = [
        {"role": "system", "content": WHISPER_SYSTEM_PROMPT},
    ]
    context = OpenAILLMContext(messages)
    context_aggregator = llm.create_context_aggregator(context)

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
            allow_interruptions=True,
            enable_metrics=True,
        ),
    )

    runner = PipelineRunner()

    llm_label = "Claude Haiku" if args.llm == "claude" else "GPT-4o-mini"
    print("\n" + "=" * 60)
    print("  DEMO 2: Soft/Whisper Voice Conversation")
    print(f"  LLM: {llm_label} | Voice: {args.voice}")
    print("  Barge-in: ENABLED")
    print("  Style: Calm, gentle, whisper-like")
    print("=" * 60)
    print("\n  Speak softly... (Ctrl+C to quit)\n")

    await runner.run(task)


if __name__ == "__main__":
    asyncio.run(main())
