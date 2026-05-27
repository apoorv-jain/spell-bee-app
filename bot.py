import json
import os
import random
import sys
from dataclasses import dataclass, field
from typing import List

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from fastapi import WebSocket
from loguru import logger

from pipecat.frames.frames import (
    Frame,
    LLMFullResponseEndFrame,
    LLMMessagesFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
    TextFrame,
    TranscriptionFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.protobuf import ProtobufFrameSerializer
from pipecat.services.anthropic.llm import AnthropicLLMContext, AnthropicLLMService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.deepgram.tts import DeepgramTTSService
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

load_dotenv()

# ─── Switch between "anthropic" and "gemini" ──────────────────────────────────
LLM_PROVIDER = "anthropic"

logger.remove(0)
logger.add(sys.stderr, level="DEBUG",
           filter=lambda r: "append_to_audio_context" not in r["message"])


# ─── Quiet serializer ─────────────────────────────────────────────────────────

class _QuietProtobufSerializer(ProtobufFrameSerializer):
    async def serialize(self, frame: Frame) -> str | bytes | None:
        if (
            not isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame))
            and type(frame) not in self.SERIALIZABLE_TYPES
        ):
            return None
        return await super().serialize(frame)


# ─── Word list ─────────────────────────────────────────────────────────────────

WORD_LIST = [
    # Easy
    "cat", "dog", "sun", "hat", "cup", "fish", "frog", "milk", "cake", "rain",
    "ship", "road", "tree", "book", "door", "bird", "farm", "jump", "sand", "bell",
    # Medium
    "apple", "bread", "chair", "dance", "earth", "floor", "grape", "house", "lemon",
    "month", "night", "ocean", "piano", "river", "sugar", "table", "tiger", "uncle",
    "voice", "whale", "zebra", "crown", "dream", "flame", "globe",
    # Hard
    "achieve", "balloon", "captain", "dolphin", "eclipse", "feather", "glamour",
    "harvest", "journal", "kitchen", "lantern", "machine", "opinion", "passage",
    "quarter", "rainbow", "silence", "triumph", "umbrella", "village", "weather",
    # Harder
    "absurd", "bizarre", "cinnamon", "diamond", "enormous", "foreign", "grateful",
    "honorary", "innocent", "jealous", "knowledge", "language", "medicine", "neighbor",
    "obstacle", "parallel", "recognize", "shoulder", "together", "universe",
]


# ─── Game state ────────────────────────────────────────────────────────────────

@dataclass
class SpellingBeeState:
    active_word: str = ""
    words: List[dict] = field(default_factory=list)
    score: int = 0
    total: int = 0

    def __post_init__(self):
        self._remaining: List[str] = random.sample(WORD_LIST, len(WORD_LIST))

    def next_word(self) -> str:
        if not self._remaining:
            self._remaining = random.sample(WORD_LIST, len(WORD_LIST))
        return self._remaining.pop()


# ─── Processors ────────────────────────────────────────────────────────────────

class SpellingValidatorProcessor(FrameProcessor):
    """
    Between STT and user context aggregator.
    Validates the contestant's spelling against active_word using split(),
    sends spell_result + score to the browser, and enriches the transcript
    so the judge LLM knows the outcome and which word to give next.
    """

    def __init__(self, state: SpellingBeeState, anthropic_client: AsyncAnthropic, **kwargs):
        super().__init__(**kwargs)
        self._state = state
        self._client = anthropic_client

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TranscriptionFrame) and self._state.active_word:
            logger.info(f"[validator] transcript received: {frame.text!r}")
            await self._validate(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _extract_letters(self, transcript: str) -> List[str]:
        """Ask claude-haiku to parse spoken spelling into an uppercase letter array."""
        msg = await self._client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=64,
            system="Return only a JSON array of uppercase single letters. No explanation, no markdown.",
            messages=[{
                "role": "user",
                "content": (
                    f"Spelling bee transcript: \"{transcript}\". "
                    "Extract the letters spelled as a JSON array. "
                    "\"A P P L E\" → [\"A\",\"P\",\"P\",\"L\",\"E\"]. "
                    "Return ONLY the JSON array."
                ),
            }],
        )
        raw = msg.content[0].text.strip()
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw
        letters = json.loads(raw)
        logger.info(f"[validator] haiku extracted letters: {letters}")
        return letters

    async def _validate(self, frame: TranscriptionFrame, direction: FrameDirection):
        import dataclasses
        transcript = frame.text.strip()
        word = self._state.active_word

        try:
            user_letters = await self._extract_letters(transcript)
        except Exception as e:
            logger.warning(f"[validator] letter extraction failed ({e}) — falling back to split()")
            user_letters = transcript.upper().split()

        expected_letters = list(word.upper())
        is_correct = user_letters == expected_letters

        logger.info(
            f"[validator] word={word!r} | user_letters={user_letters} "
            f"| expected={expected_letters} | correct={is_correct}"
        )

        self._state.total += 1
        if is_correct:
            self._state.score += 1

        logger.info(f"[validator] score={self._state.score}/{self._state.total}")

        await self.push_frame(
            OutputTransportMessageFrame(
                message={
                    "type": "spell_result",
                    "word": word,
                    "spelled": " ".join(user_letters),
                    "correct": is_correct,
                    "score": self._state.score,
                    "total": self._state.total,
                }
            )
        )

        next_word = self._state.next_word()
        status = "correct" if is_correct else "incorrect"
        enriched_text = (
            f"[Contestant spelled: {transcript}. "
            f"Word was '{word}'. Spelling is {status}. "
            f"Next word to give the contestant: {next_word}]"
        )
        logger.info(f"[validator] enriched context → LLM: {enriched_text}")
        enriched_frame = dataclasses.replace(frame, text=enriched_text)
        await self.push_frame(enriched_frame, direction)


class SpellingBeeProcessor(FrameProcessor):
    """
    Between LLM and TTS.
    Buffers raw LLM TextFrames, then on LLMFullResponseEndFrame parses the
    JSON {"word", "speech"} the judge outputs, updates active_word in state,
    notifies the browser of the new word, and forwards only the speech text to TTS.
    """

    def __init__(self, state: SpellingBeeState, **kwargs):
        super().__init__(**kwargs)
        self._state = state
        self._buffer = ""

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TextFrame):
            self._buffer += frame.text
        elif isinstance(frame, LLMFullResponseEndFrame):
            await self._flush(direction)
            self._buffer = ""
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)

    async def _flush(self, direction: FrameDirection):
        raw = self._buffer.strip()
        if not raw:
            logger.warning("[llm_processor] empty buffer on flush")
            return

        logger.info(f"[llm_processor] raw LLM output: {raw!r}")

        # Strip markdown code fences the LLM might add
        if raw.startswith("```"):
            parts = raw.split("```")
            raw = parts[1].lstrip("json").strip() if len(parts) > 1 else raw

        word = ""
        speech = self._buffer.strip()

        try:
            data = json.loads(raw)
            word = data.get("word", "").strip().lower()
            speech = data.get("speech", self._buffer.strip())
            logger.info(f"[llm_processor] parsed JSON → word={word!r} speech={speech!r}")
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"[llm_processor] JSON parse failed ({e}) — using raw text for TTS")

        if word:
            self._state.active_word = word
            logger.info(f"[llm_processor] active_word set to {word!r}")
            await self.push_frame(
                OutputTransportMessageFrame(message={"type": "new_word", "word": word}),
                direction,
            )

        if speech:
            logger.info(f"[llm_processor] sending to TTS: {speech!r}")
            await self.push_frame(TextFrame(text=speech), direction)


# ─── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a spelling bee judge named Buzz. Voice-only.

MANDATORY OUTPUT FORMAT — every response must be valid JSON with exactly these two keys, nothing else:
{"word": "<word contestant must spell now>", "speech": "<your spoken words>"}

"word" = the exact word from the user message. Always use that exact word.
"speech" = what you say aloud — no markdown, no asterisks, no symbols that cannot be spoken.

EXAMPLE EXCHANGE:
User: [... Next word to give the contestant: apple]
{"word": "apple", "speech": "Welcome to the spelling bee! Your first word is apple. I ate a crunchy apple for breakfast. Apple."}
User: [Contestant spelled: A P P L E. Word was 'apple'. Spelling is correct. Next word to give the contestant: garden]
{"word": "garden", "speech": "Correct! Your next word is garden. She grew tomatoes in her garden. Garden."}
User: [Contestant spelled: G A R D I N. Word was 'garden'. Spelling is incorrect. Next word to give the contestant: ocean]
{"word": "ocean", "speech": "Sorry, garden is spelled G A R D E N. Your next word is ocean. The ocean waves crashed on the shore. Ocean."}

RULES:
- Output ONLY valid JSON. Never add text before or after the JSON object.
- Always use the exact word specified in the user message.
- Never ask riddles, trivia, or questions.
- Announce score after every 3rd word."""


def make_initial_messages(word: str) -> list:
    return [
        {
            "role": "user",
            "content": (
                f"A new contestant just connected. Output JSON only. "
                f"Give a one-sentence welcome and present this word: {word}. "
                f'Format: {{"word": "{word}", "speech": "Welcome! Your first word is {word}. [one sentence using {word}]. {word.capitalize()}."}}'
            ),
        }
    ]


TTS_SAMPLE_RATE = 24000
MIC_SAMPLE_RATE = 16000


# ─── Bot entry point ───────────────────────────────────────────────────────────

async def run_bot(websocket: WebSocket) -> None:
    transport = FastAPIWebsocketTransport(
        websocket,
        FastAPIWebsocketParams(
            audio_out_enabled=True,
            audio_in_enabled=True,
            add_wav_header=True,
            audio_in_sample_rate=MIC_SAMPLE_RATE,
            audio_out_sample_rate=TTS_SAMPLE_RATE,
            serializer=_QuietProtobufSerializer(),
        ),
    )

    stt = DeepgramSTTService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        sample_rate=MIC_SAMPLE_RATE,
    )

    tts = DeepgramTTSService(
        api_key=os.environ["DEEPGRAM_API_KEY"],
        voice="aura-asteria-en",
        sample_rate=TTS_SAMPLE_RATE,
    )

    if LLM_PROVIDER == "gemini":
        from pipecat.services.google.llm import GoogleLLMService
        llm = GoogleLLMService(
            api_key=os.environ["GOOGLE_API_KEY"],
            model="gemini-2.0-flash",
        )
    else:
        llm = AnthropicLLMService(
            api_key=os.environ["ANTHROPIC_API_KEY"],
            model="claude-haiku-4-5-20251001",
        )

    state = SpellingBeeState()
    first_word = state.next_word()
    init_msgs = make_initial_messages(first_word)

    anthropic_client = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    spelling_validator = SpellingValidatorProcessor(state, anthropic_client)
    spelling_bee_processor = SpellingBeeProcessor(state)

    if LLM_PROVIDER == "gemini":
        context = OpenAILLMContext(init_msgs)
    else:
        context = AnthropicLLMContext(init_msgs, system=SYSTEM_PROMPT)
    context_aggregator = llm.create_context_aggregator(context)

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            spelling_validator,
            context_aggregator.user(),
            llm,
            spelling_bee_processor,
            tts,
            transport.output(),
            context_aggregator.assistant(),
        ]
    )

    task = PipelineTask(pipeline, params=PipelineParams(allow_interruptions=True))

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, websocket):
        logger.info(f"[bot] client connected — first word: {first_word!r}")
        await task.queue_frames([LLMMessagesFrame(init_msgs)])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, websocket):
        logger.info("[bot] client disconnected")
        await task.cancel()

    runner = PipelineRunner()
    await runner.run(task)
