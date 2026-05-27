# Spelling Bee Bot

A voice-powered spelling bee game where an AI judge reads words aloud, listens to you spell them, and scores you in real time.

Built with [Pipecat](https://github.com/pipecat-ai/pipecat), Anthropic Claude, Deepgram STT/TTS, and FastAPI.

## How it works

1. The AI judge (powered by Claude) announces a word and uses it in a sentence.
2. You say the letters aloud (e.g. "A P P L E").
3. Claude Haiku parses your spoken spelling and checks it against the word.
4. The judge responds with whether you were correct and gives you the next word.
5. Your score is tracked and announced every 3 words.

## Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- Deepgram account (free tier works) — for speech-to-text and text-to-speech
- Anthropic account — for the LLM judge and letter extraction

## Setup

1. Clone the repo:
   ```bash
   git clone https://github.com/apoorv-jain/spell-bee-app.git
   cd spell-bee-app
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

3. Copy the environment template and fill in your API keys:
   ```bash
   cp .env.example .env
   ```
   Edit `.env`:
   ```
   DEEPGRAM_API_KEY=your_deepgram_api_key
   ANTHROPIC_API_KEY=your_anthropic_api_key
   ```

## Running

```bash
uv run python main.py
```

Then open [http://localhost:7860](http://localhost:7860) in your browser.

Click **Start** to begin a game. Allow microphone access when prompted.

## Configuration

To switch the LLM from Anthropic to Gemini, edit the top of `bot.py`:

```python
LLM_PROVIDER = "gemini"  # or "anthropic"
```

And add your Google API key to `.env`:
```
GOOGLE_API_KEY=your_google_api_key
```
