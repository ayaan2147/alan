import os
import sys

import numpy as np
import requests
import sounddevice as sd
import pyttsx3
from faster_whisper import WhisperModel

# ==============================
# ALAN CONFIGURATION
# ==============================

SAMPLE_RATE = 16000
RECORD_SECONDS = 10

# Lightweight English-only model for your laptop.
WHISPER_MODEL = "tiny.en"

LANGUAGE = "en"
TRANSCRIPTION_HOTWORDS = (
    "Cristiano Ronaldo",
    "Cristiano",
    "Ronaldo",
)

# Your existing local Ollama model
AI_MODEL = "qwen2.5:1.5b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"


def get_ai_response(messages):
    """Send the conversation to Alan's local AI model."""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": AI_MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "num_ctx": 2048,
                    "num_predict": 120,
                    "temperature": 0.3
                }
            },
            timeout=180
        )

        response.raise_for_status()
        return response.json()["message"]["content"].strip()

    except requests.RequestException as exc:
        print(f"\nOllama connection error: {exc}")
        print("Make sure Ollama is running and the model is installed.")
        return None


def speak(speaker, text):
    """Speak Alan's response, with one recovery attempt."""
    try:
        speaker.stop()
        speaker.say(text)
        speaker.runAndWait()
        return speaker

    except Exception as exc:
        print(f"Speech output error: {exc}")

        try:
            speaker = pyttsx3.init()
            speaker.setProperty("rate", 165)
            speaker.say(text)
            speaker.runAndWait()
            return speaker

        except Exception as retry_exc:
            print(f"Speech retry failed: {retry_exc}")
            print("Alan's response is still available as text.")
            return speaker


def record_audio():
    """Record a 10-second microphone sample."""
    try:
        print(f"\nListening for {RECORD_SECONDS} seconds...")
        print("Speak naturally in English.")

        audio = sd.rec(
            int(RECORD_SECONDS * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16"
        )
        sd.wait()

        # Convert microphone audio to the format Whisper expects.
        audio_float = audio.reshape(-1).astype(np.float32) / 32768.0

        return audio_float

    except Exception as exc:
        print(f"Microphone error: {exc}")
        print("Check Windows microphone permissions and input device.")
        return None


def transcribe_audio(stt, audio):
    """Convert recorded speech into text."""
    try:
        segments, info = stt.transcribe(
            audio,
            language=LANGUAGE,
            task="transcribe",
            beam_size=3,
            best_of=3,
            temperature=0.0,
            vad_filter=True,
            condition_on_previous_text=False,
            hotwords=", ".join(TRANSCRIPTION_HOTWORDS),
            initial_prompt=(
                "Indian English accent. English conversation about "
                "Python programming, coding, Windows, computers, "
                "cybersecurity, and technology."
            )
        )

        # Transcription runs when the generator is consumed.
        user_text = " ".join(
            segment.text.strip() for segment in segments
        ).strip()

        if user_text:
            print(f"Detected language: {info.language}")
            print(
                f"Language confidence: "
                f"{info.language_probability:.2f}"
            )

        return user_text

    except Exception as exc:
        print(f"Speech recognition error: {exc}")
        return ""


def is_whatsapp_launch_request(text):
    normalized_text = " ".join(
        text.casefold().strip(" \t\r\n.,!?").split()
    )
    return normalized_text in {
        "open whatsapp",
        "open whats app",
        "open whatsapp app",
        "please open whatsapp",
        "please open whats app",
    }


def launch_whatsapp():
    if sys.platform != "win32":
        return "Opening WhatsApp is supported only on Windows."

    try:
        os.startfile("whatsapp://")
    except OSError as exc:
        return (
            f"Could not open WhatsApp: {exc}. "
            "Check that WhatsApp Desktop is installed."
        )

    return "Opening WhatsApp."


def main():
    print("=" * 42)
    print("          ALAN PERSONAL ASSISTANT")
    print("=" * 42)

    print("\nLoading English Whisper model...")
    print("The first load may take some time.")

    try:
        stt = WhisperModel(
            WHISPER_MODEL,
            device="cpu",
            compute_type="int8",
            cpu_threads=4
        )
    except Exception as exc:
        print(f"Could not load Whisper: {exc}")
        return

    print("Initializing speech output...")

    try:
        speaker = pyttsx3.init()
        speaker.setProperty("rate", 165)
        speaker.setProperty("volume", 1.0)
    except Exception as exc:
        print(f"Could not initialize speech output: {exc}")
        speaker = None

    messages = [
        {
            "role": "system",
            "content": (
                "You are Alan, a helpful personal AI assistant running "
                "locally on the user's Windows computer. Understand the "
                "user's English and respond only in English. "
                "Keep spoken answers concise, clear, and useful. "
                "Help with Python, Windows, programming, and cybersecurity. "
                "Never claim you performed a computer action unless you "
                "actually did it."
            )
        }
    ]

    print("\nAlan is ready!")
    print("-" * 42)
    print("Press Enter to speak for 10 seconds.")
    print("Say 'open WhatsApp' to launch WhatsApp.")
    print("Type 'q' and press Enter to quit.")
    print("Type 'clear' and press Enter to reset conversation.")
    print("-" * 42)

    while True:
        try:
            command = input("\nPress Enter to speak: ").strip().lower()

            if command in {"q", "quit", "exit"}:
                print("Alan is shutting down. Goodbye!")
                break

            if command == "clear":
                messages = messages[:1]
                print("Conversation memory cleared.")
                continue

            audio = record_audio()

            if audio is None:
                continue

            print("Recognizing speech...")
            user_text = transcribe_audio(stt, audio)

            if not user_text:
                print("No speech recognized. Please try again.")
                continue

            print(f"\nYou: {user_text}")

            if user_text.lower().strip(" .!?") in {
                "stop alan",
                "exit alan",
                "quit alan"
            }:
                print("Alan stopped.")
                break

            if is_whatsapp_launch_request(user_text):
                answer = launch_whatsapp()
                print(f"\nAlan: {answer}\n")
                if speaker is not None:
                    speaker = speak(speaker, answer)
                continue

            messages.append({
                "role": "user",
                "content": user_text
            })

            print("\nAlan is thinking...")
            answer = get_ai_response(messages)

            if answer is None:
                messages.pop()
                continue

            print(f"\nAlan: {answer}\n")

            messages.append({
                "role": "assistant",
                "content": answer
            })

            # Keep recent conversation context within a small memory budget.
            if len(messages) > 11:
                messages = [messages[0]] + messages[-10:]

            if speaker is not None:
                speaker = speak(speaker, answer)

        except KeyboardInterrupt:
            print("\n\nAlan stopped.")
            break

        except Exception as exc:
            print(f"\nUnexpected error: {exc}")
            print("Alan will try again.")

    if speaker is not None:
        try:
            speaker.stop()
        except Exception:
            pass


if __name__ == "__main__":
    main()