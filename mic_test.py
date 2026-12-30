import os
import wave

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel


SAMPLE_RATE = 16000
RECORD_SECONDS = 10
OUTPUT_FILE = "alan_mic_test.wav"


def list_audio_devices():
    print("=" * 60)
    print("AVAILABLE AUDIO DEVICES")
    print("=" * 60)
    print(sd.query_devices())

    default_input = sd.default.device[0]
    if default_input is not None:
        print(f"\nSounddevice default input device index: {default_input}")
        print(f"Default input name: {sd.query_devices(default_input)['name']}")


def probe_candidate_devices():
    print("\n" + "=" * 60)
    print("CANDIDATE DEVICE LEVEL TEST")
    print("=" * 60)
    print("Speak normally for two seconds for each device.")

    for device_index in (1, 9, 11, 12, 25):
        try:
            device = sd.query_devices(device_index)
            if device["max_input_channels"] < 1:
                continue

            print(f"\nTesting device {device_index}: {device['name']}")
            audio = sd.rec(
                2 * SAMPLE_RATE,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                device=device_index,
            )
            sd.wait()

            float_audio = audio.reshape(-1).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(np.square(float_audio))))
            peak = float(np.max(np.abs(float_audio)))
            rms_db = 20 * np.log10(rms) if rms > 0 else -np.inf
            peak_db = 20 * np.log10(peak) if peak > 0 else -np.inf
            print(
                f"RMS: {rms_db:.2f} dBFS | "
                f"Peak: {peak_db:.2f} dBFS"
            )
        except Exception as exc:
            print(f"Could not test device {device_index}: {exc}")


def record_test_audio():
    print("\n" + "=" * 60)
    print("MICROPHONE RECORDING TEST")
    print("=" * 60)
    print(
        f"Recording {RECORD_SECONDS} seconds from the default microphone "
        "at 16000 Hz."
    )
    print("Speak now in English in a normal voice.")
    print("Example: Alan, my laptop is running slowly. Please help me fix it.")

    audio = sd.rec(
        RECORD_SECONDS * SAMPLE_RATE,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="int16",
    )
    sd.wait()
    print("Recording complete.")

    samples = audio.astype(np.int16)
    output_path = os.path.abspath(OUTPUT_FILE)
    with wave.open(output_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(samples.tobytes())

    float_audio = samples.reshape(-1).astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(np.square(float_audio))))
    peak = float(np.max(np.abs(float_audio)))
    rms_db = 20 * np.log10(rms) if rms > 0 else -np.inf
    peak_db = 20 * np.log10(peak) if peak > 0 else -np.inf

    print("\nRecording measurements:")
    print(f"- RMS level: {rms:.6f} ({rms_db:.2f} dBFS)")
    print(f"- Peak level: {peak:.6f} ({peak_db:.2f} dBFS)")
    print(f"- WAV file: {output_path}")

    if rms_db < -50:
        print("- Result: VERY QUIET or silence. Check Windows microphone permission,")
        print("  selected input device, and microphone volume.")
    elif rms_db < -40:
        print("- Result: Quiet. Move closer to the microphone or increase input volume.")
    elif rms_db > -3:
        print("- Result: Likely clipping or too loud. Reduce microphone volume.")
    else:
        print("- Result: Useful microphone level.")

    return float_audio


def transcribe(audio):
    print("\n" + "=" * 60)
    print("ENGLISH TRANSCRIPTION TEST")
    print("=" * 60)

    segments, info = stt.transcribe(
        audio,
        language="en",
        task="transcribe",
        beam_size=3,
        best_of=3,
        temperature=0.0,
        vad_filter=True,
        condition_on_previous_text=False,
    )

    text = " ".join(segment.text.strip() for segment in segments).strip()
    print(f"Detected language: {getattr(info, 'language', 'unknown')}")
    print(
        f"Language confidence: "
        f"{getattr(info, 'language_probability', 0.0):.2f}"
    )
    print(f"Transcript: {text if text else '[No speech recognized]'}")
    return text


print("Loading Faster-Whisper tiny.en model on CPU...")
stt = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=4)


if __name__ == "__main__":
    try:
        list_audio_devices()
        probe_candidate_devices()
        recorded_audio = record_test_audio()
        transcribe(recorded_audio)
    except Exception as exc:
        print(f"\nDiagnostic error: {exc}")
