import re
import pyaudio
import wave
import collections
import os
import sys
from google.cloud import speech, texttospeech
from openai import OpenAI
import simpleaudio as sa   # add at top of file: pip install simpleaudio

client = OpenAI(api_key="")

# =============================
# RECORD AUDIO
# =============================
def record_audio(filename, record_seconds=10, sample_rate=16000):
    chunk = 1024
    format = pyaudio.paInt16
    channels = 1

    audio = pyaudio.PyAudio()
    stream = audio.open(format=format, channels=channels,
                        rate=sample_rate, input=True,
                        frames_per_buffer=chunk)

    print("🎙️ Recording...")
    frames = []

    for _ in range(0, int(sample_rate / chunk * record_seconds)):
        data = stream.read(chunk, exception_on_overflow=False)
        frames.append(data)

    print("✅ Recording complete.")

    stream.stop_stream()
    stream.close()
    audio.terminate()

    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(audio.get_sample_size(format))
        wf.setframerate(sample_rate)
        wf.writeframes(b''.join(frames))


def record_until_speech_then_silence(
    filename: str,
    sample_rate: int = 16000,
    calibration_ms: int = 600,
    min_speech_ms: int = 300,
    silence_ms: int = 1200,
    hysteresis_ratio: float = 0.7,
    preroll_ms: int = 300,
    max_seconds: int = 120,
    wait_timeout_ms: int = 20000,
):
    """
    Self-calibrating RMS-based VAD recorder.
    - Listens to ambient for `calibration_ms` to estimate noise floor.
    - Starts when RMS exceeds start_threshold for at least `min_speech_ms`.
    - Includes `preroll_ms` of audio before detected start.
    - Stops when RMS stays below stop_threshold for `silence_ms`.
    - Thresholds computed from ambient: stop_threshold = ambient + 200, start_threshold = stop_threshold + (stop_threshold * hysteresis_ratio)
    """

    # Use 30 ms frames for responsive VAD
    frame_ms = 30
    chunk = int(sample_rate * frame_ms / 1000)  # 480 at 16kHz
    fmt = pyaudio.paInt16
    channels = 1

    def rms(frame_bytes: bytes) -> float:
        if not frame_bytes:
            return 0.0
        total = 0
        count = len(frame_bytes) // 2
        for i in range(0, len(frame_bytes), 2):
            sample = int.from_bytes(frame_bytes[i:i+2], 'little', signed=True)
            total += sample * sample
        return (total / max(1, count)) ** 0.5

    audio = pyaudio.PyAudio()
    stream = audio.open(format=fmt, channels=channels, rate=sample_rate, input=True, frames_per_buffer=chunk)

    chunk_ms = int(1000 * chunk / sample_rate)  # ~30ms
    preroll_chunks = max(1, preroll_ms // max(1, chunk_ms))
    pre_buffer = collections.deque(maxlen=preroll_chunks)

    # 1) Ambient calibration
    ambient_levels = []
    ambient_frames_needed = max(1, calibration_ms // max(1, chunk_ms))
    print("🎚️ Calibrating noise floor...")
    for _ in range(ambient_frames_needed):
        data = stream.read(chunk, exception_on_overflow=False)
        ambient_levels.append(rms(data))
        pre_buffer.append(data)  # also seeds preroll buffer
    ambient = (sum(ambient_levels) / max(1, len(ambient_levels))) if ambient_levels else 0.0
    stop_threshold = max(150.0, ambient + 150.0)
    start_threshold = stop_threshold * (1.0 + hysteresis_ratio)

    frames = []
    started = False
    speech_ms = 0
    silent_ms_acc = 0
    total_ms = 0
    waited_before_start_ms = 0

    print(f"🎙️ Waiting for your voice... (start>{int(start_threshold)}, stop<{int(stop_threshold)})")
    try:
        while True:
            data = stream.read(chunk, exception_on_overflow=False)
            level = rms(data)
            total_ms += chunk_ms

            if not started:
                pre_buffer.append(data)
                if level >= start_threshold:
                    speech_ms += chunk_ms
                else:
                    speech_ms = 0
                if speech_ms >= min_speech_ms:
                    # If TTS is currently playing, stop it (barge-in)
                    try:
                        if is_speaking():
                            stop_speaking()
                    except Exception:
                        pass
                    started = True
                    frames.extend(list(pre_buffer))
                    pre_buffer.clear()
                    frames.append(data)
                    silent_ms_acc = 0
                    print("🎙️ Recording (voice detected)...")
                waited_before_start_ms += chunk_ms
                if waited_before_start_ms >= wait_timeout_ms:
                    print("⏳ No speech detected, continuing to listen...")
                    break
                continue

            # After start: collect and check for trailing silence
            frames.append(data)
            if level <= stop_threshold:
                silent_ms_acc += chunk_ms
            else:
                silent_ms_acc = 0

            if silent_ms_acc >= silence_ms:
                print("✅ Recording complete (voice ended).")
                break

            if total_ms >= max_seconds * 1000:
                print("⏱️ Max duration reached. Stopping.")
                break
    finally:
        stream.stop_stream()
        stream.close()
        audio.terminate()

    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(audio.get_sample_size(fmt))
        wf.setframerate(sample_rate)
        wf.writeframes(b''.join(frames))

# =============================
# SPEECH TO TEXT (Google STT)
# =============================
def transcribe_file(filename):
    stt_client = speech.SpeechClient()

    # Log basic audio info and skip very short or empty audio
    try:
        with wave.open(filename, 'rb') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            duration = frames / float(rate or 1)
            print(f"ℹ️ Audio duration: {duration:.2f}s, rate: {rate} Hz")
            if duration < 0.18:
                print("⚠️ Very short audio, skipping transcription.")
                return ""
    except Exception:
        pass

    with open(filename, 'rb') as audio_file:
        content = audio_file.read()

    audio = speech.RecognitionAudio(content=content)

    def do_recognize(lang_code: str, alt_langs=None):
        cfg = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=16000,
            language_code=lang_code,
            enable_automatic_punctuation=True,
            use_enhanced=True,
            model="latest_long",
            alternative_language_codes=(alt_langs or []),
            speech_contexts=[
                speech.SpeechContext(
                    phrases=[
                        "hello", "hey", "hi", "yes", "no", "stop", "exit", "quit",
                        "Audible", "Pune", "schooling", "2019", "first",
                    ],
                    boost=12.0,
                )
            ],
            # alternative_language_codes could be added if needed
        )
        try:
            return stt_client.recognize(config=cfg, audio=audio)
        except Exception as e:
            print(f"⚠️ STT error ({lang_code}): {e}")
            return None

    # Try Indian English with alternatives, then fallback to en-US
    attempts = [
        ("en-IN", ["en-US", "hi-IN"]),
        ("hi-IN", ["en-IN", "en-US"]),
        ("en-US", ["en-IN", "hi-IN"]),
    ]
    for lang, alts in attempts:
        response = do_recognize(lang, alt_langs=alts)
        transcript = ""
        if response is not None:
            for result in response.results:
                transcript += result.alternatives[0].transcript
        if transcript.strip():
            print(f"📝 You said: {transcript}")
            return transcript

    # OpenAI fallback (Whisper / GPT-4o Transcribe)
    try:
        print("↪️ Falling back to OpenAI transcription...")
        oai_client = globals().get("client")
        if oai_client is None:
            raise RuntimeError("OpenAI client not initialized")
        with open(filename, "rb") as f:
            # Prefer GPT-4o Transcribe when available; fallback to whisper-1
            try:
                oai_resp = oai_client.audio.transcriptions.create(
                    model="gpt-4o-transcribe",
                    file=f,
                )
                text = getattr(oai_resp, "text", None) or (oai_resp.get("text") if isinstance(oai_resp, dict) else None)
                if text and text.strip():
                    print(f"📝 You said (OpenAI): {text}")
                    return text
            except Exception as e:
                print(f"⚠️ OpenAI gpt-4o-transcribe error: {e}")
                f.seek(0)
                try:
                    oai_resp2 = oai_client.audio.transcriptions.create(
                        model="whisper-1",
                        file=f,
                    )
                    text2 = getattr(oai_resp2, "text", None) or (oai_resp2.get("text") if isinstance(oai_resp2, dict) else None)
                    if text2 and text2.strip():
                        print(f"📝 You said (Whisper): {text2}")
                        return text2
                except Exception as e2:
                    print(f"⚠️ OpenAI whisper-1 error: {e2}")
    except Exception as e_all:
        print(f"⚠️ OpenAI fallback failed: {e_all}")

    print("❌ No transcription returned")
    return ""


# =============================
# OPENAI GPT RESPONSE
# =============================

def generate_response(user_text, history):
    # Append new user text to conversation
    history.append({"role": "user", "content": user_text})

    response = client.chat.completions.create(
        model="gpt-4o-mini",  # lightweight conversational model
        messages=history
    )

    ai_text = response.choices[0].message.content
    print(f"🤖 Agent: {ai_text}")

    # Append AI response to conversation
    history.append({"role": "assistant", "content": ai_text})
    return ai_text, history
# =============================
# TEXT TO SPEECH (Google TTS)
# =============================

def hinglish_to_ssml(text: str) -> str:
    """
    Convert a Hinglish sentence into SSML where English words
    are wrapped in <lang xml:lang="en-US"> and Hindi words stay as-is.
    """
    words = text.split()
    ssml_parts = []

    for word in words:
        if re.search(r'[a-zA-Z]', word):  # English word
            ssml_parts.append(f'<lang xml:lang="en-US">{word}</lang>')
        else:  # Hindi (or other script)
            ssml_parts.append(word)

    return "<speak>" + " ".join(ssml_parts) + "</speak>"



def _byte_len(s: str) -> int:
    return len(s.encode("utf-8"))


def _split_into_sentences(text: str) -> list[str]:
    # Simple sentence splitter for ., !, ? including Hindi danda ।
    parts = re.split(r"([.!?।])", text)
    sentences = []
    cur = ""
    for i in range(0, len(parts), 2):
        seg = parts[i].strip()
        punct = parts[i + 1] if i + 1 < len(parts) else ""
        if not seg:
            continue
        sentence = (seg + punct).strip()
        sentences.append(sentence)
    if not sentences:
        return [text]
    return sentences


def _chunk_text_for_ssml(text: str, max_bytes: int = 4500) -> list[str]:
    # Build chunks such that hinglish_to_ssml(chunk) is under max_bytes
    sentences = _split_into_sentences(text)
    chunks = []
    current = ""
    for sent in sentences:
        candidate = (current + " " + sent).strip() if current else sent
        ssml = hinglish_to_ssml(candidate)
        if _byte_len(ssml) <= max_bytes:
            current = candidate
        else:
            if current:
                chunks.append(current)
                current = sent
            else:
                # Single sentence too large; hard-split by words
                words = sent.split()
                wcur = ""
                for w in words:
                    wcand = (wcur + " " + w).strip() if wcur else w
                    if _byte_len(hinglish_to_ssml(wcand)) <= max_bytes:
                        wcur = wcand
                    else:
                        if wcur:
                            chunks.append(wcur)
                            wcur = w
                        else:
                            # Extremely long token; truncate defensively
                            chunks.append(w[:max(1, int(max_bytes/4))])
                            wcur = w[max(1, int(max_bytes/4)):]
                if wcur:
                    chunks.append(wcur)
                current = ""
    if current:
        chunks.append(current)
    return chunks


_speak_thread = None
_speak_stop_event = None
_speak_lock = None
_current_play: sa.PlayObject | None = None

# Initialize threading primitives lazily to avoid issues on import
def _tts_init_once():
    global _speak_stop_event, _speak_lock
    if _speak_stop_event is None:
        import threading
        _speak_stop_event = threading.Event()
    if _speak_lock is None:
        import threading
        _speak_lock = threading.Lock()


def _speak_worker(text: str, output_file: str):
    """Synthesize to temp chunks and play sequentially via simpleaudio. Stop immediately when stop_speaking() is called."""
    global _current_play
    _tts_init_once()
    tts_client = texttospeech.TextToSpeechClient()
    voice = texttospeech.VoiceSelectionParams(
        language_code="hi-IN",
        ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL,
    )
    audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.LINEAR16)

    chunks = _chunk_text_for_ssml(text)
    temp_files = []
    try:
        # Synthesize
        for idx, chunk in enumerate(chunks, 1):
            if _speak_stop_event.is_set():
                break
            ssml_text = hinglish_to_ssml(chunk)
            synthesis_input = texttospeech.SynthesisInput(ssml=ssml_text)
            try:
                response = tts_client.synthesize_speech(input=synthesis_input, voice=voice, audio_config=audio_config)
            except Exception:
                # best-effort: skip this chunk on transient errors
                continue
            temp_path = f"{os.path.splitext(output_file)[0]}_part{idx}.wav"
            with open(temp_path, "wb") as out:
                out.write(response.audio_content)
            temp_files.append(temp_path)

        # Play sequentially, interruptible
        for path in temp_files:
            if _speak_stop_event.is_set():
                break
            try:
                wave_obj = sa.WaveObject.from_wave_file(path)
                _current_play = wave_obj.play()
                while _current_play.is_playing():
                    if _speak_stop_event.is_set():
                        _current_play.stop()
                        break
                    # small sleep to avoid busy-wait
                    import time
                    time.sleep(0.04)
            finally:
                _current_play = None

        # Copy last chunk to output_file for compatibility
        if temp_files and not _speak_stop_event.is_set() and output_file != temp_files[-1]:
            try:
                with open(temp_files[-1], "rb") as src, open(output_file, "wb") as dst:
                    dst.write(src.read())
            except Exception:
                pass
    finally:
        # Cleanup
        for path in temp_files:
            try:
                os.remove(path)
            except OSError:
                pass


def stop_speaking():
    """Stop any ongoing TTS playback immediately."""
    global _speak_thread, _current_play
    _tts_init_once()
    with _speak_lock:
        _speak_stop_event.set()
        try:
            if _current_play is not None:
                _current_play.stop()
        except Exception:
            pass
        try:
            if _speak_thread and _speak_thread.is_alive():
                _speak_thread.join(timeout=0.8)
        except Exception:
            pass
        _speak_thread = None
        _speak_stop_event.clear()


def start_speaking(text: str, output_file: str = "response.wav"):
    """Start TTS in the background so the loop can immediately continue listening."""
    global _speak_thread
    _tts_init_once()
    # Ensure no overlap
    stop_speaking()
    import threading
    t = threading.Thread(target=_speak_worker, args=(text, output_file), daemon=True)
    _speak_thread = t
    t.start()


def is_speaking() -> bool:
    try:
        return _current_play is not None and _current_play.is_playing()
    except Exception:
        return False


def speak_text(text, output_file="response.wav"):
    client = texttospeech.TextToSpeechClient()

    voice = texttospeech.VoiceSelectionParams(
        language_code="hi-IN",
        ssml_gender=texttospeech.SsmlVoiceGender.NEUTRAL
    )
    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16
    )

    chunks = _chunk_text_for_ssml(text)

    temp_files = []
    try:
        for idx, chunk in enumerate(chunks, 1):
            ssml_text = hinglish_to_ssml(chunk)
            synthesis_input = texttospeech.SynthesisInput(ssml=ssml_text)
            response = client.synthesize_speech(
                input=synthesis_input, voice=voice, audio_config=audio_config
            )
            temp_path = f"{os.path.splitext(output_file)[0]}_part{idx}.wav"
            with open(temp_path, "wb") as out:
                out.write(response.audio_content)
            temp_files.append(temp_path)

        # Play sequentially
        for path in temp_files:
            if os.name == "nt":  # Windows
                os.system(
                    f'powershell -WindowStyle Hidden -c (New-Object Media.SoundPlayer "{path}").PlaySync()'
                )
            elif sys.platform == "darwin":  # macOS
                os.system(f"afplay {path} &")
            else:  # Linux
                os.system(f"aplay {path} >/dev/null 2>&1 &")

        # Optionally keep last chunk as output_file for compatibility
        if temp_files:
            try:
                if output_file != temp_files[-1]:
                    # copy last part to output_file
                    with open(temp_files[-1], "rb") as src, open(output_file, "wb") as dst:
                        dst.write(src.read())
            except Exception:
                pass
    finally:
        # Clean up temp parts
        for path in temp_files:
            try:
                os.remove(path)
            except OSError:
                pass



# =============================
# MAIN LOOP
# =============================
def voice_agent():
    history = [{"role": "system", "content": "You are a helpful conversational assistant."}]

    while True:
        filename = "input.wav"
        # Start when voice begins and stop after trailing silence (self-calibrated)
        record_until_speech_then_silence(
            filename,
            sample_rate=16000,
            calibration_ms=600,
            min_speech_ms=300,
            silence_ms=1200,
            hysteresis_ratio=0.7,
            preroll_ms=300,
            max_seconds=120,
        )

        user_text = transcribe_file(filename)
        if not user_text:
            continue

        # Exit only on the exact word 'exit' or 'quit'
        if re.search(r"\b(exit|quit)\b", user_text, re.IGNORECASE):
            print("👋 Exiting voice agent.")
            break

        response_text, history = generate_response(user_text, history)
        # Speak in the background while we immediately go back to listening
        start_speaking(response_text)


if __name__ == "__main__":
    voice_agent()
