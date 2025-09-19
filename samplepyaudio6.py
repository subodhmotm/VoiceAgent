import re
import pyaudio
import wave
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


# =============================
# SPEECH TO TEXT (Google STT)
# =============================
def transcribe_file(filename):
    client = speech.SpeechClient()

    with open(filename, 'rb') as audio_file:
        content = audio_file.read()

    audio = speech.RecognitionAudio(content=content)
    config = speech.RecognitionConfig(
        encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
        sample_rate_hertz=16000,
        language_code="en-US"
    )

    response = client.recognize(config=config, audio=audio)

    transcript = ""
    for result in response.results:
        transcript += result.alternatives[0].transcript

    if transcript.strip() == "":
        print("❌ No transcription returned")
    else:
        print(f"📝 You said: {transcript}")

    return transcript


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
        record_audio(filename, record_seconds=5)

        user_text = transcribe_file(filename)
        if not user_text:
            continue

        if "exit" in user_text.lower() or "quit" in user_text.lower():
            print("👋 Exiting voice agent.")
            break

        response_text, history = generate_response(user_text, history)
        speak_text(response_text)


if __name__ == "__main__":
    voice_agent()
