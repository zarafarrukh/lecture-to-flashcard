import whisper

model = whisper.load_model("base")

def format_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"

def transcribe(audio_path):
    result = model.transcribe(audio_path)
    transcript = ""
    timestamped_segments = []
    
    for segment in result["segments"]:
        text = segment["text"].strip()
        start = format_time(segment["start"])
        end = format_time(segment["end"])
        transcript += text + " "
        timestamped_segments.append(f"[{start} - {end}] {text}")
        
    return transcript.strip(), timestamped_segments
