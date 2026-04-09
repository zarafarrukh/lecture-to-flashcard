import whisper

def load_whisper_model(model_name="base"):
    return whisper.load_model(model_name)

def transcribe_audio(model, audio_path):
    result = model.transcribe(audio_path)
    return result["text"]
