import gradio as gr
import fitz
from transcription import load_whisper_model, transcribe_audio
from generation import load_llm, load_sbert, generate_flashcards, generate_mcqs, extract_key_concepts

# Load models once when the app starts
whisper_model = load_whisper_model()
tokenizer, llm = load_llm()
sbert = load_sbert()

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    return "".join([page.get_text() for page in doc])

def flashforward(audio, pdf):
    transcript = ""

    if audio is not None:
        transcript = transcribe_audio(whisper_model, audio)
    elif pdf is not None:
        transcript = extract_text_from_pdf(pdf)
    else:
        return "Please upload an audio file or PDF.", ""

    flashcards = generate_flashcards(transcript)
    return transcript, flashcards

with gr.Blocks(title="FlashForward") as app:
    gr.Markdown("# ⚡ FlashForward")
    gr.Markdown("### Turn any lecture into flashcards instantly")

    with gr.Row():
        audio_input = gr.Audio(type="filepath", label="Upload Lecture Audio")
        pdf_input = gr.File(label="Upload PDF Notes", file_types=[".pdf"])

    generate_btn = gr.Button("Generate Flashcards", variant="primary")

    with gr.Row():
        transcript_box = gr.Textbox(label="Transcript", lines=8)
        flashcard_box = gr.Textbox(label="Flashcards", lines=8)

    generate_btn.click(
        fn=flashforward,
        inputs=[audio_input, pdf_input],
        outputs=[transcript_box, flashcard_box]
    )

if __name__ == "__main__":
    app.launch(share=True)
