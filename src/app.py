
import gradio as gr
import transcription as ts
import generation as gen

empty_state = """
<style>@keyframes breathe { 0%,100%{opacity:.5;transform:scale(1)} 50%{opacity:1;transform:scale(1.02)} } .es-wrap { display:flex; flex-direction:column; align-items:center; justify-content:center; padding:64px 32px; border:1.5px dashed #c7d2fe; border-radius:16px; background:#fafafe; animation:breathe 3s ease-in-out infinite; } .es-icon { width:40px; height:40px; margin-bottom:14px; opacity:.35; } .es-title { font-family:'DM Sans',sans-serif; font-size:14px; font-weight:600; color:#4338ca; } .es-sub { font-size:12px; color:#94a3b8; margin-top:4px; }</style>
<div class="es-wrap"><svg class="es-icon" viewBox="0 0 24 24" fill="none" stroke="#6366f1" stroke-width="1.5"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></svg><div class="es-title">Awaiting lecture source</div><div class="es-sub">Upload audio or a PDF and hit Generate</div></div>
"""

custom_css = """@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,400;0,500;0,600;1,400&family=Syne:wght@700;800&display=swap'); *, *::before, *::after { box-sizing: border-box; } .gradio-container { background: #f8f7ff !important; font-family: 'DM Sans', sans-serif !important; } .ff-header { background: #1e1b4b; border-radius: 16px; padding: 28px 32px; margin-bottom: 24px; position: relative; overflow: hidden; } .ff-header h1 { font-family: 'Syne', sans-serif !important; font-size: 2.2em !important; font-weight: 800 !important; color: #a5b4fc !important; margin: 0 0 4px !important; } .ff-header p { color: #c7d2fe; font-size: .95em; margin: 0; font-weight: 400; } .ff-sidebar, .ff-dash { background: #ffffff; border: 1.5px solid #e0e7ff; border-radius: 16px; padding: 20px !important; } .ff-dash { min-height: 480px; } .ff-btn > button { background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%) !important; color: #ffffff !important; border: none !important; border-radius: 10px !important; font-weight: 600 !important; height: 46px !important; transition: opacity .2s, transform .15s !important; box-shadow: 0 4px 14px rgba(79,70,229,.3) !important; } .ff-btn > button:hover { opacity: .9 !important; transform: translateY(-1px) !important; } .ff-transcript textarea { font-family: 'DM Sans', sans-serif !important; font-size: 13px !important; line-height: 1.6 !important; border-radius: 10px !important; border: 1.5px solid #e0e7ff !important; background: #fafafe !important; color: #374151 !important; } .ff-status p { font-size: 12.5px !important; color: #6366f1 !important; background: #eef2ff; border-radius: 8px; padding: 8px 12px; margin: 0 0 12px !important; } .ff-label p, .ff-label h3 { font-size: 11px !important; font-weight: 600 !important; letter-spacing: .07em !important; text-transform: uppercase !important; color: #94a3b8 !important; margin: 0 0 6px !important; }"""

with gr.Blocks(theme=gr.themes.Base(font=gr.themes.GoogleFont("DM Sans")), css=custom_css) as app:
    gr.HTML("<div class='ff-header'><h1>FlashForward</h1><p>Multimodal Neural Learning Pipeline (RAG & SM-2)</p></div>")
    
    stored_transcript, stored_sentences, stored_embeddings = gr.State(""), gr.State([]), gr.State(None)

    with gr.Row():
        with gr.Column(scale=1, elem_classes=["ff-sidebar"]):
            gr.Markdown("**Source**", elem_classes=["ff-label"])
            audio_input = gr.Audio(type="filepath", label="Lecture recording")
            pdf_input = gr.File(label="Lecture PDF", file_types=[".pdf"])
            generate_btn = gr.Button("Generate materials", variant="primary", elem_classes=["ff-btn"])
            gr.HTML("<hr style='border:none;border-top:1.5px solid #e0e7ff;margin:16px 0'>")
            gr.Markdown("**Transcript**", elem_classes=["ff-label"])
            transcript_box = gr.Textbox(show_label=False, lines=13, placeholder="Transcribed content...", elem_classes=["ff-transcript"])

        with gr.Column(scale=2, elem_classes=["ff-dash"]):
            with gr.Tabs():
                with gr.Tab("Flashcards"): flashcard_box = gr.HTML(value=empty_state)
                with gr.Tab("Practice Quiz"): mcq_box = gr.HTML(value=empty_state)
                with gr.Tab("Feynman Test"):
                    gr.Markdown("### Explain a Concept\nThe AI will mathematically compare your explanation to the lecture vectors.")
                    feynman_input = gr.Textbox(lines=4, placeholder="e.g., A Neural Network is...", show_label=False)
                    feynman_btn = gr.Button("Evaluate My Understanding", variant="secondary")
                    feynman_output = gr.Markdown("*Awaiting your explanation...*")
                with gr.Tab("Chat with Lecture"):
                    chat_status = gr.Markdown("Chat is inactive until a lecture is processed.", elem_classes=["ff-status"])
                    chatbot = gr.ChatInterface(fn=gen.tutor_chat, additional_inputs=[stored_transcript, stored_sentences, stored_embeddings])

    def process_all(audio, pdf):
        transcript, sentences = "", []
        if audio:
            t_text, t_segs = ts.transcribe(audio)
            transcript += t_text + "\n\n"
            sentences.extend(t_segs)
        if pdf:
            p_text = gen.extract_text_from_pdf(pdf)
            transcript += p_text + "\n\n"
            sentences.extend([s.strip() + "." for s in p_text.split(".") if len(s.strip()) > 10])
            
        if not transcript.strip(): return "Error: No input.", empty_state, empty_state, "Chat inactive", "", [], None

        embs = gen.sbert.encode(sentences) if sentences else None
        bundle = gen.generate_study_bundle(transcript)

        return (
            transcript, gen.format_flashcards_to_html(bundle), gen.format_mcqs_to_html(bundle),
            "✅ Chat is live with Acoustic Timestamps!", transcript, sentences, embs
        )

    def reset_dashboard():
        return ("", empty_state, empty_state, "Chat is inactive until a lecture is processed.", "", [], None)

    audio_input.clear(fn=reset_dashboard, outputs=[transcript_box, flashcard_box, mcq_box, chat_status, stored_transcript, stored_sentences, stored_embeddings])
    pdf_input.clear(fn=reset_dashboard, outputs=[transcript_box, flashcard_box, mcq_box, chat_status, stored_transcript, stored_sentences, stored_embeddings])
    generate_btn.click(fn=process_all, inputs=[audio_input, pdf_input], outputs=[transcript_box, flashcard_box, mcq_box, chat_status, stored_transcript, stored_sentences, stored_embeddings])
    feynman_btn.click(fn=gen.feynman_eval, inputs=[feynman_input, stored_sentences, stored_embeddings], outputs=[feynman_output])

if __name__ == "__main__":
    app.launch(share=True)