
import torch
import numpy as np
import fitz
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from sentence_transformers import SentenceTransformer

# Load Models
model_id = "microsoft/Phi-3-mini-4k-instruct"
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
llm = AutoModelForCausalLM.from_pretrained(
    model_id, quantization_config=bnb_config, device_map="auto"
)
sbert = SentenceTransformer("all-MiniLM-L6-v2")

# Logic
def calculate_difficulty(question, answer):
    vecs = sbert.encode([question, answer])
    cos_sim = np.dot(vecs[0], vecs[1]) / (np.linalg.norm(vecs[0]) * np.linalg.norm(vecs[1]) + 1e-8)
    diff_score = 1.0 - cos_sim
    if diff_score > 0.6: return "Hard", "#ef4444"
    elif diff_score > 0.4: return "Medium", "#f59e0b"
    else: return "Easy", "#10b981"

def extract_text_from_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    return "".join([page.get_text() for page in doc])

def generate_study_bundle(transcript):
    prompt = (
        "Based on this transcript, generate 6 Flashcards and 3 MCQs.\n"
        "Format flashcards exactly as Q: [question] A: [answer].\n"
        "Format MCQs exactly as Q: [question] A) B) C) D) Answer: [letter].\n\n"
        f"Transcript:\n{transcript}"
    )
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], return_tensors="pt", add_generation_prompt=True).to(llm.device)
    outputs = llm.generate(**inputs, max_new_tokens=1024, do_sample=False)
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

def tutor_chat(user_message, history, transcript, sentences, embs):
    if not transcript.strip() or embs is None: return "Please process a lecture first!"
    
    q_emb = sbert.encode([user_message])[0]
    scores = np.dot(embs, q_emb) / (np.linalg.norm(embs, axis=1) * np.linalg.norm(q_emb) + 1e-8)
    max_score = np.max(scores)
    context = " \n".join([sentences[i] for i in np.argsort(scores)[-3:][::-1]])

    if max_score < 0.15 or user_message.strip().lower() in ["hi", "hello", "hey", "help", "hi!", "sup"]:
        system_prompt = "You are a friendly AI study tutor. Greet the user warmly in exactly ONE sentence. Ask what specific concept they want to review. Do NOT quote the lecture or use timestamps."
    else:
        system_prompt = (
            "You are a highly concise AI tutor. Answer using ONLY the provided context.\n"
            "CRITICAL RULES: 1. Max 2 sentences. 2. NO filler. 3. MUST end with exact timestamp.\n"
            "REQUIRED FORMAT: [Your concise answer.] (Source: [MM:SS - MM:SS])\n\n"
            f"Context:\n{context}"
        )

    messages = [{"role": "system", "content": system_prompt}]
    for h, a in history: messages.extend([{"role": "user", "content": h}, {"role": "assistant", "content": a}])
    messages.append({"role": "user", "content": user_message})

    inputs = tokenizer.apply_chat_template(messages, return_tensors="pt", add_generation_prompt=True).to(llm.device)
    outputs = llm.generate(**inputs, max_new_tokens=100, do_sample=True, temperature=0.2)
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

def feynman_eval(user_explanation, sentences, embs):
    if not user_explanation.strip() or embs is None: return "Please process a lecture first."
    user_emb = sbert.encode([user_explanation])[0]
    scores = np.dot(embs, user_emb) / (np.linalg.norm(embs, axis=1) * np.linalg.norm(user_emb) + 1e-8)
    best_score = np.max(scores)
    relevant_context = " ".join([sentences[i] for i in np.argsort(scores)[-3:][::-1]])

    if best_score > 0.65: status, pre = "🟢 **Excellent Understanding!**", "The user accurately explained a concept. Praise them briefly"
    elif best_score > 0.4: status, pre = "🟡 **On the Right Track**", "Partially correct but missing details. Gently correct them"
    else: status, pre = "🔴 **Needs Review**", "The user is confused. Gently explain the correct concept"

    prompt = f"{pre} using ONLY this context: {relevant_context}. User explanation: {user_explanation}"
    inputs = tokenizer.apply_chat_template([{"role": "system", "content": prompt}], return_tensors="pt", add_generation_prompt=True).to(llm.device)
    outputs = llm.generate(**inputs, max_new_tokens=200, do_sample=False)
    return f"{status} *(Semantic Match: {int(best_score*100)}%)*\n\n**AI Feedback:** {tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)}"

def format_flashcards_to_html(raw_text):
    html = "<style>.f-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 20px; padding: 10px; } .f-card { perspective: 1000px; cursor: pointer; height: 220px; transition: transform 0.2s; } .f-card:hover { transform: translateY(-5px); } .f-inner { position: relative; width: 100%; height: 100%; transition: transform 0.6s; transform-style: preserve-3d; } .f-check { display: none; } .f-check:checked ~ .f-inner { transform: rotateY(180deg); } .f-front, .f-back { position: absolute; width: 100%; height: 100%; backface-visibility: hidden; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 20px; border-radius: 12px; text-align: center; box-shadow: 0 4px 15px rgba(0,0,0,0.08); } .f-front { background: #ffffff !important; color: #1e1b4b !important; border: 2px solid #e0e7ff !important; font-weight: 700; } .f-back { background: linear-gradient(135deg, #4f46e5 0%, #3730a3 100%) !important; color: #ffffff !important; transform: rotateY(180deg); font-weight: 500; } .f-back * { color: #ffffff !important; } .diff-badge { position: absolute; top: 10px; right: 10px; padding: 4px 10px; border-radius: 12px; font-size: 0.75em; color: white; font-weight: 800; } .rate-radio { display: none; } .sm2-btns { display: flex; gap: 10px; margin-top: 15px; justify-content: center; width: 100%; } .sm2-btn { padding: 6px 16px; border-radius: 6px; border: none; cursor: pointer; font-weight: bold; color: white !important; font-size: 0.9em; transition: transform 0.1s;} .sm2-btn:hover { transform: scale(1.05); } .btn-hard { background: #ef4444 !important; } .btn-easy { background: #10b981 !important; } .sm2-feedback { display: none; margin-top: 15px; font-size: 0.9em; color: #a7f3d0 !important; font-weight: bold; background: rgba(0,0,0,0.2); padding: 8px 12px; border-radius: 8px; animation: fadeIn 0.3s; } .rate-radio:checked ~ .sm2-btns { display: none !important; } .rate-radio:checked ~ .sm2-feedback { display: inline-block !important; } @keyframes fadeIn { from { opacity: 0; } to { opacity: 1; } }</style><div class='f-grid'>"
    for idx, block in enumerate(raw_text.split("Q:")):
        if "A:" in block:
            q, a = block.split("A:")[0].strip(), block.split("A:")[1].strip()
            label, color = calculate_difficulty(q, a)
            html += f"<label class='f-card' id='card-{idx}'><input type='checkbox' class='f-check'><div class='f-inner'><div class='f-front'><span class='diff-badge' style='background: {color};'>{label}</span>{q}</div><div class='f-back'><div style='margin-bottom: auto; margin-top:auto;'>{a}</div><input type='radio' name='rate-{idx}' id='hard-{idx}' class='rate-radio'><input type='radio' name='rate-{idx}' id='easy-{idx}' class='rate-radio'><div class='sm2-btns'><label for='hard-{idx}' class='sm2-btn btn-hard' onclick='event.stopPropagation();'>Hard</label><label for='easy-{idx}' class='sm2-btn btn-easy' onclick='event.stopPropagation();'>Easy</label></div><div class='sm2-feedback'>✅ Scheduled via SM-2</div></div></div></label>"
    return html + "</div>"

def format_mcqs_to_html(raw_text):
    html = "<style>.mcq-check { display: none; } .mcq-check:checked ~ .mcq-solution { display: block; animation: fadeIn 0.3s ease-in-out; } .mcq-solution { display: none; margin-top: 15px; padding-top: 12px; border-top: 2px dashed #a7f3d0; } .mcq-btn { cursor: pointer; display: inline-block; background: #f0fdf4; color: #059669; font-weight: 700; padding: 8px 16px; border-radius: 8px; user-select: none; transition: all 0.2s ease; border: 1px solid #a7f3d0; font-size: 0.9em; } .mcq-btn:hover { background: #d1fae5; transform: translateY(-1px); box-shadow: 0 2px 5px rgba(0,0,0,0.05); } .mcq-btn:active { transform: translateY(0); }</style><div style='display: flex; flex-direction: column; gap: 15px;'>"
    for idx, block in enumerate(raw_text.split("Q:")):
        if "Answer:" in block:
            try:
                parts = block.split("Answer:")
                lines = parts[0].strip().split('\n')
                html += f"<div style='background: white; padding: 24px; border-radius: 12px; border-left: 6px solid #10b981; box-shadow: 0 2px 10px rgba(0,0,0,0.05);'><div style='font-weight: 800; color: #111827; margin-bottom: 12px; font-size: 1.1em;'>❓ {lines[0].strip()}</div><div style='color: #374151; line-height: 1.6; font-weight: 500; margin-left: 10px; margin-bottom: 18px;'>{'<br>'.join([l.strip() for l in lines[1:] if l.strip()])}</div><label for='mcq-{idx}' class='mcq-btn'>👁️ Reveal Solution</label><input type='checkbox' id='mcq-{idx}' class='mcq-check'><div class='mcq-solution'><div style='color: #047857; font-weight: 800; font-size: 1.1em;'>✅ Correct: {parts[1].strip()}</div></div></div>"
            except Exception: pass
    return html + "</div>"