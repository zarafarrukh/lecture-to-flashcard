from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
import numpy as np
import torch

def load_llm(model_id="microsoft/Phi-3-mini-4k-instruct"):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    llm = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, device_map="auto")
    return tokenizer, llm

def load_sbert(model_id="all-MiniLM-L6-v2"):
    return SentenceTransformer(model_id)

def generate_flashcards(transcript, tokenizer, llm):
    messages = [
        {"role": "user", "content": f"""Create 5 flashcards from this lecture transcript.
Use exactly this format for each:
Q: question
A: answer

Transcript:
{transcript}"""}
    ]

    # This returns a dictionary-like object containing tensors
    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(llm.device)

    outputs = llm.generate(
        **inputs,  # Use ** to unpack the dictionary (input_ids and attention_mask)
        max_new_tokens=512,
        do_sample=False
    )

    # Access the shape of input_ids specifically
    input_length = inputs.input_ids.shape[1]

    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return response
    
def generate_mcqs(transcript, tokenizer, llm):
    messages = [
        {"role": "user", "content": f"""Create 3 multiple choice questions from this lecture transcript.
Use exactly this format:

Q: question here
A) option
B) option
C) option
D) option
Answer: correct letter

Transcript:
{transcript}"""}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        add_generation_prompt=True
    ).to(llm.device)

    # Add ** to unpack inputs
    outputs = llm.generate(
        **inputs,
        max_new_tokens=512,
        do_sample=False
    )
    input_length = inputs.input_ids.shape[1]
    response = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True)
    return response

def extract_key_concepts(transcript, sbert):
    # Split transcript into sentences
    sentences = [s.strip() for s in transcript.split(".") if len(s.strip()) > 10]

    if len(sentences) < 3:
        return "Not enough content to cluster."

    # Encode sentences into embeddings
    embeddings = sbert.encode(sentences)

    # Cluster into 3 topic groups
    n_clusters = min(3, len(sentences))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    labels = kmeans.fit_predict(embeddings)

    # Pick the sentence closest to each cluster center
    result = ""
    for i in range(n_clusters):
        cluster_indices = np.where(labels == i)[0]
        cluster_embeddings = embeddings[cluster_indices]
        center = kmeans.cluster_centers_[i]
        closest = cluster_indices[np.argmin(np.linalg.norm(cluster_embeddings - center, axis=1))]
        result += f"📌 Concept {i+1}: {sentences[closest]}\n\n"

    return result
