# ⚡ FlashForward: Multimodal Neural Learning Pipeline
Upload lecture audio or PDF notes → get algorithmic flashcards, RAG tutor chat, and a semantic Feynman Evaluator. Powered by Whisper, SBERT, and Phi-3.

## 🚀 Setup Instructions

Due to the VRAM requirements of the multi-model pipeline, the recommended way to run this application is via Google Colab. 

### Option 1: One-Click Colab Deployment (Recommended)
Click the badge below to open the complete, runnable notebook directly in Google Colab. 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://drive.google.com/file/d/1GoB-AXrEd9Y_PZ4Jyh0I8UjmlakSBnrm/view?usp=sharing)

**Colab Instructions:**
1. Click the badge above.
2. In Colab, go to **Runtime > Change runtime type** and ensure the Hardware Accelerator is set to **T4 GPU**.
3. Select **Run all**.
4. Scroll to the bottom of the notebook and click the public Gradio URL (e.g., `https://xxxx.gradio.live`) to open the web interface.

**Need a file to test with?** Download `audio_test.m4a` or `lecture_notes_test.pdf` from `assets` to evaluate the application's multimodal capabilities.

---

### Option 2: Local Deployment (Requires >10GB VRAM)
If you possess a dedicated GPU and wish to run the modularized software architecture locally:
1. Clone this repository: `git clone https://github.com/zarafarrukh/FlashForward.git`
2. Navigate to the `FlashForward` directory.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the application: `python src/app.py`
5. Access the UI at `http://127.0.0.1:7860`

---

## 🎥 Project Demonstration
* **Video Presentation:** [Insert YouTube Link Here]
* **Slide Deck:** Located in the repository as `Flashforward_presentation.pdf`

<img src="assets/FlashForward_UI.png" alt="FlashForward UI Screenshot" width="70%">

---

## 🧠 Problem Formulation
Extracting structured pedagogical value from raw lecture audio is a highly complex task that traditional computing methods struggle to solve:
* **The Traditional Challenge:** Older speech-to-text approaches fail on noisy audio and jargon. Furthermore, traditional NLP (like TF-IDF) relies on rigid keyword parsing and completely lacks the semantic understanding required to evaluate a student's knowledge or answer contextual questions. Finally, standard study tools cannot bridge the gap between acoustic data and semantic text without losing temporal context.
* **The Neural Approach:** FlashForward solves this by utilizing a multimodal neural pipeline. It uses an encoder-decoder Transformer to extract text and acoustic timestamps. It then projects that text into a dense vector space using a Siamese BERT network, allowing the system to mathematically compute the semantic similarity of concepts (for RAG retrieval and student evaluation) before synthesizing educational artifacts using a quantized Causal Large Language Model.

---

## ⚙️ Neural Network Components & Theoretical Design

This application integrates three distinct pre-trained neural network architectures running simultaneously. **To prevent VRAM overflow on the 16GB T4 GPU, the LLM is loaded using 4-bit NormalFloat (nf4) quantization.**

### 1. Acoustic-to-Text: OpenAI Whisper (`base`)
* **Architecture:** Sequence-to-sequence Encoder-Decoder Transformer. 
* **Function:** Maps audio spectrograms to text tokens while calculating temporal alignment (timestamps) for cross-modal RAG.
* **Weights:** Pretrained by OpenAI on 680,000 hours of multilingual supervised data.

### 2. Semantic Embedding: Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Architecture:** A Siamese neural network utilizing a 6-layer MiniLM transformer. 
* **Function:** Maps sentences into a 384-dimensional dense vector space. 
* **Weights:** Pretrained on a 1B+ sentence corpus. No fine-tuning was required.

### 3. Generative Synthesis: Microsoft Phi-3 (`mini-4k-instruct`)
* **Architecture:** 3.8 Billion parameter dense decoder-only Transformer. 
* **Function:** Performs contextual reasoning and structured output generation (Flashcards, MCQs, Chat) based on retrieved vector context.
* **Weights:** Pretrained on heavily filtered web data and synthetic textbook data.

---

## 🏗️ End-to-End Application Pipeline & AI Integration

The software architecture deeply integrates frontend UI logic with backend tensor operations to create a pedagogical feedback loop.

**1. Data Extraction & Tensor Flow:**
The audio waveform is converted into a log-Mel spectrogram tensor. Whisper processes the tensor, outputting text strings and exact acoustic timestamps.

**2. Vector-Space Difficulty Scoring:**
Generated flashcards are evaluated by the AI itself. The Question and Answer are encoded into tensors by SBERT. The application calculates the **Cosine Similarity** between them. Mathematically distant concepts are automatically flagged as "Hard" in the UI and wired into our SuperMemo-2 JavaScript spaced-repetition algorithm.

**3. Cross-Modal RAG Chat (Acoustic-Semantic Grounding):**
Instead of stuffing the LLM context window, we utilize Retrieval-Augmented Generation. When a user asks a question, SBERT encodes the query into a vector, runs a Cosine Similarity search against the lecture matrix, and retrieves the top 3 sentences. Because we preserved Whisper's temporal metadata, the AI cites the exact acoustic timestamp (e.g., `[12:04 - 12:15]`) in its answer.

**4. The "Feynman" Evaluator (Reverse RAG):**
Instead of just feeding vectors *to* the LLM, the system uses vectors to evaluate the *user*. The student types an explanation of a concept. SBERT projects their text into vector space and calculates the Cosine Distance against the professor's lecture matrix. Based on the mathematical score, Phi-3 is prompted to either praise the student or correct their specific misunderstandings.

---

## 📚 References
* Radford, A., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. OpenAI.
* Abdin, M., et al. (2024). *Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone*. Microsoft.
* Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
* Wozniak, P.A. (1990). *SuperMemo 2 Algorithm. Proceedings of the International Conference on Cognitive Technology*.
