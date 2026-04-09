# ⚡ FlashForward: End-to-End Lecture-to-Study-Guide AI
Upload lecture audio or PDF notes → get instant study flashcards and multiple-choice quizzes. Powered by Whisper, SBERT, and Phi-3.

## 🚀 Setup Instructions & Running the Application

Due to the VRAM requirements of the Phi-3 LLM and OpenAI Whisper, the recommended way to evaluate this application is via Google Colab. 

### Option 1: One-Click Colab Deployment (Recommended)
Click the badge below to open the complete, runnable notebook directly in Google Colab. 

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1XauQ79AAmNsZWe4Hs6xDwG5GDXyy81Fn?usp=sharing)

**Colab Instructions:**
1. Click the badge above.
2. In Colab, go to **Runtime > Change runtime type** and ensure the Hardware Accelerator is set to **T4 GPU**.
3. Go to **Runtime > Run all**.
4. Scroll to the bottom of the notebook and click the public Gradio URL (e.g., `https://xxxx.gradio.live`) to open the web interface.

**Need a file to test with?** Download `audio_test.m4a` from the `assets` folder in this repository to test the audio transcription pipeline!

---

### Option 2: Local Deployment (Requires >10GB VRAM)
If you possess a dedicated GPU and wish to run the modularized software architecture locally:
1. Clone this repository: `git clone https://github.com/YOUR_USERNAME/FlashForward.git`
2. Navigate to the `FlashForward` directory.
3. Install dependencies: `pip install -r requirements.txt`
4. Run the application: `python src/app.py`
5. Access the UI at `http://127.0.0.1:7860`

---

## 🎥 Project Demonstration
* **Video Presentation:** [Insert YouTube Link Here]
* **Slide Deck:** Located in the repository as `presentation.pdf`

![FlashForward UI Screenshot](assets/screenshot1.png) *(Note: Create an `assets` folder and place a screenshot of your Gradio app here)*

---

## 🧠 Problem Formulation
Extracting structured pedagogical value (like flashcards and quizzes) from raw lecture audio is a highly complex task that traditional computing methods struggle to solve:
* **The Traditional Challenge:** Older speech-to-text approaches (like Hidden Markov Models) fail to accurately transcribe noisy lecture environments or handle varied speaker accents. Furthermore, traditional NLP relies on rigid rule-based parsing, which completely lacks the semantic understanding required to distinguish between passing remarks and core academic concepts. 
* **The Neural Approach:** FlashForward solves this by utilizing a multi-stage Transformer-based neural pipeline. It uses an encoder-decoder architecture to extract text from noisy audio, and a large language model (LLM) utilizing self-attention mechanisms to "understand" the text contextually, enabling the zero-shot generation of accurate, formatting-compliant study materials.

---

## ⚙️ Neural Network Components

This application integrates three distinct pre-trained neural network architectures:

### 1. Audio Transcription: OpenAI Whisper (`base`)
* **Architecture:** Sequence-to-sequence Encoder-Decoder Transformer. 
* **Training Data:** Pre-trained on 680,000 hours of labeled, multilingual, and multitask supervised data collected from the web.
* **Implementation:** The model processes log-Mel spectrograms extracted from the audio file and autoregressively generates text transcripts.

### 2. Generative Extraction: Microsoft Phi-3 (`mini-4k-instruct`)
* **Architecture:** Decoder-only Transformer LLM (3.8 Billion parameters). Chosen specifically for its high reasoning capabilities within an embedded/limited resource environment (fitting inside a 16GB VRAM Colab instance).
* **Training Data:** Pre-trained on a "Data Optimal" mix of heavily filtered, high-quality web data and synthetically generated textbook data.
* **Implementation:** We utilize the pre-trained weights without fine-tuning. Instead, we use strict zero-shot system prompting to enforce the generation of flashcards and MCQs. 

### 3. Concept Clustering: Sentence-Transformers (`all-MiniLM-L6-v2`)
* **Architecture:** BERT-based model designed to derive semantically meaningful sentence embeddings.
* **Implementation:** Maps the generated text into a high-dimensional vector space where k-means clustering is applied to isolate unique key concepts.

---

## 🏗️ End-to-End Application Pipeline

The software architecture is modularized into three main components (`app.py`, `transcription.py`, `generation.py`) to separate the UI interface from the neural computation logic. 

**Data & Tensor Flow:**
1. **Input Interface (Gradio):** The user uploads a `.m4a` / `.mp4` file or a PDF document via the web UI.
2. **Audio to Tensor Encoding:** The audio waveform is converted into a log-Mel spectrogram tensor. 
3. **Transcription:** The Whisper encoder processes the spectrogram tensor, passing the hidden states to the decoder, which outputs a plain-text string transcript.
4. **Text to Tensor Encoding:** The transcript (along with combined PDF text if provided) is wrapped in an instruction prompt and tokenized into `input_ids` (PyTorch tensors) and an `attention_mask`.
5. **LLM Generation:** The tokenized tensors are processed by Phi-3's self-attention layers on the GPU. The predicted logits are decoded back into raw text representing the flashcards and quizzes.
6. **Output Interface:** Gradio receives the strings and renders them in distinct Markdown-supported UI tabs.

---

## 📚 References
* Radford, A., et al. (2022). *Robust Speech Recognition via Large-Scale Weak Supervision*. OpenAI.
* Abdin, M., et al. (2024). *Phi-3 Technical Report: A Highly Capable Language Model Locally on Your Phone*. Microsoft.
* Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*.
