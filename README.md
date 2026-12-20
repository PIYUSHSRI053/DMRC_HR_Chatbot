# 🚇 DMRC HR Chatbot

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-red?style=for-the-badge&logo=streamlit">
  <img src="https://img.shields.io/badge/Google-Gemini%20API-blue?style=for-the-badge&logo=google">
  <img src="https://img.shields.io/badge/RAG-Retrieval%20Augmented%20Generation-success?style=for-the-badge">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge">
</p>

## 📖 Overview

The **DMRC HR Chatbot** is an AI-powered HR Assistant developed during my **AI/ML Internship at Delhi Metro Rail Corporation (DMRC)**.

The chatbot utilizes **Retrieval-Augmented Generation (RAG)** to retrieve relevant information from the DMRC HR Manual and combines it with the **Google Gemini API** to generate accurate, context-aware responses.

Instead of relying solely on an LLM, the system first performs **semantic search** over HR documents using vector embeddings, ensuring responses remain grounded in official DMRC HR policies.

---

## 🌟 Features

- 🤖 AI-powered HR Assistant
- 📄 Answers HR policy-related queries
- 🔍 Semantic Search using Vector Embeddings
- ⚡ Retrieval-Augmented Generation (RAG)
- 🧠 Google Gemini API Integration
- 📚 Accurate responses based on HR documents
- 💬 Conversational chat interface
- 🖥️ Interactive Streamlit UI
- 📌 One-click Sample Questions
- 🚀 Fast and lightweight deployment

---

## 🛠️ Tech Stack

| Category | Technologies |
|-----------|--------------|
| Language | Python |
| Frontend | Streamlit |
| LLM | Google Gemini API |
| RAG | Retrieval-Augmented Generation |
| Embeddings | Sentence Transformers |
| Vector Database | FAISS |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| NLP | Sentence Transformers |
| Deployment | Streamlit Cloud |

---

# 🏗️ System Architecture

```
              User Query
                  │
                  ▼
          Streamlit Interface
                  │
                  ▼
        Sentence Transformer
                  │
                  ▼
      Semantic Search (FAISS)
                  │
                  ▼
     Relevant HR Manual Chunks
                  │
                  ▼
     Google Gemini API (LLM)
                  │
                  ▼
        Context-aware Response
                  │
                  ▼
               User
```

---

# 🚀 Live Demo

### 🌐 Try the chatbot here

https://dmrchrchatbot-k6phu6we7tthg3wecjshoa.streamlit.app/

---

# 📸 Screenshots

## Home Page

<img width="100%" alt="DMRC HR Bot" src="assets/Home.png">

```
assets/home.png
```

## Chat Interface

<img width="100%" alt="DMRC HR Bot" src="assets/Chat.png">

```
assets/chat.png
```

---

# 📂 Project Structure

```
DMRC_HR_Chatbot/
│
├── app.py
├── chatbot.py
├── requirements.txt
├── README.md
│
├── data/
│     ├── HR_Manual.pdf
│     └── documents/
│
├── embeddings/
│
├── utils/
│
├── assets/
│     ├── home.png
│     └── chat.png
│
└── models/
```

---

# ⚙️ Installation

Clone Repository

```bash
git clone https://github.com/PIYUSHSRI053/DMRC_HR_Chatbot.git
```

Move inside project

```bash
cd DMRC_HR_Chatbot
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Streamlit

```bash
streamlit run app.py
```

---

# 💡 How it Works

### Step 1

User enters an HR-related question.

↓

### Step 2

Sentence Transformers convert the query into embeddings.

↓

### Step 3

FAISS performs semantic similarity search.

↓

### Step 4

Relevant HR Manual chunks are retrieved.

↓

### Step 5

Retrieved context is sent to Google Gemini.

↓

### Step 6

Gemini generates an accurate, context-aware response.

↓

### Step 7

The chatbot displays the answer.

---

# 📌 Example Questions

- Who is the Managing Director of DMRC?
- What is the maternity leave duration?
- Eligibility criteria for HBA?
- Interest rate on House Building Advance?
- Rules for earned leave encashment
- Medical attendance rules
- Casual leave policy
- Employee allowances
- Pay and benefits
- Leave policy

---

# 🎯 Project Highlights

✔ Developed during **AI/ML Internship at DMRC**

✔ Built using **Retrieval-Augmented Generation (RAG)**

✔ Semantic Search with **Sentence Transformers + FAISS**

✔ Integrated **Google Gemini API**

✔ Interactive Streamlit Web Application

✔ HR Policy Question Answering System

✔ Context-aware AI Responses

---

# 📈 Future Improvements

- Voice Assistant
- Multi-language Support
- Authentication System
- Chat History
- PDF Upload Support
- Admin Dashboard
- Employee Login
- OCR Support
- Fine-tuned LLM

---

# 👨‍💻 Author

## Piyush Srivastava

**B.Tech Information Technology**

Madan Mohan Malaviya University of Technology (MMMUT)

### Connect with me

**GitHub**

https://github.com/PIYUSHSRI053



---

# ⭐ If you like this project

Please consider giving it a **Star ⭐** on GitHub.

---

## 🔑 API keys

The app uses **Google Gemini** first and automatically falls back to **Groq** if Gemini fails.
Add both keys to **Streamlit Cloud → App settings → Secrets** (or to a local `.env` file):

```toml
GEMINI_API_KEY = "your_gemini_key"
GROQ_API_KEY   = "your_groq_key"
```

Never commit API keys to this repository. Use the **🔧 AI diagnostics** panel in the chat sidebar to check that both keys work.
