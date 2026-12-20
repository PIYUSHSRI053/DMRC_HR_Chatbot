# 🚇 DMRC HR Assistant

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge&logo=python">
  <img src="https://img.shields.io/badge/Streamlit-Web%20App-red?style=for-the-badge&logo=streamlit">
  <img src="https://img.shields.io/badge/Google-Gemini-blue?style=for-the-badge&logo=google">
  <img src="https://img.shields.io/badge/Groq-Fallback%20LLM-orange?style=for-the-badge">
  <img src="https://img.shields.io/badge/RAG-Hybrid%20Search-success?style=for-the-badge">
</p>

An AI assistant that answers questions about **Delhi Metro Rail Corporation (DMRC) HR policies**, using the official **HR Compendium 2025**. Every answer shows the chapter and page it came from, so employees can check the original rule.

Developed by **Piyush Srivastava** as a **Summer Internship Project at Delhi Metro Rail Corporation**.

### 🌐 Live app

**https://dmrchrchatbot-k6phu6we7tthg3wecjshoa.streamlit.app/**

---

## 📖 Overview

The chatbot uses **Retrieval-Augmented Generation (RAG)**. It doesn't let the AI answer from memory. It first finds the most relevant passages in the HR Compendium, then asks the language model to answer **using only those passages**.

- **Hybrid search:** meaning-based search (Sentence Transformers) is combined with keyword search (BM25).
- **Re-ranking:** a cross-encoder re-orders the top results so the best passages come first.
- **Reliable AI:** **Google Gemini** writes the answer. If Gemini fails or hits its limit, **Groq** answers automatically.
- **Cited sources:** each answer shows the chapter and page reference.

---

## 🌟 Features

| | |
|---|---|
| 🏠 **Landing page** | Introduction, feature overview, and one-click topics (Leave, Pay, TA/DA, Medical, HBA, LTC and 9 more) |
| 💬 **Chat page** | Chat bubbles, source chips with chapter and page, response time |
| ⚡ **Quick questions** | 25 ready-made questions in the sidebar |
| 🔍 **Hybrid retrieval** | 55% semantic + 45% BM25 keyword score, then cross-encoder re-ranking |
| 🛡️ **Automatic fallback** | Gemini first; Groq takes over if Gemini fails; manual excerpts if both fail |
| 📌 **Direct answers** | Fixed answers for facts such as the Managing Director and the compendium date |
| 🟢 **AI status** | Sidebar shows `Gemini: True/False` and `Groq: True/False` |
| 📱 **Responsive** | Works on desktop and mobile |

---

## 📚 Coverage

The assistant covers all 15 chapters of the HR Compendium 2025 (about 5,380 text chunks):

| Code | Chapter | Code | Chapter |
|---|---|---|---|
| Z | General Information & Foreword | H | Vehicle Advance Rules |
| A | General Conditions of Service | I | Multi-Purpose Advance Rules |
| B | Conduct, Discipline & Appeal | J | Recruitment Rules |
| C | Pay & Allowances | K | Housing Allotment Rules |
| D | TA/DA & Transportation | L | Staff Welfare Fund Rules |
| E | Medical Attendance | M | Post Retirement Contractual Engagement |
| F | Leave Rules | N | Leave Travel Concession |
| G | House Building Advance | | |

---

## 🛠️ Tech Stack

| Category | Technology |
|---|---|
| Language | Python |
| Web app | Streamlit |
| Embeddings | Sentence Transformers |
| Keyword search | BM25 (`rank_bm25`) |
| Re-ranking | Cross-encoder `ms-marco-MiniLM-L-6-v2` |
| Language models | Google Gemini 2.5 Flash, Groq (GPT-OSS 120B → Llama 3.3 70B → Llama 3.1 8B) |
| NLP | NLTK |
| Data | NumPy, scikit-learn, joblib |
| Model storage | Google Drive (downloaded with `gdown`) |
| Deployment | Streamlit Community Cloud |

---

## 🏗️ How It Works

```
                User question
                      │
                      ▼
        Direct answer match? ── yes ──► Fixed answer
                      │ no
                      ▼
   ┌──────────────────┴──────────────────┐
   ▼                                     ▼
Semantic search                    Keyword search
(Sentence Transformer)                 (BM25)
   └───────────── 55% / 45% ─────────────┘
                      │
                      ▼
      Top 16 passages → Cross-encoder re-rank → Top 4
                      │
                      ▼
          Google Gemini (answer from passages)
                      │ fails?
                      ▼
            Groq (automatic fallback)
                      │
                      ▼
      Answer + chapter and page source chips
```

1. The user asks a question on the chat page.
2. Fixed facts (like the MD's name) are answered directly.
3. The question is scored against every passage with both semantic and BM25 search.
4. The top 16 passages are re-ranked by a cross-encoder, and the best 4 are kept.
5. If the best match is strong enough, those passages are sent to the AI as context.
6. Gemini writes the answer. If it fails, Groq tries its models in order.
7. The answer is shown with its chapter and page references.

---

## 📂 Project Structure

```
DMRC_HR_Chatbot/
│
├── app.py                    # Streamlit app: landing page, chat page, retrieval, Gemini/Groq
├── requirements.txt          # Python dependencies
├── DMRC_HR_Chatbot_fast.ipynb  # Notebook used to process the manual and build the models
│
├── chatbot_data.pkl          # Text chunks, chapter labels, embeddings, BM25 index
├── chatbot_tfidf.pkl         # TF-IDF model
├── chatbot_w2v.pkl           # Word2Vec model
│   (chatbot_model.pkl)       # Sentence Transformer, downloaded from Google Drive at startup
│
├── .streamlit/
│   └── config.toml           # Theme: blue on warm white, light mode
│
├── assets/                   # Screenshots
└── .devcontainer/            # GitHub Codespaces setup
```

---

## ⚙️ Run Locally

**1. Clone the repository**

```bash
git clone https://github.com/PIYUSHSRI053/DMRC_HR_Chatbot.git
cd DMRC_HR_Chatbot
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Add your API keys**

Create a file named `.env` next to `app.py`:

```
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
```

Get keys from [Google AI Studio](https://aistudio.google.com/) and [GroqCloud](https://console.groq.com/).

**4. Start the app**

```bash
streamlit run app.py
```

On first start, `chatbot_model.pkl` is downloaded from Google Drive automatically.

---

## ☁️ Deploy on Streamlit Cloud

1. Push the repository to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create an app from the `main` branch with `app.py` as the main file.
3. Open **App settings → Secrets** and add:

```toml
GEMINI_API_KEY = "your_gemini_key"
GROQ_API_KEY   = "your_groq_key"
```

4. Save. The sidebar on the chat page should show `Gemini: True` and `Groq: True`.

### Optional settings

| Secret | Default | Purpose |
|---|---|---|
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model to use |
| `GROQ_MODEL` | *(none)* | Groq model to try before the built-in list |

> 🔒 **Never commit API keys to this repository.** Keep them in `.env` locally (already in `.gitignore`) or in Streamlit Secrets.

---

## 📸 Screenshots

### Landing page

<img width="100%" alt="DMRC HR Assistant landing page" src="assets/landing-page.png">

### Chat page

<img width="100%" alt="DMRC HR Assistant chat page" src="assets/chat-page.png">

---

## 📌 Example Questions

- Who is the Managing Director of DMRC?
- How many days of casual leave does an employee get?
- What is the maternity leave duration?
- Rules for earned leave encashment
- What is the House Building Advance limit?
- Interest rate on house building advance
- Medical attendance rules for retired employees
- Rules for travelling allowance on tour
- Leave Travel Concession entitlement
- Disciplinary action procedure

---

## 🧯 Troubleshooting

| Problem | Fix |
|---|---|
| `Gemini: False` or `Groq: False` in the sidebar | Add the missing key in Streamlit Secrets or `.env`, then reboot the app |
| "The AI service is unavailable right now" | Both Gemini and Groq failed. Check that the keys are valid and not over their limit |
| Error about CUDA / `torch.cuda.is_available()` | Already handled: the model is forced onto the CPU when loading |
| `Missing files` on startup | Make sure the Google Drive files are shared as *Anyone with the link → Viewer* |
| Old layout after an update | Wait 2–3 minutes for Streamlit to redeploy, then refresh the page |

---

## 📈 Future Improvements

- Hindi language support
- Voice input
- Saved chat history
- Employee login
- Upload newer versions of the HR manual
- Admin dashboard with popular questions

---

## 👨‍💻 Author

**Piyush Srivastava**
B.Tech Information Technology, Madan Mohan Malaviya University of Technology (MMMUT)

Summer Internship Project, Delhi Metro Rail Corporation

GitHub: [PIYUSHSRI053](https://github.com/PIYUSHSRI053)

---

⭐ If you find this project useful, please give it a star on GitHub.
