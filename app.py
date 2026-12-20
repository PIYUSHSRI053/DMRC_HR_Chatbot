import os, re, sys, time, types, joblib, traceback
from pathlib import Path

import numpy as np
import streamlit as st
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk
from dotenv import load_dotenv

# ── Load .env reliably, regardless of cwd ───────────────────────────────────
# Looks next to this file first, then walks up — fixes the "key is blank
# because streamlit was launched from a different folder" problem.
_ENV_PATH = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH if _ENV_PATH.exists() else None)
load_dotenv()  # fallback: also check cwd / default search

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)

# ── New Gemini SDK (old google-generativeai is EOL as of Nov 30 2025) ──────
try:
    from google import genai as genai_sdk
    from google.genai import types as genai_types
except ImportError:
    genai_sdk = None
    genai_types = None

try:
    from sentence_transformers import CrossEncoder
except ImportError:
    CrossEncoder = None

try:
    from rank_bm25 import BM25Okapi
    BM25_SHIM_ACTIVE = False
except ImportError:
    BM25_SHIM_ACTIVE = True
    class BM25Okapi:
        def __init__(self, corpus=None, tokenizer=None, k1=1.5, b=0.75, epsilon=0.25):
            self.corpus_size=0; self.avgdl=0.0; self.doc_freqs=[]; self.idf={}
            self.doc_len=[]; self.k1=k1; self.b=b
        def get_scores(self, query):
            if not self.corpus_size: return np.array([])
            score=np.zeros(self.corpus_size); dl=np.array(self.doc_len); avg=self.avgdl or 1.0
            for t in query:
                tf=np.array([(d.get(t) or 0) for d in self.doc_freqs])
                score+=(self.idf.get(t) or 0.0)*(tf*(self.k1+1)/(tf+self.k1*(1-self.b+self.b*dl/avg)))
            return score
    mod=types.ModuleType("rank_bm25"); mod.BM25Okapi=BM25Okapi; sys.modules["rank_bm25"]=mod

try:
    from groq import Groq
except ImportError:
    Groq = None

try:
    import gdown
except ImportError:
    gdown = None

# ── Config ────────────────────────────────────────────────────────────────────
def _get_secret(key, default=""):
    """
    Reads config from, in order:
      1. st.secrets (Streamlit Community Cloud's Secrets Manager — set this
         under App settings → Secrets as KEY = "value" in TOML format)
      2. os.environ (.env file, for local dev)
    This makes the same code work both locally and on Streamlit Cloud,
    where .env files are NOT deployed and do not exist on the server.
    """
    try:
        if key in st.secrets:
            return str(st.secrets[key]).strip()
    except Exception:
        pass  # st.secrets raises if no secrets.toml exists at all (local dev) — that's fine
    return os.getenv(key, default).strip()

GEMINI_KEY   = _get_secret("GEMINI_API_KEY", "")
# gemini-3.5-flash is the current fast model as of mid-2026. Override via
# Streamlit secrets / .env if you need a different tier.
GEMINI_MODEL = _get_secret("GEMINI_MODEL", "gemini-2.5-flash")

# Groq is the automatic backup when Gemini fails. Models are tried in order,
# best first; set GROQ_MODEL in secrets to put your own choice at the front.
GROQ_KEY    = _get_secret("GROQ_API_KEY", "")
GROQ_MODELS = [m for m in dict.fromkeys([
    _get_secret("GROQ_MODEL", ""),
    "openai/gpt-oss-120b",
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
]) if m]

# All 4 required files — chatbot_model.pkl downloaded from Drive if missing
REQUIRED = [
    "chatbot_model.pkl",
    "chatbot_tfidf.pkl",
    "chatbot_w2v.pkl",
    "chatbot_data.pkl",
]

# Google Drive file IDs — make each file public (Anyone with link → Viewer)
DRIVE_FILES = {
    "chatbot_model.pkl" : "17GettyBRuqyOOhnIykDztpfNdXr3zhp9",
    "chatbot_tfidf.pkl" : "1pOtcIAew-2NDMoGFb3wUTFcAQ1drtNYS",
    "chatbot_w2v.pkl"   : "1rtW9vgEKAVWDUYjTcaxxOwI89Exr5X8Y",
    "chatbot_data.pkl"  : "1ImK1-3uWekAZ_Km3tr2cIUeLzH9bk5_y",
}

STOP_WORDS = set(stopwords.words("english"))

CHAPTERS = {
    "Z":"General Information & Foreword", "A":"General Conditions of Service",
    "B":"Conduct & Discipline",           "C":"Pay & Allowances",
    "D":"TA/DA Rules",                    "E":"Medical Rules",
    "F":"Leave Rules",                    "G":"House Building Advance",
    "H":"Vehicle Advance",                "I":"Multi-Purpose Advance",
    "J":"Recruitment Rules",              "K":"Housing Allotment",
    "L":"Staff Welfare",                  "M":"Post Retirement",
    "N":"Leave Travel Concession",
}

DIRECT = [
    (["managing director","md name","who is md","current md","vikas kumar","md of dmrc"],
     "The Managing Director of DMRC is **Dr. Vikas Kumar**.\n_(Source: HR Compendium 2025, signed 4th August 2025, New Delhi)_"),
    (["compendium date","when published","published date"],
     "The HR Compendium 2025 was published on **4th August 2025**, signed by Dr. Vikas Kumar, MD, DMRC."),
]

QUESTIONS = [
    "Who is the Managing Director of DMRC?","How many days of casual leave does an employee get?",
    "What is the maternity leave duration?","Rules for earned leave encashment",
    "What is the House Building Advance limit?","Interest rate on house building advance",
    "Eligibility criteria for HBA","Medical attendance rules for retired employees",
    "What allowances are paid to employees?","Dearness Allowance calculation",
    "Rules for travelling allowance on tour","Daily allowance rates","Vehicle advance eligibility",
    "Multi purpose advance amount","Recruitment process in DMRC","Housing allotment rules",
    "Staff welfare fund usage","Post retirement contractual engagement",
    "Leave Travel Concession entitlement","LTC for home town","Conduct rules for employees",
    "Disciplinary action procedure","Appointment and confirmation rules",
    "Performance appraisal process","Hours of work and holidays",
]

# ── Helpers ───────────────────────────────────────────────────────────────────
def _download_from_drive(filename, file_id):
    """Download a file from Google Drive using gdown."""
    if gdown is None:
        st.error("gdown is not installed. Add `gdown` to requirements.txt and redeploy.")
        st.stop()
    url = f"https://drive.google.com/uc?id={file_id}"
    st.info(f"Downloading {filename} from Google Drive…")
    try:
        gdown.download(url, filename, quiet=False)
    except Exception as e:
        st.error(f"Download failed for {filename}: {e}")
        st.stop()
    if not os.path.exists(filename):
        st.error(f"Download completed but {filename} still not found.")
        st.stop()

def tokenize(text):
    try:    tokens = word_tokenize(text.lower())
    except: tokens = re.findall(r"[a-zA-Z]+", text.lower())
    return [t for t in tokens if t.isalpha()]

def build_context(results):
    out = []
    for i, (chunk, ch, score) in enumerate(results[:4], 1):
        page = ""
        m = re.search(rf'\b{re.escape(ch)}-(\d+)\b', str(chunk))
        if m: page = f"\nPage ref: {ch}-{m.group(1)}"
        out.append(f"Source {i}\nChapter: {ch} - {CHAPTERS.get(ch,'')} {page}"
                   f"\nSimilarity: {score:.2f}\nExcerpt: {' '.join(str(chunk).split())}")
    return "\n\n".join(out)

def _gemini_client():
    """Lazily build a genai client. Returns (client, error_message)."""
    if genai_sdk is None:
        return None, ("google-genai package is not installed. Run:\n"
                       "  pip install google-genai --break-system-packages")
    if not GEMINI_KEY:
        return None, ("GEMINI_API_KEY is empty.\n"
                       "• On Streamlit Cloud: set it under App settings → Secrets as "
                       'GEMINI_API_KEY = "your_key_here" (TOML format), then reboot the app.\n'
                       f"• Locally: checked {_ENV_PATH} (exists={_ENV_PATH.exists()}) "
                       "— make sure GEMINI_API_KEY=your_key_here is in that file with no quotes.")
    try:
        client = genai_sdk.Client(api_key=GEMINI_KEY)
        return client, None
    except Exception as e:
        return None, f"Failed to create Gemini client: {e}"

def _groq_client():
    """Lazily build a Groq client. Returns (client, error_message)."""
    if Groq is None:
        return None, "groq package is not installed (add `groq` to requirements.txt)."
    if not GROQ_KEY:
        return None, "GROQ_API_KEY is empty (set it in Streamlit Secrets or .env)."
    try:
        return Groq(api_key=GROQ_KEY), None
    except Exception as e:
        return None, f"Failed to create Groq client: {e}"

def _call_gemini(prompt):
    """Returns (text, error). text is '' when Gemini could not answer."""
    client, err = _gemini_client()
    if client is None:
        return "", err
    try:
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        ans = (getattr(response, "text", "") or "").strip()
        if ans:
            return ans, None
        finish_reason = None
        try:
            finish_reason = response.candidates[0].finish_reason
        except Exception:
            pass
        return "", f"Gemini returned an empty response (finish_reason={finish_reason})."
    except Exception as e:
        return "", f"Gemini error [{type(e).__name__}]: {e}"

def _call_groq(prompt):
    """Tries each Groq model in GROQ_MODELS, best first. Returns (text, error, model)."""
    client, err = _groq_client()
    if client is None:
        return "", err, None
    last_err = None
    for model in GROQ_MODELS:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            ans = (resp.choices[0].message.content or "").strip()
            if ans:
                return ans, None, model
            last_err = f"Groq ({model}) returned an empty response."
        except Exception as e:
            last_err = f"Groq error [{type(e).__name__}] on {model}: {e}"
    return "", last_err, None

def ask_gemini(query, results):
    """
    Returns (answer_text, error_text_or_None).
    Tries Gemini first; if it fails, Groq answers automatically.
    An error is only shown when both providers fail.
    """
    prompt = (
        f"You are the DMRC HR assistant. Answer using HR manual excerpts below.\n\n"
        f"Question:\n{query}\n\nHR manual excerpts:\n{build_context(results)}"
        if results else
        f"You are the DMRC HR assistant. Answer clearly.\n\nQuestion:\n{query}"
    )

    ans, gem_err = _call_gemini(prompt)
    if ans:
        st.session_state["last_provider"] = f"Gemini ({GEMINI_MODEL})"
        st.session_state["last_llm_errors"] = []
        return ans, None

    ans, groq_err, groq_model = _call_groq(prompt)
    st.session_state["last_llm_errors"] = [e for e in (gem_err, groq_err) if e]
    if ans:
        st.session_state["last_provider"] = f"Groq ({groq_model}) — Gemini fallback"
        return ans, None

    st.session_state["last_provider"] = "None (both failed)"
    err = "The AI service is unavailable right now, showing the closest manual excerpts instead."
    if results:
        fallback = "\n\n".join(f"**Chapter {ch}**: {c[:300]}..." for c, ch, _ in results[:2])
        return fallback, err
    if not GEMINI_KEY and not GROQ_KEY:
        return "No AI API key configured.", err
    return "Could not generate answer.", err

# ── Loaders ───────────────────────────────────────────────────────────────────
def _upgrade_st_modules(model):
    """
    chatbot_model.pkl was pickled with an older sentence-transformers. Newer
    versions added settings to some modules (e.g. Normalize.module_input_name)
    that an unpickled old object doesn't have. Fill any missing setting with
    the default the new version would use, so encode() works again.
    """
    import inspect
    try:
        mods = list(model.modules())
    except Exception:
        return
    for mod in mods:
        keys = getattr(type(mod), "config_keys", None) or []
        if not keys:
            continue
        try:
            params = inspect.signature(type(mod).__init__).parameters
        except (TypeError, ValueError):
            continue
        for key in keys:
            if key in mod.__dict__ or key not in params:
                continue
            default = params[key].default
            if default is inspect.Parameter.empty:
                continue
            if default is None and key.endswith("output_name"):
                default = getattr(mod, key.replace("output_name", "input_name"), None)
            try:
                setattr(mod, key, default)
            except Exception:
                pass

@st.cache_resource(show_spinner=False)
def load_data():
    for filename, file_id in DRIVE_FILES.items():
        if not os.path.exists(filename):
            _download_from_drive(filename, file_id)

    missing = [f for f in REQUIRED if not os.path.exists(f)]
    if missing:
        st.error(f"Missing files: {missing}\nPlace them next to app.py or add their Drive IDs to DRIVE_FILES.")
        st.stop()

    # The model was saved on a GPU; Streamlit Cloud is CPU-only. Force every
    # torch load path (including the one pickle uses inside joblib) onto the CPU.
    import io, torch, torch.serialization, torch.storage
    _orig     = torch.serialization.load
    _orig_lfb = getattr(torch.storage, "_load_from_bytes", None)
    def _cpu_load(*a, **kw):
        kw["map_location"] = "cpu"
        kw.setdefault("weights_only", False)
        return _orig(*a, **kw)
    torch.load = torch.serialization.load = _cpu_load
    def _cpu_load_from_bytes(b):
        # Newer torch calls _legacy_load directly here (not torch.load),
        # so map_location has to be passed at this level too.
        legacy = getattr(torch.serialization, "_legacy_load", None)
        if legacy is not None:
            import pickle
            return legacy(io.BytesIO(b), "cpu", pickle, encoding="utf-8")
        return _cpu_load(io.BytesIO(b))
    if _orig_lfb is not None:
        torch.storage._load_from_bytes = _cpu_load_from_bytes
    try:
        loaded = {
            "st":    joblib.load("chatbot_model.pkl"),
            "tfidf": joblib.load("chatbot_tfidf.pkl"),
            "w2v":   joblib.load("chatbot_w2v.pkl"),
            "data":  joblib.load("chatbot_data.pkl"),
        }
        try:
            loaded["st"].to("cpu")  # model may still remember the GPU it was saved on
        except Exception:
            pass
        _upgrade_st_modules(loaded["st"])
        return loaded
    except Exception as e:
        st.error(f"Load error: {e}")
        st.stop()
    finally:
        torch.load = torch.serialization.load = _orig
        if _orig_lfb is not None:
            torch.storage._load_from_bytes = _orig_lfb

@st.cache_resource(show_spinner=False)
def load_ce():
    if CrossEncoder is None: return None
    try:    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except: return None

# ── Retrieval ─────────────────────────────────────────────────────────────────
def _st_scores(query, m):
    embs  = m["data"]["st_embeddings"].astype(np.float32)
    qv    = m["st"].encode([query], convert_to_numpy=True, normalize_embeddings=True)
    norms = np.linalg.norm(embs, axis=1, keepdims=True); norms[norms==0] = 1
    return (qv @ (embs/norms).T)[0]

def _bm25_scores(query, m):
    bm25 = m["data"].get("bm25")
    if bm25 is None: return None
    toks = [t for t in tokenize(query) if t not in STOP_WORDS]
    if not toks: return np.zeros(len(m["data"]["all_chunks"]))
    s = bm25.get_scores(toks); mx = s.max() if s.max() > 0 else 1.0
    return s / mx

def search(query, m, k=4, ce=None):
    q = query.lower()
    for kws, ans in DIRECT:
        if any(kw in q for kw in kws): return ans, None, None, [], None

    chunks, meta = m["data"]["all_chunks"], m["data"]["chunk_meta"]
    st_s   = _st_scores(query, m)
    bm25_s = _bm25_scores(query, m)
    combined = 0.55*st_s + 0.45*bm25_s if bm25_s is not None else st_s
    pool     = np.argsort(combined)[::-1][:k*4]
    cands    = [(chunks[i], meta[i], float(combined[i])) for i in pool]

    if ce:
        try:
            sc    = ce.predict([(query, c[0]) for c in cands])
            cands = [x[0] for x in sorted(zip(cands, sc), key=lambda x: x[1], reverse=True)[:k]]
        except: cands = cands[:k]
    else: cands = cands[:k]

    score     = cands[0][2] if cands else 0
    threshold = float(m["data"].get("similarity_threshold", 0.15))
    use_pdf   = cands and score >= threshold
    answer, gemini_err = ask_gemini(query, cands if use_pdf else [])
    chaps     = list(dict.fromkeys(c[1] for c in cands))[:3] if use_pdf else None
    return answer, score, chaps, cands, gemini_err


# ── UI ────────────────────────────────────────────────────────────────────────
st.set_page_config(page_title="DMRC HR Assistant", page_icon="🚇", layout="centered")

FOOTER_TEXT = "Developed by <b>Piyush Srivastava</b> — Summer Internship Project, Delhi Metro Rail Corporation"

# Topic chips on the landing page → the question they ask
TOPICS = [
    ("Leave rules",            "How many days of casual leave does an employee get?"),
    ("Pay & allowances",       "What allowances are paid to employees?"),
    ("TA/DA",                  "Rules for travelling allowance on tour"),
    ("Medical",                "Medical attendance rules for retired employees"),
    ("House building advance", "What is the House Building Advance limit?"),
    ("LTC",                    "Leave Travel Concession entitlement"),
]
MORE_TOPICS = [
    ("Conduct rules",            "Conduct rules for employees"),
    ("Discipline",               "Disciplinary action procedure"),
    ("Recruitment",              "Recruitment process in DMRC"),
    ("Appointment",              "Appointment and confirmation rules"),
    ("Vehicle advance",          "Vehicle advance eligibility"),
    ("Multi-purpose advance",    "Multi purpose advance amount"),
    ("Housing allotment",        "Housing allotment rules"),
    ("Staff welfare",            "Staff welfare fund usage"),
    ("Post retirement",          "Post retirement contractual engagement"),
]

st.markdown("""
<style>
@import url("https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap");
:root{--hf:"Plus Jakarta Sans","Source Sans Pro",sans-serif;--p:#185FA5;--pd:#0C447C;--pl:#E6F1FB;--bg:#FFFDF8;--bg2:#F7F3EA;--tx:#1A1A1A;--tx2:#5E5E5E;--bd:#E8E1D2;}
[data-testid="stElementContainer"]:has(style){display:none!important;}
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stToolbarActions"], [data-testid="stMainMenu"], [data-testid="stAppDeployButton"]{display:none!important;}
[data-testid="stExpandSidebarButton"],[data-testid="stSidebarCollapsedControl"] button{visibility:visible!important;background:#fff;border:1px solid var(--bd);border-radius:10px;color:var(--pd);}
header[data-testid="stHeader"]{background:transparent;}
.stApp{background:var(--bg);color:var(--tx);}
[data-testid="stSidebar"]{background:var(--bg2);border-right:1px solid var(--bd);}
.block-container{padding-top:1.5rem;max-width:860px;}

/* landing */
.dm-nav{display:flex;align-items:center;justify-content:space-between;padding:4px 0 14px;border-bottom:1px solid var(--bd);margin-bottom:8px;}
.dm-brand{display:flex;align-items:center;gap:12px;font-family:var(--hf);font-weight:700;font-size:17px;color:var(--tx);letter-spacing:-0.01em;}
.dm-brand small{display:block;font-family:"Source Sans Pro",sans-serif;font-weight:400;font-size:13px;color:var(--tx2);letter-spacing:0;margin-top:-2px;}
.dm-logo{width:34px;height:34px;border-radius:10px;background:var(--p);color:#fff;display:flex;align-items:center;justify-content:center;flex:none;}
.dm-links a{color:var(--tx2)!important;text-decoration:none;font-family:var(--hf);font-weight:500;font-size:14px;margin-left:20px;padding:6px 2px;border-bottom:2px solid transparent;}
.dm-links a:hover{border-bottom-color:var(--p);}
.dm-links a:hover{color:var(--p)!important;}
.dm-hero{text-align:center;padding:44px 8px 18px;}
.dm-badge{display:inline-block;font-size:13px;background:var(--pl);color:var(--pd);padding:5px 12px;border-radius:999px;}
.dm-hero h1{font-family:var(--hf);letter-spacing:-0.02em;font-size:38px;line-height:1.2;font-weight:700;color:var(--tx);margin:18px auto 12px;max-width:640px;padding:0;}
.dm-hero p{font-size:17px;line-height:1.65;color:var(--tx2);max-width:540px;margin:0 auto;}
.dm-cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:30px 0 8px;}
.dm-card{background:var(--bg2);border:1px solid var(--bd);border-radius:12px;padding:16px 18px;}
.dm-card .ic{font-size:22px;color:var(--p);}
.dm-card .t{font-family:var(--hf);font-weight:700;font-size:15px;margin-top:6px;color:var(--tx);}
.dm-card .s{font-size:13.5px;color:var(--tx2);margin-top:2px;}
.dm-label{font-size:13px;color:var(--tx2);margin:26px 0 8px;}
.dm-about{background:var(--bg2);border:1px solid var(--bd);border-radius:12px;padding:16px 18px;font-size:14.5px;line-height:1.65;color:var(--tx2);margin-top:28px;}
.dm-footer{text-align:center;font-size:13px;color:var(--tx2);border-top:1px solid var(--bd);padding:16px 0 4px;margin-top:36px;}
.dm-footer-b{border-top:0;margin-top:0;padding:6px 0 2px;font-size:12.5px;}
.dm-footer b{color:var(--pd);font-weight:600;}
@media (max-width:640px){.dm-cards{grid-template-columns:1fr;}.dm-hero h1{font-size:28px;}.dm-nav{flex-wrap:wrap;row-gap:10px;}.dm-links{width:100%;display:flex;gap:22px;}.dm-links a{margin-left:0!important;font-size:15px!important;}.dm-chathead{padding-left:48px;min-height:44px;}}

/* buttons */
.stButton>button,[data-testid="stPopover"] button{border-radius:8px;border:1px solid #CFC8B8;background:#FFFFFF;color:var(--tx);}
.stButton>button:hover,[data-testid="stPopover"] button:hover{border-color:var(--p);color:var(--p);}
.stButton>button[kind="primary"]{background:var(--p);border-color:var(--p);color:#fff;}
.stButton>button[kind="primary"]:hover{background:var(--pd);border-color:var(--pd);color:#fff;}
.st-key-topics .stButton>button,.st-key-topics [data-testid="stPopover"] button{border-radius:999px;font-size:13px;padding:2px 14px;min-height:34px;border-color:var(--bd);}

/* chat */
.dm-chathead{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid var(--bd);padding:2px 0 12px;margin-bottom:10px;}
.dm-chathead .t{font-family:var(--hf);font-weight:700;font-size:18px;color:var(--tx);}
.dm-online{font-size:13px;color:#0F6E56;display:flex;align-items:center;gap:6px;}
.dm-online:before{content:"";width:8px;height:8px;border-radius:50%;background:#1D9E75;display:inline-block;}
.dm-empty{text-align:center;color:var(--tx2);padding:48px 10px 24px;font-size:15px;}
.dm-empty .big{font-size:22px;font-weight:600;color:var(--tx);margin-bottom:6px;}
[data-testid="stChatMessage"]{background:transparent;padding:4px 0;}
[data-testid="stChatMessage"]:has(.dm-u){flex-direction:row-reverse!important;justify-content:flex-start!important;}
[data-testid="stChatMessage"]:has(.dm-u) [data-testid="stChatMessageContent"]{background:var(--p);color:#fff;border-radius:16px 16px 4px 16px;padding:10px 14px;max-width:78%;width:fit-content;flex:0 1 auto!important;margin-left:auto!important;margin-right:0!important;}
[data-testid="stChatMessage"]:has(.dm-u) [data-testid="stChatMessageContent"] p{color:#fff;}
[data-testid="stChatMessage"]:not(:has(.dm-u)) [data-testid="stChatMessageContent"]{background:var(--bg2);border:1px solid var(--bd);border-radius:16px 16px 16px 4px;padding:12px 16px 18px;}
[data-testid="stChatMessage"] [data-testid^="stChatMessageAvatar"]{background:var(--pl)!important;color:var(--pd)!important;}
.dm-src{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-top:8px;font-size:12px;}
.dm-chip{background:var(--pl);color:var(--pd);padding:3px 10px;border-radius:999px;}
.dm-meta{color:var(--tx2);}
[data-testid="stChatInput"]{border-radius:12px;}
[data-testid="stBottom"]>div{background:var(--bg);}
.st-key-quick .stButton>button{border:none;background:transparent;text-align:left;justify-content:flex-start;padding:5px 8px;font-size:13.5px;min-height:0;}
.st-key-quick button div,.st-key-quick button p{text-align:left;justify-content:flex-start;width:100%;}
.st-key-quick .stButton>button:hover{background:var(--pl);color:var(--pd);}
.dm-u{display:none;}
[data-testid="stElementContainer"]:has(.dm-u){display:none;}
.dm-side-brand{display:flex;align-items:center;gap:10px;font-family:var(--hf);font-weight:700;font-size:16px;margin-bottom:6px;color:var(--tx);}
.dm-side-label{font-size:13px;color:var(--tx2);margin:14px 0 4px;}
</style>
""", unsafe_allow_html=True)

for _k, _v in (("page", "home"), ("history", []), ("pending", None)):
    if _k not in st.session_state:
        st.session_state[_k] = _v

def go_chat(question=None):
    st.session_state.page = "chat"
    if question:
        st.session_state.pending = question

def go_home():
    st.session_state.page = "home"

def footer():
    st.markdown(f'<div class="dm-footer">{FOOTER_TEXT}</div>', unsafe_allow_html=True)

def source_html(meta):
    if not meta:
        return ""
    parts = [f'<span class="dm-chip">📖 {c}</span>' for c in meta.get("labels", [])]
    if meta.get("note"):
        parts.append(f'<span class="dm-meta">{meta["note"]}</span>')
    if meta.get("elapsed") is not None:
        parts.append(f'<span class="dm-meta">{meta["elapsed"]}s</span>')
    return f'<div class="dm-src">{"".join(parts)}</div>'

# ── Landing page ──────────────────────────────────────────────────────────────
def landing_page():
    # Landing page uses the full screen width and ends right at the footer.
    st.markdown("""<style>
.block-container,[data-testid="stMainBlockContainer"]{max-width:100%!important;padding:0.75rem 5vw 0!important;}
header[data-testid="stHeader"]{display:none!important;}
.dm-hero h1 a,.dm-hero [data-testid="stHeaderActionElements"]{display:none!important;}
[data-testid="stMain"],.stMain,section.main{padding-bottom:0!important;}
.dm-nav{padding:6px 0 16px;}
.dm-nav{padding:6px 0 16px;}
.dm-brand{font-size:24px;}
.dm-logo{width:48px;height:48px;border-radius:13px;}
.dm-logo svg{width:26px;height:26px;}
.dm-links a{font-size:17px;margin-left:36px;}
.dm-hero{padding:4.5vh 8px 4vh;}
.dm-badge{font-size:14px;padding:6px 14px;}
.dm-hero h1{max-width:1000px;font-size:clamp(34px,4vw,60px);line-height:1.1;}
.dm-hero p{max-width:760px;font-size:clamp(17px,1.4vw,21px);}
.dm-cards{gap:20px;margin-top:4.5vh;}
.dm-card{padding:22px 24px;}
.dm-card .ic{font-size:26px;}
.dm-card .t{font-size:17px;}
.dm-card .s{font-size:15px;}
.dm-label{font-size:14px;margin-top:4vh;}
.st-key-topics .stButton>button,.st-key-topics [data-testid="stPopover"] button{font-size:15px;padding:4px 18px;min-height:40px;}
.dm-about{font-size:16px;padding:20px 24px;}
.stButton>button{min-height:50px;}
.stButton>button p{font-size:17px;}
.st-key-topics .stButton>button{min-height:40px;}
.st-key-topics .stButton>button p,.st-key-topics [data-testid="stPopover"] button p{font-size:15px;}
.dm-footer{margin-bottom:0;padding-bottom:20px;margin-top:5vh;}
@media (max-width:640px){.block-container,[data-testid="stMainBlockContainer"]{padding:1rem 1rem 0!important;}.dm-hero{padding:40px 4px 20px;}}
</style>""", unsafe_allow_html=True)
    st.markdown("""
<div class="dm-nav">
  <div class="dm-brand"><span class="dm-logo"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="3" width="14" height="14" rx="3"/><path d="M5 11h14"/><path d="M9 21l-2-4"/><path d="M15 21l2-4"/><circle cx="9" cy="14" r="0.6" fill="currentColor"/><circle cx="15" cy="14" r="0.6" fill="currentColor"/></svg></span><span>DMRC HR Assistant<small>Delhi Metro Rail Corporation</small></span></div>
  <div class="dm-links"><a href="#features">Features</a><a href="#topics">Topics</a><a href="#about">About</a></div>
</div>
<div class="dm-hero">
  <span class="dm-badge">Based on HR Compendium 2025</span>
  <h1>Your HR questions, answered from the official manual</h1>
  <p>Leave, pay, TA/DA, advances, medical rules and more, with the chapter and page for every answer.</p>
</div>
""", unsafe_allow_html=True)

    _, c1, c2, _ = st.columns([1.6, 1, 1, 1.6])
    c1.button("Start chatting  →", type="primary", use_container_width=True,
              on_click=go_chat, key="start")
    c2.button("See sample questions", use_container_width=True,
              on_click=go_chat, key="samples")

    st.markdown("""
<div id="features" class="dm-cards">
  <div class="dm-card"><div class="ic">🔍</div><div class="t">Smart search</div><div class="s">Meaning + keyword search</div></div>
  <div class="dm-card"><div class="ic">📖</div><div class="t">Cited sources</div><div class="s">Chapter and page shown</div></div>
  <div class="dm-card"><div class="ic">🛡️</div><div class="t">Always available</div><div class="s">Auto backup AI</div></div>
</div>
<div id="topics" class="dm-label">Browse by topic</div>
""", unsafe_allow_html=True)

    with st.container(key="topics", horizontal=True):
        for label, q in TOPICS:
            st.button(label, key=f"tp_{label}", on_click=go_chat, args=(q,))
        with st.popover(f"+{len(MORE_TOPICS)} more"):
            for label, q in MORE_TOPICS:
                st.button(label, key=f"tpm_{label}", on_click=go_chat, args=(q,),
                          use_container_width=True)

    st.markdown("""
<div id="about" class="dm-about">
  <b style="color:#1A1A1A">About</b><br>
  This assistant searches the DMRC HR Compendium 2025 and answers in plain language.
  Every answer shows the chapter and page it came from, so you can always check the original rule.
</div>
""", unsafe_allow_html=True)
    footer()

# ── Chat page ─────────────────────────────────────────────────────────────────
def chat_page():
    models = load_data()
    ce     = load_ce()
    if models is None:
        st.error("Missing .pkl files. Place all 4 next to app.py and restart."); st.stop()

    with st.sidebar:
        st.markdown('<div class="dm-side-brand"><span class="dm-logo" style="width:32px;height:32px;border-radius:9px"><svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="5" y="3" width="14" height="14" rx="3"/><path d="M5 11h14"/><path d="M9 21l-2-4"/><path d="M15 21l2-4"/><circle cx="9" cy="14" r="0.6" fill="currentColor"/><circle cx="15" cy="14" r="0.6" fill="currentColor"/></svg></span>DMRC HR</div>', unsafe_allow_html=True)
        if st.button("＋  New chat", use_container_width=True):
            st.session_state.history = []; st.rerun()
        st.markdown('<div class="dm-side-label">Quick questions</div>', unsafe_allow_html=True)
        with st.container(key="quick"):
            for q in QUESTIONS:
                if st.button(q, key=f"sq_{q}", use_container_width=True):
                    st.session_state["pending"] = q
        st.markdown("---")
        st.button("⌂  Back to home", use_container_width=True, on_click=go_home)
        if BM25_SHIM_ACTIVE:
            st.caption("ℹ️ BM25 shim active (rank_bm25 not installed)")

        # Diagnostics — same checks as before, now covering Gemini and Groq.
        with st.expander("🔧 AI diagnostics"):
            try:
                in_secrets = "GEMINI_API_KEY" in st.secrets
            except Exception:
                in_secrets = False
            st.write("**Gemini key in st.secrets:**", in_secrets)
            st.write("**.env exists:**", _ENV_PATH.exists())
            st.write("**Gemini key loaded:**", "Yes" if GEMINI_KEY else "❌ No / empty")
            st.write("**Gemini model:**", GEMINI_MODEL)
            st.write("**google-genai installed:**", genai_sdk is not None)
            st.write("**Groq key loaded:**", "Yes" if GROQ_KEY else "❌ No / empty")
            st.write("**Groq models (in order):**", ", ".join(GROQ_MODELS))
            st.write("**groq installed:**", Groq is not None)
            st.write("**Last answer from:**", st.session_state.get("last_provider", "—"))
            for e in st.session_state.get("last_llm_errors", []):
                st.caption(e)
            if st.button("Run test call"):
                g_ans, g_err = _call_gemini("Say OK")
                st.success(f"Gemini: {g_ans!r}") if g_ans else st.error(f"Gemini: {g_err}")
                q_ans, q_err, q_model = _call_groq("Say OK")
                st.success(f"Groq ({q_model}): {q_ans!r}") if q_ans else st.error(f"Groq: {q_err}")

    st.markdown('<div class="dm-chathead"><span class="t">HR Assistant</span>'
                '<span class="dm-online">Online</span></div>', unsafe_allow_html=True)

    if not st.session_state.history and not st.session_state.pending:
        st.markdown('<div class="dm-empty"><div class="big">How can I help today?</div>'
                    'Ask about leave, pay, advances, medical rules and more,<br>'
                    'or pick a quick question from the sidebar.</div>', unsafe_allow_html=True)

    # History entries are (role, msg, error_or_None, meta_or_None).
    for entry in st.session_state.history:
        role, msg = entry[0], entry[1]
        err  = entry[2] if len(entry) > 2 else None
        meta = entry[3] if len(entry) > 3 else None
        with st.chat_message(role, avatar=":material/train:" if role == "assistant" else ":material/person:"):
            if role == "user":
                st.markdown('<span class="dm-u"></span>', unsafe_allow_html=True)
            st.markdown(msg)
            if err:
                st.warning(err)
            if meta:
                st.markdown(source_html(meta), unsafe_allow_html=True)

    query = st.chat_input("Ask about leave, pay, advances…")

    # Footer pinned below the chat box (falls back to the page bottom if the
    # bottom container isn't available in this Streamlit version).
    _bottom = getattr(st, "_bottom", None)
    if _bottom is not None:
        with _bottom:
            st.markdown(f'<div class="dm-footer dm-footer-b">{FOOTER_TEXT}</div>', unsafe_allow_html=True)

    if st.session_state.pending and not query:
        query = st.session_state.pending
        st.session_state.pending = None

    if query:
        st.session_state.pending = None
        with st.chat_message("user", avatar=":material/person:"):
            st.markdown('<span class="dm-u"></span>', unsafe_allow_html=True)
            st.markdown(query)
        with st.chat_message("assistant", avatar=":material/train:"):
            with st.spinner("Searching HR Compendium..."):
                t0 = time.time()
                answer, score, chaps, cands, gemini_err = search(query, models, k=4, ce=ce)
                elapsed = round(time.time()-t0, 2)
            st.markdown(answer)
            if gemini_err:
                st.warning(gemini_err)
            meta = {"labels": [], "elapsed": elapsed}
            if chaps:
                for c in chaps:
                    page_ref = ""
                    for chunk, ch2, _ in cands:
                        if ch2 == c:
                            pm = re.search(rf'\b{re.escape(c)}-(\d+)\b', str(chunk))
                            if pm: page_ref = f" · Page {c}-{pm.group(1)}"; break
                    meta["labels"].append(f"Ch {c} · {CHAPTERS.get(c,'')}{page_ref}")
            elif score is None:
                meta["labels"].append("HR Compendium 2025 — Foreword"); meta["elapsed"] = None
            else:
                meta["note"] = "💬 General knowledge"
            st.markdown(source_html(meta), unsafe_allow_html=True)
        st.session_state.history.append(("user", query, None, None))
        st.session_state.history.append(("assistant", answer, gemini_err, meta))
        st.rerun()

    if _bottom is None:
        footer()

if st.session_state.page == "chat":
    chat_page()
else:
    landing_page()
