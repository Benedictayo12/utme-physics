import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai import types
from google.genai.errors import APIError
from pydantic import BaseModel
from pypdf import PdfReader
import fitz  # PyMuPDF for auto-cropping PDF diagrams
import time, glob, json, random, os, re, base64
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

class Question(BaseModel):
    year: int = 0
    source_type: str = "Past UTME"
    question_text: str
    page_reference: str
    pdf_page: int = 0
    diagram_box: list[int] = []
    diagram_b64: str = ""
    option_a: str
    option_b: str
    option_c: str
    option_d: str
    correct_letter: str
    explanation: str

class Quiz(BaseModel):
    questions: list[Question]

st.set_page_config(page_title="UTME Physics CBT", layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
    #MainMenu, header, footer {visibility: hidden;}
    .block-container {padding-top: 0.8rem; padding-bottom: 5.5rem; max-width: 680px;}
    [data-testid="stStatusWidget"], .viewerBadge_container__1QSob, [class*="viewerBadge"] {display: none !important;}
    .stApp, [data-testid="stAppViewContainer"] {background-color: #f4f6f9 !important;}
    .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp span, .stApp label, .stApp div {
        color: #0f172a;
    }
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important;
        gap: 6px !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] {
        min-width: 0 !important;
        flex: 1 1 0 !important;
    }
    div[data-testid="stRadio"] > div {
        display: flex !important;
        flex-direction: column !important;
        width: 100% !important;
        gap: 8px !important;
    }
    div[data-testid="stRadio"] label {
        background-color: #ffffff !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 6px !important;
        padding: 10px 14px !important;
        min-height: 40px !important;
        width: 100% !important;
        box-sizing: border-box !important;
        display: flex !important;
        align-items: center !important;
    }
    div[data-testid="stRadio"] label p {
        color: #0f172a !important;
        font-size: 14px !important;
        margin: 0 !important;
    }
    div.stButton > button, div.stDownloadButton > button {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 6px !important;
        padding: 4px 8px !important;
        min-height: 36px !important;
        height: auto !important;
        font-size: 13px !important;
        font-weight: 600 !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: #28a745 !important;
        border-color: #28a745 !important;
        color: #ffffff !important;
    }
    div.stButton > button[kind="primary"] p {
        color: #ffffff !important;
    }
    .q-text {
        font-size: 15px;
        font-weight: 500;
        color: #0f172a !important;
        margin-top: 6px;
        margin-bottom: 10px;
        line-height: 1.45;
    }
    .badge-mode {
        background-color: #fee2e2;
        color: #dc2626 !important;
        padding: 3px 10px;
        border-radius: 12px;
        font-size: 12px;
        font-weight: 600;
        display: inline-block;
    }
    .year-tag {
        background-color: #e2e8f0;
        color: #334155 !important;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        margin-left: 6px;
    }
    .ai-tag {
        background-color: #fef3c7;
        color: #92400e !important;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 11px;
        font-weight: 700;
        margin-left: 6px;
    }
</style>
""", unsafe_allow_html=True)

# --- ACCESS PIN GATE ---
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    st.markdown("### 🔒 UTME Physics CBT — Restricted Access")
    st.caption("Enter the tutor access PIN to open the practice portal.")
    pin_input = st.text_input("Access PIN", type="password", placeholder="Enter passcode")
    if st.button("Unlock Portal", type="primary", use_container_width=True):
        expected_pin = st.secrets.get("APP_PASSCODE", "2027UTME")
        if pin_input == expected_pin:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect PIN. Please check with your tutor.")
    st.stop()

api_key = st.secrets["GEMINI_API_KEY"]
client = genai.Client(api_key=api_key, http_options={"timeout": 60000})

HISTORY_FILE = "physics_exam_history.json"
RECOVERY_FILE = "physics_active_sessions.json"
PHYSICS_SUBKEYWORDS = {
    "measurements": ["vernier", "micrometer", "screw gauge", "dimension", "fundamental", "derived", "unit", "accuracy"],
    "scalars": ["vector", "resultant", "magnitude", "direction", "equilibrant", "resolution", "component", "inclined", "parallelogram"],
    "vectors": ["scalar", "resultant", "magnitude", "direction", "equilibrant", "resolution", "component", "inclined", "parallelogram"],
    "motion": ["velocity", "acceleration", "displacement", "projectile", "centripetal", "angular", "uniform", "newton", "momentum", "impulse"],
    "gravitational": ["gravity", "escape velocity", "kepler", "satellite", "orbit", "weight", "gravitational field"],
    "equilibrium": ["moment", "torque", "couple", "centre of gravity", "stability", "lami", "triangle of forces"],
    "work": ["energy", "power", "kinetic", "potential", "conservation", "efficiency", "joule", "watt"],
    "friction": ["limiting", "coefficient", "static", "dynamic", "viscosity", "terminal velocity", "lubrication"],
    "machines": ["mechanical advantage", "velocity ratio", "efficiency", "lever", "pulley", "inclined plane", "screw jack", "wheel and axle"],
    "elasticity": ["hooke", "young", "modulus", "stress", "strain", "elastic limit", "extension", "spring constant"],
    "pressure": ["barometer", "manometer", "pascal", "hydraulic", "atmosphere", "depth", "density"],
    "liquids": ["archimedes", "upthrust", "flotation", "hydrometer", "relative density", "buoyancy"],
    "temperature": ["thermometer", "celsius", "kelvin", "fixed point", "thermocouple", "clinical", "pyrometer"],
    "expansion": ["linear expansivity", "area", "cubical", "bimetallic", "anomalous"],
    "gas": ["boyle", "charles", "pressure law", "ideal gas", "kelvin", "isothermal", "adiabatic"],
    "heat": ["specific heat capacity", "latent heat", "calorimeter", "fusion", "vaporization", "joule"],
    "vapours": ["saturated", "unsaturated", "humidity", "dew point", "boiling point", "evaporation", "hygrometer"],
    "kinetic": ["brownian", "diffusion", "osmosis", "surface tension", "capillarity", "cohesion", "adhesion"],
    "transfer": ["conduction", "convection", "radiation", "thermos", "land and sea breeze", "greenhouse"],
    "waves": ["frequency", "wavelength", "amplitude", "period", "transverse", "longitudinal", "refraction", "diffraction", "interference", "polarization"],
    "sound": ["echo", "reverberation", "pitch", "loudness", "quality", "overtone", "resonance", "sonometer", "beats", "doppler"],
    "light": ["pinhole", "eclipse", "shadow", "rectilinear", "luminous"],
    "reflection": ["mirror", "concave", "convex", "focal length", "radius of curvature", "magnification", "virtual", "real image"],
    "refraction": ["snell", "refractive index", "critical angle", "total internal reflection", "prism", "lens", "apparent depth", "dispersion"],
    "optical": ["microscope", "telescope", "camera", "projector", "eye", "myopia", "hypermetropia", "astigmatism"],
    "electrostatics": ["coulomb", "charge", "electroscope", "electric field", "potential", "induction", "lightning"],
    "capacitors": ["capacitance", "farad", "dielectric", "series", "parallel", "energy stored"],
    "cells": ["emf", "internal resistance", "primary", "secondary", "accumulator", "leclanche", "daniell"],
    "current": ["ohm", "resistance", "resistivity", "wheatstone", "potentiometer", "ammeter", "voltmeter", "shunt", "multiplier"],
    "electrical": ["kilowatt", "fuse", "heating effect", "joule", "tariff"],
    "magnets": ["magnetic field", "flux", "dip", "declination", "compass", "ferromagnetic", "solenoid"],
    "conductor": ["fleming", "galvanometer", "motor", "lorentz", "torque"],
    "induction": ["faraday", "lenz", "transformer", "eddy current", "generator", "dynamo", "inductance"],
    "circuits": ["impedance", "reactance", "rms", "resonance", "inductor", "capacitor", "power factor"],
    "conduction": ["electrolysis", "faraday", "cathode ray", "thermionic", "discharge tube"],
    "modern": ["radioactivity", "half-life", "alpha", "beta", "gamma", "photoelectric", "bohr", "photon", "fission", "fusion", "x-ray"],
    "electronics": ["semiconductor", "diode", "transistor", "rectifier", "doping", "n-type", "p-type", "zener"]
}

def load_json_file(path, default_val):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default_val
    return default_val

def save_json_file(path, data):
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass

def save_active_progress():
    if "quiz" not in st.session_state or st.session_state.get("submitted", False):
        return
    student = st.session_state.get("student", "").strip()
    if not student:
        return
    elapsed = int(time.time() - st.session_state.start_time)
    remaining = max(10, st.session_state.duration - elapsed)
    sessions = load_json_file(RECOVERY_FILE, {})
    sessions[student.lower()] = {
        "student": student,
        "topics": st.session_state.get("chosen_topics", "Physics"),
        "saved_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "remaining_secs": remaining,
        "current_q": st.session_state.get("current_q", 0),
        "answers": {str(k): v for k, v in st.session_state.get("answers", {}).items()},
        "questions": [q.model_dump() for q in st.session_state.quiz.questions],
    }
    save_json_file(RECOVERY_FILE, sessions)

def clear_active_progress(student_name):
    sessions = load_json_file(RECOVERY_FILE, {})
    key = student_name.strip().lower()
    if key in sessions:
        del sessions[key]
        save_json_file(RECOVERY_FILE, sessions)

@st.cache_resource(ttl=86400, show_spinner=False)
def get_full_physics_pdf():
    pdf_files = glob.glob("*.pdf")
    if not pdf_files:
        st.error("No PDF file found in the GitHub repository!")
        st.stop()
    local_path = pdf_files[0]

    doc = fitz.open(local_path)
    total_pages = len(doc)
    pages_text = []
    for i, page in enumerate(doc):
        txt = page.get_text("text").strip()
        if txt:
            pages_text.append((i + 1, txt))

    return pages_text, total_pages, local_path

def _select_relevant_pages(pages_text: list[tuple[int, str]], selected_str: str, max_chars: int = 75000, prefer_older: bool = False) -> str:
    stop_words = {"and", "the", "of", "in", "for", "with", "on", "to", "a", "an", "its", "at", "through"}
    base_words = [
        w for w in re.findall(r"[a-z]{3,}", selected_str.lower())
        if w not in stop_words
    ]
    keywords = set(base_words)
    for bw in base_words:
        if bw in PHYSICS_SUBKEYWORDS:
            keywords.update(PHYSICS_SUBKEYWORDS[bw])

    recent_years = tuple(str(y) for y in range(2026, 2014, -1))
    older_years = tuple(str(y) for y in range(2014, 1977, -1))

    scored = []
    for page_num, txt in pages_text:
        low = txt.lower()
        kw_score = sum(low.count(kw) for kw in keywords)
        has_recent = any(y in txt for y in recent_years)
        has_older = any(y in txt for y in older_years)

        if prefer_older:
            year_boost = 600 if (has_older and not has_recent) else (100 if has_recent else 0)
        else:
            year_boost = 600 if has_recent else (150 if has_older else 0)

        recency_order = page_num * 0.2 if not prefer_older else (len(pages_text) - page_num) * 0.2
        total_score = (kw_score * 8) + year_boost + recency_order
        scored.append((total_score, page_num, txt))

    scored.sort(key=lambda x: x[0], reverse=True)

    chunks = []
    total_len = 0
    for score, page_num, txt in scored:
        block = f"\n--- [PDF PAGE {page_num}] ---\n{txt}"
        if total_len + len(block) > max_chars:
            break
        chunks.append(block)
        total_len += len(block)
    return "".join(chunks)

def extract_page_diagram_fast(local_pdf_path: str, pdf_page: int, question_text: str) -> str:
    if not local_pdf_path or pdf_page < 1:
        return ""
    try:
        doc = fitz.open(local_pdf_path)
        if pdf_page > len(doc):
            return ""
        page = doc[pdf_page - 1]
        candidates = []
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            rects = page.get_image_rects(xref)
            for r in rects:
                if r.width >= 60 and r.height >= 60:
                    candidates.append((r.y0, r))
        if candidates:
            q_snippet = question_text[:35].strip()
            text_hits = page.search_for(q_snippet) if q_snippet else []
            if text_hits:
                q_y = text_hits[0].y0
                best_rect = min(candidates, key=lambda item: abs(item[0] - q_y))[1]
            else:
                best_rect = candidates[0][1]
            pad = 8
            clip = fitz.Rect(
                max(0, best_rect.x0 - pad),
                max(0, best_rect.y0 - pad),
                min(page.rect.width, best_rect.x1 + pad),
                min(page.rect.height, best_rect.y1 + pad),
            )
            pix = page.get_pixmap(clip=clip, dpi=150)
            return base64.b64encode(pix.tobytes("png")).decode("utf-8")
        return ""
    except Exception:
        return ""
def _clean_text_key(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()

def _is_duplicate(new_q: Question, existing_qs: list[Question]) -> bool:
    new_key = _clean_text_key(new_q.question_text)
    new_words = set(new_key.split())
    for old_q in existing_qs:
        old_key = _clean_text_key(old_q.question_text)
        if new_key[:85] == old_key[:85]:
            return True
        old_words = set(old_key.split())
        if new_words and old_words:
            overlap = len(new_words & old_words) / max(len(new_words), len(old_words))
            if overlap >= 0.80:
                return True
    return False

def _call_gemini_safe(contents, models_to_try):
    last_error = None
    for model_name in models_to_try:
        try:
            cfg_kwargs = {
                "response_mime_type": "application/json",
                "response_schema": Quiz,
            }
            if "lite" not in model_name:
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            return client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        except APIError as e:
            last_error = e
            if e.code in (400, 404, 429, 500, 502, 503, 504):
                time.sleep(1)
                continue
            raise e
        except Exception as e:
            last_error = e
            time.sleep(1)
            continue
    raise RuntimeError(f"AI models temporarily busy ({last_error}). Please try again.")

@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_cached_physics_questions(_pages_text, local_pdf_path: str, selected_str: str, num_q: int, total_pages: int) -> list[dict]:
    models_to_try = ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

    def _run_batch(batch_target: int, prefer_older: bool) -> list[Question]:
        relevant_text = _select_relevant_pages(_pages_text, selected_str, max_chars=75000, prefer_older=prefer_older)
        era_instruction = (
            "Extract past UTME questions from ALL older years (2014 all the way down to 1978) available in the text below. "
            if prefer_older
            else "Extract past UTME questions strictly prioritizing newest years first (2026 down to 2015), then 2014 down to 2005. "
        )
        prompt = (
            f"You are given extracted pages from a {total_pages}-page past UTME Physics PDF. "
            f"Extract {batch_target} distinct authentic past UTME questions on: {selected_str}. "
            f"{era_instruction}"
            "Do NOT invent AI practice questions if authentic past questions exist in the PDF text below. "
            "STRICT JAMB UTME 2027 SYLLABUS SCOPE: Only include questions matching current JAMB UTME Physics syllabus objectives (exclude outdated topics like coefficient of restitution). "
            "For PDF questions, record the 4-digit exam year in 'year' (0 if unstated) and set source_type to 'Past UTME'. "
            "DIAGRAM RULE: ONLY if the question text explicitly refers to a circuit, ray diagram, graph, or drawing (e.g., 'Use the diagram...', 'In the circuit above...', 'From the graph...'), set 'pdf_page' to the [PDF PAGE X] integer and 'page_reference' to 'Page X'. For ALL normal text-only questions, you MUST set pdf_page=0 and page_reference=''. Always set diagram_box=[]. "
            "Clean up mathematical equations, powers of 10, Greek symbols, and SI units. "
            "Provide option_a, option_b, option_c, option_d WITHOUT prefix letters ('A.', 'B.', etc.). "
            "Set correct_letter strictly to UPPERCASE 'A', 'B', 'C', or 'D', and give a short 1-sentence solution.\n\n"
            f"PDF CONTENT:\n{relevant_text}"
        )
        resp = _call_gemini_safe([prompt], models_to_try)
        return Quiz.model_validate_json(resp.text).questions

    if num_q <= 25:
        raw_batch = _run_batch(min(num_q + 5, 30), prefer_older=False)
    else:
        half_target = (num_q // 2) + 5
        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_run_batch, half_target, False)
            f2 = pool.submit(_run_batch, half_target, True)
            raw_batch = f1.result() + f2.result()

    all_questions = []
    diagram_triggers = ("diagram", "figure", "circuit", "graph", "ray", "above", "below", "shown", "illustration")
    for q in raw_batch:
        q.correct_letter = q.correct_letter.strip().upper()[:1]
        q.source_type = "Past UTME"
        if q.correct_letter in ("A", "B", "C", "D") and not _is_duplicate(q, all_questions):
            needs_visual = any(w in q.question_text.lower() for w in diagram_triggers)
            if q.pdf_page > 0 and needs_visual:
                q.diagram_b64 = extract_page_diagram_fast(local_pdf_path, q.pdf_page, q.question_text)
            else:
                q.pdf_page = 0
                q.page_reference = ""
            all_questions.append(q)

    shortfall = num_q - len(all_questions)
    if shortfall > 0:
        snippets = " | ".join([q.question_text[:45] for q in all_questions[-35:]])
        fill_prompt = (
            f"Create {shortfall + 2} original, self-contained JAMB UTME 2027 syllabus Physics MCQs on: {selected_str}. "
            f"Do NOT repeat: {snippets}. Set year=2027, source_type='UTME-Style Practice', pdf_page=0, diagram_box=[], page_reference=''. "
            "No prefix letters on options. Set correct_letter to 'A', 'B', 'C', or 'D' and give a short 1-sentence solution."
        )
        fill_resp = _call_gemini_safe([fill_prompt], models_to_try)
        for q in Quiz.model_validate_json(fill_resp.text).questions:
            q.correct_letter = q.correct_letter.strip().upper()[:1]
            q.source_type = "UTME-Style Practice"
            q.year = 2027
            q.pdf_page = 0
            q.page_reference = ""
            if q.correct_letter in ("A", "B", "C", "D") and not _is_duplicate(q, all_questions):
                all_questions.append(q)

    past_qs = sorted([q for q in all_questions if q.source_type == "Past UTME"], key=lambda x: x.year, reverse=True)
    style_qs = [q for q in all_questions if q.source_type != "Past UTME"]
    final_qs = (past_qs + style_qs)[:num_q]
    return [q.model_dump() for q in final_qs]

def generate_quiz_with_fallback(pages_text, local_pdf_path, selected_str, num_q, total_pages):
    raw_list = _fetch_cached_physics_questions(pages_text, local_pdf_path, selected_str, num_q, total_pages)
    qs = [Question.model_validate(item) for item in raw_list]
    return Quiz(questions=qs)

def render_calculator():
    calc_html = """
    <div style="background:#ffffff; border:1px solid #cbd5e1; border-radius:8px; padding:10px; font-family:sans-serif;">
      <input id="cdisp" type="text" readonly style="width:100%; box-sizing:border-box; height:36px; font-size:18px; text-align:right; padding:4px 8px; margin-bottom:8px; border:1px solid #cbd5e1; border-radius:4px; background:#f8fafc; color:#0f172a;">
      <div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:5px;">
        <button onclick="clr()" style="padding:8px; background:#fee2e2; color:#b91c1c; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">C</button>
        <button onclick="bksp()" style="padding:8px; background:#f1f5f9; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">DEL</button>
        <button onclick="ins('√')" style="padding:8px; background:#dbeafe; color:#1e40af; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">√</button>
        <button onclick="ins('/')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">÷</button>
        <button onclick="ins('7')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">7</button>
        <button onclick="ins('8')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">8</button>
        <button onclick="ins('9')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">9</button>
        <button onclick="ins('*')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">×</button>
        <button onclick="ins('4')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">4</button>
        <button onclick="ins('5')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">5</button>
        <button onclick="ins('6')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">6</button>
        <button onclick="ins('-')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">-</button>
        <button onclick="ins('1')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">1</button>
        <button onclick="ins('2')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">2</button>
        <button onclick="ins('3')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">3</button>
        <button onclick="ins('+')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">+</button>
        <button onclick="ins('0')" style="grid-column:span 2; padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">0</button>
        <button onclick="ins('.')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">.</button>
        <button onclick="eq()" style="padding:8px; background:#28a745; color:white; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">=</button>
      </div>
    </div>
    <script>
      const d = document.getElementById('cdisp');
      function ins(v) { if(d.value === 'Error') d.value = ''; d.value += v; }
      function clr() { d.value = ''; }
      function bksp() { d.value = d.value.slice(0, -1); }
      function eq() {
        try {
          let expr = d.value.replace(/(\\d)√/g, '$1*√').replace(/√(\\d+(?:\\.\\d+)?)/g, 'Math.sqrt($1)');
          const res = Number(Function('"use strict";return (' + expr + ')')());
          if (isNaN(res) || !isFinite(res)) { d.value = 'Error'; return; }
          d.value = Number(res.toFixed(6));
        } catch(e) { d.value = 'Error'; }
      }
    </script>
    """
    components.html(calc_html, height=235)

def inject_ui_enhancements(active_num, answered_nums):
    js = f"""
    <script>
    const doc = window.parent.document;
    const activeNum = "{active_num}";
    const answeredSet = new Set({answered_nums});

    function styleGridButtons() {{
        const btns = doc.querySelectorAll('div.stButton > button');
        btns.forEach(btn => {{
            const txt = btn.innerText.trim();
            if (/^\\d+$/.test(txt)) {{
                const p = btn.querySelector('p');
                if (txt === activeNum) {{
                    btn.style.setProperty('background-color', '#ffffff', 'important');
                    btn.style.setProperty('border', '2px solid #334155', 'important');
                    if (p) {{
                        p.style.setProperty('background-color', '#334155', 'important');
                        p.style.setProperty('color', '#ffffff', 'important');
                        p.style.setProperty('border-radius', '50%', 'important');
                        p.style.setProperty('padding', '2px 7px', 'important');
                    }}
                }} else if (answeredSet.has(txt)) {{
                    btn.style.setProperty('background-color', '#28a745', 'important');
                    btn.style.setProperty('border', '1px solid #28a745', 'important');
                    if (p) {{
                        p.style.setProperty('background-color', 'transparent', 'important');
                        p.style.setProperty('color', '#ffffff', 'important');
                        p.style.setProperty('border-radius', '0', 'important');
                        p.style.setProperty('padding', '0', 'important');
                    }}
                }} else {{
                    btn.style.setProperty('background-color', '#ffffff', 'important');
                    btn.style.setProperty('border', '1px solid #cbd5e1', 'important');
                    if (p) {{
                        p.style.setProperty('background-color', 'transparent', 'important');
                        p.style.setProperty('color', '#0f172a', 'important');
                        p.style.setProperty('border-radius', '0', 'important');
                        p.style.setProperty('padding', '0', 'important');
                    }}
                }}
            }}
        }});
    }}
    styleGridButtons();
    setInterval(styleGridButtons, 150);

    if (!doc._utmeKeyBoundV5) {{
        doc._utmeKeyBoundV5 = true;
        doc.addEventListener('keydown', function(e) {{
            const tag = e.target.tagName.toLowerCase();
            if (tag === 'input' || tag === 'textarea') return;
            const k = e.key.toLowerCase();
            if (k === 'a' || k === 'b' || k === 'c' || k === 'd' || k === 'n' || k === 'p' || k === 's') {{
                e.preventDefault();
                e.stopImmediatePropagation();
                if (k === 'a' || k === 'b' || k === 'c' || k === 'd') {{
                    const targetPrefix = k.toUpperCase() + ')';
                    const labels = Array.from(doc.querySelectorAll('div[data-testid="stRadio"] label'));
                    const match = labels.find(l => l.innerText.trim().startsWith(targetPrefix));
                    if (match) match.click();
                }} else if (k === 'n') {{
                    const btns = Array.from(doc.querySelectorAll('button'));
                    const nextBtn = btns.find(b => b.innerText.includes('Next'));
                    if (nextBtn) nextBtn.click();
                }} else if (k === 'p') {{
                    const btns = Array.from(doc.querySelectorAll('button'));
                    const prevBtn = btns.find(b => b.innerText.includes('Previous'));
                    if (prevBtn) prevBtn.click();
                }} else if (k === 's') {{
                    const btns = Array.from(doc.querySelectorAll('button'));
                    const subBtn = btns.find(b => b.innerText.trim() === 'Submit');
                    if (subBtn) subBtn.click();
                }}
            }}
        }}, true);
    }}
    </script>
    """
    components.html(js, height=0)

@st.fragment(run_every=1)
def show_timer():
    if "start_time" in st.session_state and not st.session_state.submitted:
        elapsed = int(time.time() - st.session_state.start_time)
        remaining = max(0, st.session_state.duration - elapsed)
        hrs, rem = divmod(remaining, 3600)
        mins, secs = divmod(rem, 60)
        color = "#dc2626" if remaining <= 60 else "#0f172a"
        st.markdown(
            f"<div style='text-align:right; font-size:24px; font-weight:800; color:{color}; font-family:monospace;'>"
            f"{hrs:02d}:{mins:02d}:{secs:02d}</div>",
            unsafe_allow_html=True
        )
        if remaining == 0:
            st.session_state.submitted = True
            st.rerun()
if "quiz" not in st.session_state:
    st.markdown("### UTME Physics Practice Setup")
    student_name = st.text_input("Candidate Name", placeholder="Enter your full name")

    # Auto-Resume check if this student disconnected earlier
    if student_name.strip():
        saved_sessions = load_json_file(RECOVERY_FILE, {})
        rec = saved_sessions.get(student_name.strip().lower())
        if rec:
            st.warning(
                f"Unfinished exam found for **{rec['student']}** ({rec['topics']}) "
                f"— saved at {rec['saved_at']} with {len(rec['answers'])}/{len(rec['questions'])} answered."
            )
            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button("Resume Unfinished Exam", type="primary", use_container_width=True):
                    st.session_state.quiz = Quiz.model_validate({"questions": rec["questions"]})
                    st.session_state.start_time = time.time()
                    st.session_state.duration = int(rec["remaining_secs"])
                    st.session_state.submitted = False
                    st.session_state.student = rec["student"]
                    st.session_state.chosen_topics = rec["topics"]
                    st.session_state.current_q = int(rec.get("current_q", 0))
                    st.session_state.answers = {int(k): v for k, v in rec.get("answers", {}).items()}
                    st.rerun()
            with rc2:
                if st.button("Discard Saved Progress", use_container_width=True):
                    clear_active_progress(student_name)
                    st.rerun()

    tab_new, tab_saved, tab_history = st.tabs([
        "Generate New Exam",
        "Retake Saved Exam (.json)",
        "Exam History"
    ])

    with tab_new:
        topics = st.multiselect(
            "Select Physics Syllabus Topic(s)",
            [
                "1. Measurements and Units",
                "2. Scalars and Vectors",
                "3. Motion (Linear, Projectile & Circular)",
                "4. Gravitational Field",
                "5. Equilibrium of Forces",
                "6. Work, Energy and Power",
                "7. Friction",
                "8. Simple Machines",
                "9. Elasticity (Hooke's Law & Young's Modulus)",
                "10. Pressure (Atmospheric & Fluid Pressure)",
                "11. Liquids At Rest (Archimedes' Principle & Flotation)",
                "12. Temperature and Its Measurement",
                "13. Thermal Expansion",
                "14. Gas Laws",
                "15. Quantity of Heat (Specific & Latent Heat)",
                "16. Change of State",
                "17. Vapours",
                "18. Structure of Matter and Kinetic Theory",
                "19. Heat Transfer",
                "20. Waves (Properties & Wave Equation)",
                "21. Propagation of Sound Waves",
                "22. Characteristics of Sound Waves",
                "23. Light Energy (Sources & Propagation)",
                "24. Reflection of Light at Plane and Curved Surfaces",
                "25. Refraction of Light Through Plane and Curved Surfaces",
                "26. Optical Instruments",
                "27. Dispersion of Light and Colours",
                "28. Electrostatics",
                "29. Capacitors",
                "30. Electric Cells",
                "31. Current Electricity",
                "32. Electrical Energy and Power",
                "33. Magnets and Magnetic Fields",
                "34. Force on a Current-Carrying Conductor in a Magnetic Field",
                "35. Electromagnetic Induction",
                "36. Simple A.C. Circuits",
                "37. Conduction of Electricity Through Liquids and Gases",
                "38. Elementary Modern Physics (Radioactivity & Quantum)",
                "39. Introductory Electronics (Semiconductors & Diodes)"
            ],
            default=["1. Measurements and Units"]
        )
        c1, c2 = st.columns(2)
        with c1:
            num_q = st.number_input("Number of Questions", min_value=5, max_value=100, value=30, step=5)
        with c2:
            manual_mins = st.number_input("Time (Minutes)", min_value=1, max_value=180, value=25)

        if st.button("Prepare Exam", type="primary", use_container_width=True):
            if not student_name or not topics:
                st.warning("Please enter your name and select at least one topic.")
            else:
                selected_str = ", ".join(topics)
                with st.spinner(f"Preparing {num_q} Physics questions..."):
                    try:
                        pages_text, total_pages, local_path = get_full_physics_pdf()
                        quiz_obj = generate_quiz_with_fallback(
                            pages_text, local_path, selected_str, num_q, total_pages
                        )
                        actual_count = len(quiz_obj.questions)
                        if actual_count == 0:
                            st.error("No questions matched that topic. Please try another topic.")
                        else:
                            st.session_state.quiz = quiz_obj
                            st.session_state.start_time = time.time()
                            st.session_state.duration = int(manual_mins * 60)
                            st.session_state.submitted = False
                            st.session_state.student = student_name.strip()
                            st.session_state.chosen_topics = selected_str
                            st.session_state.current_q = 0
                            st.session_state.answers = {}
                            save_active_progress()
                            st.rerun()
                    except APIError as e:
                        st.error(f"Google API Error ({e.code}): {e.message}")
                    except Exception as e:
                        st.error(f"Could not prepare exam: {e}")
    with tab_saved:
        uploaded_pack = st.file_uploader("Upload a saved Exam Pack (.json)", type=["json"])
        if uploaded_pack is not None:
            try:
                raw_data = json.load(uploaded_pack)
                saved_topics = raw_data.get("topics", "Saved Exam Pack")
                for item in raw_data.get("questions", []):
                    if "correct_letter" in item:
                        item["correct_letter"] = str(item["correct_letter"]).strip().upper()[:1]
                loaded_quiz = Quiz.model_validate({"questions": raw_data["questions"]})
                q_count = len(loaded_quiz.questions)
                st.success(f"Loaded **{q_count} questions** — *{saved_topics}*")

                sc1, sc2 = st.columns(2)
                with sc1:
                    saved_mins = st.number_input(
                        "Time (Minutes)",
                        min_value=1,
                        max_value=180,
                        value=max(1, round(q_count * 0.85)),
                        key="saved_mins_input"
                    )
                with sc2:
                    shuffle_qs = st.checkbox("Shuffle question order", value=False)

                if st.button("Start Saved Exam", type="primary", use_container_width=True):
                    if not student_name:
                        st.warning("Please enter your Candidate Name above first.")
                    else:
                        qs_to_run = list(loaded_quiz.questions)
                        if shuffle_qs:
                            random.shuffle(qs_to_run)
                        st.session_state.quiz = Quiz(questions=qs_to_run)
                        st.session_state.start_time = time.time()
                        st.session_state.duration = int(saved_mins * 60)
                        st.session_state.submitted = False
                        st.session_state.student = student_name.strip()
                        st.session_state.chosen_topics = saved_topics
                        st.session_state.current_q = 0
                        st.session_state.answers = {}
                        save_active_progress()
                        st.rerun()
            except Exception as e:
                st.error(f"Invalid exam file: {e}")

    with tab_history:
        history_records = load_json_file(HISTORY_FILE, [])
        if not history_records:
            st.info("No completed exams recorded yet. Finished exams appear here automatically.")
        else:
            all_names = sorted(list({r.get("student", "Unknown") for r in history_records}))
            selected_student = st.selectbox("Filter by Student", ["All Students"] + all_names)
            filtered = (
                history_records
                if selected_student == "All Students"
                else [r for r in history_records if r.get("student") == selected_student]
            )

            if "admin_unlocked" not in st.session_state:
                st.session_state.admin_unlocked = False

            with st.expander("🔐 Admin Controls (Delete History)"):
                if not st.session_state.admin_unlocked:
                    admin_pin = st.text_input("Enter Admin PIN to enable Delete", type="password", key="admin_pin_box")
                    if st.button("Unlock Admin Delete", key="unlock_admin_btn"):
                        if admin_pin == st.secrets.get("ADMIN_PASSCODE", "ADMIN2027"):
                            st.session_state.admin_unlocked = True
                            st.rerun()
                        else:
                            st.error("Invalid Admin PIN.")
                else:
                    st.success("Admin Delete Mode Active")
                    if st.button("Lock Admin Mode", key="lock_admin_btn"):
                        st.session_state.admin_unlocked = False
                        st.rerun()

            st.caption(f"Showing {len(filtered)} completed exam(s) — newest first")
            for idx_rev, rec in enumerate(reversed(filtered)):
                orig_index = history_records.index(rec)
                st.markdown(
                    f"""
                    <div style="background:#ffffff; border:1px solid #cbd5e1; border-left:4px solid #28a745; border-radius:8px; padding:10px 14px; margin-bottom:4px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <b style="font-size:15px; color:#0f172a;">{rec.get('student', 'Student')}</b>
                            <span style="font-size:12px; color:#64748b;">{rec.get('date', '')}</span>
                        </div>
                        <div style="font-size:13px; color:#334155; margin:4px 0;">{rec.get('topics', '')}</div>
                        <div style="font-size:13px; font-weight:700; color:#166534;">
                            Score: {rec.get('score')}/{rec.get('total_q')} ({rec.get('pct')}%) &nbsp;|&nbsp; UTME: {rec.get('utme_score')}/100
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                has_qs = bool(rec.get("questions"))
                if st.session_state.admin_unlocked:
                    hc1, hc2, hc3 = st.columns([2, 2, 1])
                else:
                    hc1, hc2 = st.columns([1, 1])
                    hc3 = None

                with hc1:
                    if has_qs:
                        pack_str = json.dumps({
                            "subject": rec.get("subject", "Physics"),
                            "topics": rec.get("topics", "Physics"),
                            "date": rec.get("date", "")[:10],
                            "questions": rec["questions"],
                        }, indent=2)
                        st.download_button(
                            label="Download (.json)",
                            data=pack_str,
                            file_name=f"UTME_Physics_{rec.get('student', 'Exam')}_{idx_rev + 1}.json",
                            mime="application/json",
                            key=f"dl_hist_{idx_rev}",
                            use_container_width=True,
                        )
                with hc2:
                    if has_qs and st.button("Retake Now", key=f"retake_hist_{idx_rev}", use_container_width=True):
                        if not student_name.strip():
                            st.warning("Enter your Candidate Name above first.")
                        else:
                            st.session_state.quiz = Quiz.model_validate({"questions": rec["questions"]})
                            st.session_state.start_time = time.time()
                            st.session_state.duration = int(max(1, round(len(rec["questions"]) * 0.85)) * 60)
                            st.session_state.submitted = False
                            st.session_state.student = student_name.strip()
                            st.session_state.chosen_topics = rec.get("topics", "Physics")
                            st.session_state.current_q = 0
                            st.session_state.answers = {}
                            save_active_progress()
                            st.rerun()
                if hc3 is not None:
                    with hc3:
                        if st.button("Delete", key=f"del_hist_{idx_rev}", use_container_width=True):
                            history_records.pop(orig_index)
                            save_json_file(HISTORY_FILE, history_records)
                            st.rerun()
                st.write("")

            st.download_button(
                label="Download Full History Backup (.json)",
                data=json.dumps(history_records, indent=2),
                file_name=f"UTME_Physics_History_{datetime.now().strftime('%Y-%m-%d')}.json",
                mime="application/json",
                use_container_width=True,
            )
elif not st.session_state.submitted:
    questions = st.session_state.quiz.questions
    total_q = len(questions)
    idx = st.session_state.current_q
    q = questions[idx]
    answered_count = len(st.session_state.answers)
    pct_done = int((answered_count / total_q) * 100)

    answered_list = [str(k + 1) for k in st.session_state.answers.keys()]
    inject_ui_enhancements(idx + 1, answered_list)

    h1, h2 = st.columns([2, 1])
    with h1:
        st.markdown(f"<span style='font-size:11px; color:#64748b; font-weight:700;'>EXAM</span><br><span style='font-size:20px; font-weight:800; color:#0f172a;'>Practise — {st.session_state.student}</span>", unsafe_allow_html=True)
    with h2:
        show_timer()

    st.markdown(f"<div class='badge-mode'>● Exam Mode</div> &nbsp; <b>Physics</b> ({answered_count} of {total_q}) {pct_done}%", unsafe_allow_html=True)
    st.progress(answered_count / total_q)

    top_btn1, top_btn2 = st.columns([1, 1])
    with top_btn1:
        if st.button("Submit", type="primary", use_container_width=True):
            st.session_state.submitted = True
            st.rerun()
    with top_btn2:
        show_calc = st.toggle("Calculator", value=False)

    if show_calc:
        render_calculator()

    if q.source_type == "UTME-Style Practice":
        source_badge = "<span class='ai-tag'>UTME-Style Practice</span>"
    elif q.year > 0:
        source_badge = f"<span class='year-tag'>UTME {q.year}</span>"
    else:
        source_badge = ""

    st.markdown(f"**Question {idx + 1} of {total_q}** {source_badge}", unsafe_allow_html=True)
    st.markdown(f"<div class='q-text'>{q.question_text}</div>", unsafe_allow_html=True)

    # Render auto-cropped diagram if extracted from the PDF
    if q.diagram_b64:
        st.image(base64.b64decode(q.diagram_b64), caption=q.page_reference or "Exam Diagram", use_container_width=True)
    elif q.page_reference:
        st.caption(f"Diagram Reference: {q.page_reference}")

    opts_map = {
        "A": f"A)   {q.option_a}",
        "B": f"B)   {q.option_b}",
        "C": f"C)   {q.option_c}",
        "D": f"D)   {q.option_d}",
    }
    saved_letter = st.session_state.answers.get(idx)
    default_index = ["A", "B", "C", "D"].index(saved_letter) if saved_letter in ["A", "B", "C", "D"] else None

    chosen_display = st.radio(
        "OPTIONS",
        list(opts_map.values()),
        index=default_index,
        key=f"radio_{idx}"
    )
    if chosen_display:
        new_letter = chosen_display[0]
        if st.session_state.answers.get(idx) != new_letter:
            st.session_state.answers[idx] = new_letter
            save_active_progress()
            st.rerun()

    st.caption("NAVIGATION BUTTONS")
    nav1, nav2, _ = st.columns([1, 1, 2])
    with nav1:
        if st.button("|< Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state.current_q -= 1
            save_active_progress()
            st.rerun()
    with nav2:
        if st.button("Next >|", disabled=(idx == total_q - 1), use_container_width=True):
            st.session_state.current_q += 1
            save_active_progress()
            st.rerun()

    st.write("")
    cols_per_row = 6
    for row_start in range(0, total_q, cols_per_row):
        grid_cols = st.columns(cols_per_row)
        for offset in range(cols_per_row):
            q_num = row_start + offset
            if q_num < total_q:
                label = f"{q_num + 1}"
                if grid_cols[offset].button(label, key=f"grid_{q_num}", use_container_width=True):
                    st.session_state.current_q = q_num
                    save_active_progress()
                    st.rerun()

else:
    questions = st.session_state.quiz.questions
    total_q = len(questions)
    score = sum(
        1 for i, q in enumerate(questions)
        if str(st.session_state.answers.get(i, "")).strip().upper() == str(q.correct_letter).strip().upper()
    )
    pct = round((score / total_q) * 100, 1)
    utme_score = round(pct)
    topics_label = st.session_state.get("chosen_topics", "Physics")

    if not st.session_state.get("history_logged", False):
        history_records = load_json_file(HISTORY_FILE, [])
        history_records.append({
            "student": st.session_state.student,
            "subject": "Physics",
            "topics": topics_label,
            "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "score": score,
            "total_q": total_q,
            "pct": pct,
            "utme_score": utme_score,
            "questions": [q.model_dump() for q in questions],
        })
        save_json_file(HISTORY_FILE, history_records)
        clear_active_progress(st.session_state.student)
        st.session_state.history_logged = True

    st.subheader(f"Result Slip — {st.session_state.student}")
    st.markdown(f"""
    <div style="display:flex; gap:10px; margin:12px 0 18px 0;">
        <div style="flex:1; background:#f0fdf4; border:1px solid #bbf7d0; border-radius:10px; padding:12px; text-align:center;">
            <div style="font-size:11px; color:#166534; font-weight:700;">SCORE</div>
            <div style="font-size:22px; color:#14532d; font-weight:800; margin-top:4px;">{score} / {total_q}</div>
        </div>
        <div style="flex:1; background:#eff6ff; border:1px solid #bfdbfe; border-radius:10px; padding:12px; text-align:center;">
            <div style="font-size:11px; color:#1e40af; font-weight:700;">PERCENTAGE</div>
            <div style="font-size:22px; color:#1e3a8a; font-weight:800; margin-top:4px;">{pct}%</div>
        </div>
        <div style="flex:1; background:#fefce8; border:1px solid #fef08a; border-radius:10px; padding:12px; text-align:center;">
            <div style="font-size:11px; color:#854d0e; font-weight:700;">UTME SCORE</div>
            <div style="font-size:22px; color:#713f12; font-weight:800; margin-top:4px;">{utme_score} / 100</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    date_tag = datetime.now().strftime("%Y-%m-%d")

    full_pack_json = json.dumps({
        "subject": "Physics",
        "topics": topics_label,
        "date": date_tag,
        "questions": [q.model_dump() for q in questions]
    }, indent=2)

    missed_qs = [
        q.model_dump() for i, q in enumerate(questions)
        if str(st.session_state.answers.get(i, "")).strip().upper() != str(q.correct_letter).strip().upper()
    ]

    b1, b2 = st.columns(2)
    with b1:
        st.download_button(
            label=f"Save Full Exam ({total_q} Qs)",
            data=full_pack_json,
            file_name=f"UTME_Physics_{total_q}Q_{date_tag}.json",
            mime="application/json",
            use_container_width=True
        )
    with b2:
        if missed_qs:
            missed_pack_json = json.dumps({
                "subject": "Physics",
                "topics": f"Missed Drill — {topics_label}",
                "date": date_tag,
                "questions": missed_qs
            }, indent=2)
            st.download_button(
                label=f"Save Missed Only ({len(missed_qs)} Qs)",
                data=missed_pack_json,
                file_name=f"UTME_Physics_Missed_{len(missed_qs)}Q_{date_tag}.json",
                mime="application/json",
                use_container_width=True
            )

    if st.button("Start New Exam", type="primary", use_container_width=True):
        del st.session_state.quiz
        st.session_state.history_logged = False
        st.rerun()

    st.divider()
    for i, q in enumerate(questions):
        user_choice = str(st.session_state.answers.get(i, "")).strip().upper()
        correct = str(q.correct_letter).strip().upper()
        opts = {"A": q.option_a, "B": q.option_b, "C": q.option_c, "D": q.option_d}
        tag_label = (
            " (UTME-Style Practice)"
            if q.source_type == "UTME-Style Practice"
            else (f" (UTME {q.year})" if q.year > 0 else "")
        )

        st.markdown(f"**Question {i + 1}{tag_label}:** {q.question_text}")
        if q.diagram_b64:
            st.image(base64.b64decode(q.diagram_b64), caption=q.page_reference or "Exam Diagram", use_container_width=True)

        for letter, text in opts.items():
            if letter == correct and letter == user_choice:
                st.markdown(f"<div style='background:#dcfce7; border-left:4px solid #16a34a; padding:8px 12px; border-radius:5px; margin-bottom:5px; color:#14532d;'><b>✅ {letter}) {text}</b> — (Your Choice — Correct)</div>", unsafe_allow_html=True)
            elif letter == correct:
                st.markdown(f"<div style='background:#dcfce7; border-left:4px solid #16a34a; padding:8px 12px; border-radius:5px; margin-bottom:5px; color:#14532d;'><b>✅ {letter}) {text}</b> — (Correct Answer)</div>", unsafe_allow_html=True)
            elif letter == user_choice:
                st.markdown(f"<div style='background:#fee2e2; border-left:4px solid #dc2626; padding:8px 12px; border-radius:5px; margin-bottom:5px; color:#7f1d1d;'><b>❌ {letter}) {text}</b> — (Your Choice — Wrong)</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div style='background:#ffffff; border:1px solid #e2e8f0; padding:8px 12px; border-radius:5px; margin-bottom:5px; color:#334155;'>{letter}) {text}</div>", unsafe_allow_html=True)

        if not user_choice:
            st.markdown("<div style='background:#fef3c7; color:#92400e; padding:6px 12px; border-radius:5px; margin-top:4px; font-size:13px;'><b>⚠️ Unanswered</b></div>", unsafe_allow_html=True)

        st.markdown(f"<div style='background:#eff6ff; border-left:4px solid #2563eb; padding:10px 14px; border-radius:5px; margin-top:8px; color:#1e3a8a; font-size:14px;'><b>💡 Solution:</b> {q.explanation}</div>", unsafe_allow_html=True)
        st.divider()
