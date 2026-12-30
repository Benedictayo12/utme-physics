import streamlit as st
import streamlit.components.v1 as components
from google import genai
from google.genai.errors import APIError
from pydantic import BaseModel
from pypdf import PdfReader
import time, glob, json, random
from datetime import datetime

class Question(BaseModel):
    year: int = 0
    question_text: str
    page_reference: str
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
</style>
""", unsafe_allow_html=True)

api_key = st.secrets["GEMINI_API_KEY"]
client = genai.Client(api_key=api_key)

def get_full_physics_pdf():
    if "uploaded_pdf_name" in st.session_state:
        try:
            existing = client.files.get(name=st.session_state.uploaded_pdf_name)
            if existing.state.name == "ACTIVE":
                return existing, st.session_state.get("uploaded_pdf_pages", 300)
        except Exception:
            pass

    pdf_files = glob.glob("*.pdf")
    if not pdf_files:
        st.error("No PDF file found in the GitHub repository!")
        st.stop()

    reader = PdfReader(pdf_files[0])
    total_pages = len(reader.pages)

    uploaded = client.files.upload(file=pdf_files[0], config={"mime_type": "application/pdf"})
    while uploaded.state.name == "PROCESSING":
        time.sleep(1)
        uploaded = client.files.get(name=uploaded.name)

    st.session_state.uploaded_pdf_name = uploaded.name
    st.session_state.uploaded_pdf_pages = total_pages
    return uploaded, total_pages

def generate_quiz_with_fallback(pdf_doc, selected_str, num_q, total_pages):
    models_to_try = [
        "gemini-3.5-flash-lite",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
    ]
    all_questions = []
    seen_texts = set()
    batch_size = 25
    status_box = st.empty()

    while len(all_questions) < num_q:
        needed = min(batch_size, num_q - len(all_questions))
        status_box.info(f"Extracting newest Physics questions first... ({len(all_questions)} / {num_q} ready)")

        already_extracted = ""
        if all_questions:
            snippets = [f"[{q.year}] {q.question_text[:55]}" for q in all_questions[-45:]]
            already_extracted = (
                "Do NOT repeat any of these already-extracted questions: "
                + " | ".join(snippets)
                + ". "
            )

        prompt = (
            f"Scan the entire {total_pages}-page past UTME Physics PDF and extract up to {needed} NEW, distinct past questions on: {selected_str}. "
            f"{already_extracted}"
            "STRICT JAMB UTME SYLLABUS FILTER: "
            "Only include questions that strictly test current JAMB UTME Physics syllabus objectives for the selected topic(s). "
            "Exclude outdated or off-syllabus questions (such as coefficient of restitution or advanced calculus derivations). "
            "STRICT REVERSE-CHRONOLOGICAL PRIORITY: "
            "1) First, extract all available matching questions from the MOST RECENT years (2026, 2025, 2024, 2023, 2022, 2021, 2020) in descending year order. "
            "2) ONLY if those recent years do not have enough unique questions to reach the requested count, extract from 2019 down to 2010 in descending order. "
            "3) ONLY if 2010–2026 still fall short of the requested count, extract from pre-2010 years (2009 and older) in descending order. "
            "Record the exact 4-digit exam year (e.g., 2024, 2018, 2005) in the 'year' field (use 0 only if no year is printed). "
            "If no more unique questions on this topic exist in the PDF, return an empty list. "
            "Clean up all mathematical equations, powers of 10 (e.g., 3.0 × 10^8 m/s), Greek symbols (Ω, λ, θ, μ), and SI units. "
            "Provide option_a, option_b, option_c, option_d WITHOUT prefix letters (do not write 'A.' inside the option text). "
            "Set correct_letter strictly to 'A', 'B', 'C', or 'D'. "
            "In explanation, show the step-by-step formula, substitution, and calculation for the correct answer, and briefly note why other options are wrong. "
            "Note original textbook page in page_reference if a circuit, ray diagram, or graph is needed."
        )

        response = None
        last_error = None
        for model_name in models_to_try:
            for _ in range(2):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=[pdf_doc, prompt],
                        config={
                            "response_mime_type": "application/json",
                            "response_schema": Quiz,
                        },
                    )
                    break
                except APIError as e:
                    last_error = e
                    if e.code in (429, 500, 502, 503, 504):
                        time.sleep(2)
                        continue
                    raise e
                except Exception as e:
                    last_error = e
                    err_str = str(e).lower()
                    if any(k in err_str for k in ("503", "429", "unavailable", "overloaded", "resource_exhausted")):
                        time.sleep(2)
                        continue
                    raise e
            if response is not None:
                break

        if response is None:
            status_box.empty()
            raise RuntimeError(f"All AI models are temporarily busy ({last_error}). Please tap Prepare Exam again.")

        batch_quiz = Quiz.model_validate_json(response.text)
        added_this_round = 0
        for q in batch_quiz.questions:
            norm = " ".join(q.question_text.lower().split())[:100]
            if norm not in seen_texts:
                seen_texts.add(norm)
                all_questions.append(q)
                added_this_round += 1

        if added_this_round == 0:
            break

    status_box.empty()
    all_questions.sort(key=lambda item: item.year, reverse=True)
    return Quiz(questions=all_questions[:num_q])

def render_calculator():
    calc_html = """
    <div style="background:#ffffff; border:1px solid #cbd5e1; border-radius:8px; padding:10px; font-family:sans-serif;">
      <input id="cdisp" type="text" readonly style="width:100%; box-sizing:border-box; height:36px; font-size:18px; text-align:right; padding:4px 8px; margin-bottom:8px; border:1px solid #cbd5e1; border-radius:4px; background:#f8fafc; color:#0f172a;">
      <div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:5px;">
        <button onclick="clr()" style="padding:8px; background:#fee2e2; color:#b91c1c; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">C</button>
        <button onclick="bksp()" style="padding:8px; background:#f1f5f9; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">DEL</button>
        <button onclick="ins('/')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">÷</button>
        <button onclick="ins('*')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">×</button>
        <button onclick="ins('7')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">7</button>
        <button onclick="ins('8')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">8</button>
        <button onclick="ins('9')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">9</button>
        <button onclick="ins('-')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">-</button>
        <button onclick="ins('4')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">4</button>
        <button onclick="ins('5')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">5</button>
        <button onclick="ins('6')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">6</button>
        <button onclick="ins('+')" style="padding:8px; background:#e2e8f0; color:#0f172a; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">+</button>
        <button onclick="ins('1')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">1</button>
        <button onclick="ins('2')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">2</button>
        <button onclick="ins('3')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">3</button>
        <button onclick="eq()" style="grid-row:span 2; padding:8px; background:#28a745; color:white; border:none; border-radius:4px; font-weight:bold; cursor:pointer;">=</button>
        <button onclick="ins('0')" style="grid-column:span 2; padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">0</button>
        <button onclick="ins('.')" style="padding:8px; background:#f8fafc; color:#0f172a; border:1px solid #e2e8f0; border-radius:4px; cursor:pointer;">.</button>
      </div>
    </div>
    <script>
      const d = document.getElementById('cdisp');
      function ins(v) { if(d.value === 'Error') d.value = ''; d.value += v; }
      function clr() { d.value = ''; }
      function bksp() { d.value = d.value.slice(0, -1); }
      function eq() {
        try { d.value = Number(Function('"use strict";return (' + d.value + ')')().toFixed(6)); }
        catch(e) { d.value = 'Error'; }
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

    tab_new, tab_saved = st.tabs(["Generate New Exam", "Retake Saved Exam (.json)"])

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
                with st.spinner("Scanning full Physics PDF (prioritizing recent years)..."):
                    try:
                        pdf_doc, total_pages = get_full_physics_pdf()
                        quiz_obj = generate_quiz_with_fallback(
                            pdf_doc, selected_str, num_q, total_pages
                        )
                        actual_count = len(quiz_obj.questions)
                        if actual_count == 0:
                            st.error("No syllabus-matched questions found for that topic in the PDF. Try another topic.")
                        elif actual_count < num_q:
                            st.session_state.pending_quiz = quiz_obj
                            st.session_state.pending_student = student_name
                            st.session_state.pending_topics = selected_str
                            st.session_state.pending_requested = num_q
                            st.session_state.pending_mins = max(1, round(manual_mins * (actual_count / num_q)))
                            st.rerun()
                        else:
                            st.session_state.quiz = quiz_obj
                            st.session_state.start_time = time.time()
                            st.session_state.duration = int(manual_mins * 60)
                            st.session_state.submitted = False
                            st.session_state.student = student_name
                            st.session_state.chosen_topics = selected_str
                            st.session_state.current_q = 0
                            st.session_state.answers = {}
                            st.rerun()
                    except APIError as e:
                        st.error(f"Google API Error ({e.code}): {e.message}")
                    except Exception as e:
                        st.error(f"Could not prepare exam: {e}")

        if "pending_quiz" in st.session_state:
            actual_q = len(st.session_state.pending_quiz.questions)
            req_q = st.session_state.pending_requested
            st.info(
                f"Found all **{actual_q}** available past questions on this topic "
                f"(fewer than the {req_q} requested). Adjust your time below before starting:"
            )
            adjusted_mins = st.number_input(
                "Adjusted Time (Minutes)",
                min_value=1,
                max_value=180,
                value=st.session_state.pending_mins,
                key="adj_timer_input",
            )
            col_go, col_cancel = st.columns(2)
            with col_go:
                if st.button("Start Exam Now", type="primary", use_container_width=True):
                    st.session_state.quiz = st.session_state.pending_quiz
                    st.session_state.start_time = time.time()
                    st.session_state.duration = int(adjusted_mins * 60)
                    st.session_state.submitted = False
                    st.session_state.student = st.session_state.pending_student
                    st.session_state.chosen_topics = st.session_state.pending_topics
                    st.session_state.current_q = 0
                    st.session_state.answers = {}
                    del st.session_state.pending_quiz
                    st.rerun()
            with col_cancel:
                if st.button("Cancel", use_container_width=True):
                    del st.session_state.pending_quiz
                    st.rerun()

    with tab_saved:
        uploaded_pack = st.file_uploader("Upload a saved Exam Pack (.json)", type=["json"])
        if uploaded_pack is not None:
            try:
                raw_data = json.load(uploaded_pack)
                saved_topics = raw_data.get("topics", "Saved Exam Pack")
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
                        st.session_state.student = student_name
                        st.session_state.chosen_topics = saved_topics
                        st.session_state.current_q = 0
                        st.session_state.answers = {}
                        st.rerun()
            except Exception as e:
                st.error(f"Invalid exam file: {e}")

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

    year_badge = f"<span class='year-tag'>UTME {q.year}</span>" if q.year > 0 else ""
    st.markdown(f"**Question {idx + 1} of {total_q}** {year_badge}", unsafe_allow_html=True)
    st.markdown(f"<div class='q-text'>{q.question_text}</div>", unsafe_allow_html=True)
    if q.page_reference:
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
            st.rerun()

    st.caption("NAVIGATION BUTTONS")
    nav1, nav2, _ = st.columns([1, 1, 2])
    with nav1:
        if st.button("|< Previous", disabled=(idx == 0), use_container_width=True):
            st.session_state.current_q -= 1
            st.rerun()
    with nav2:
        if st.button("Next >|", disabled=(idx == total_q - 1), use_container_width=True):
            st.session_state.current_q += 1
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
                    st.rerun()

else:
    questions = st.session_state.quiz.questions
    total_q = len(questions)
    score = sum(1 for i, q in enumerate(questions) if st.session_state.answers.get(i) == q.correct_letter)
    pct = round((score / total_q) * 100, 1)
    utme_score = round(pct)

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
    topics_label = st.session_state.get("chosen_topics", "Physics")

    full_pack_json = json.dumps({
        "subject": "Physics",
        "topics": topics_label,
        "date": date_tag,
        "questions": [q.model_dump() for q in questions]
    }, indent=2)

    missed_qs = [
        q.model_dump() for i, q in enumerate(questions)
        if st.session_state.answers.get(i) != q.correct_letter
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
        st.rerun()

    st.divider()
    for i, q in enumerate(questions):
        user_choice = st.session_state.answers.get(i)
        correct = q.correct_letter
        opts = {"A": q.option_a, "B": q.option_b, "C": q.option_c, "D": q.option_d}
        year_label = f" (UTME {q.year})" if q.year > 0 else ""

        st.markdown(f"**Question {i + 1}{year_label}:** {q.question_text}")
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
