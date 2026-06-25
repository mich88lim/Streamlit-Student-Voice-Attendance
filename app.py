import os
import pandas as pd
import streamlit as st
from datetime import date
from dotenv import load_dotenv
from audio_recorder_streamlit import audio_recorder
from transformers import pipeline as hf_pipeline

from utils.voice import transcribe_audio
from utils.attendance import extract_names_from_transcript, build_attendance_record

load_dotenv()


@st.cache_resource(show_spinner="Loading speech recognition model — one moment…")
def load_asr_model():
    return hf_pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-base",
        device="cpu",
    )

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Attendance — Voice Powered",
    page_icon="🎙️",
    layout="wide",
)

# ── Brand CSS ─────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:wght@400;600;700&family=Nunito+Sans:wght@300;400;600&display=swap');

    /* ---- global ---- */
    html, body, [class*="css"] {
        font-family: 'Nunito Sans', sans-serif;
        background-color: #1A1A2E;
        color: #E8D5B7;
    }

    /* ---- headings ---- */
    h1, h2, h3, h4, h5 {
        font-family: 'Cormorant Garamond', serif;
        color: #E8D5B7;
        letter-spacing: 0.04em;
    }

    /* ---- sidebar ---- */
    [data-testid="stSidebar"] {
        background-color: #12122099;
        border-right: 1px solid #C9A96E33;
    }
    [data-testid="stSidebar"] * {
        color: #E8D5B7 !important;
    }

    /* ---- text inputs ---- */
    input, textarea {
        background-color: #1A1A2E !important;
        color: #E8D5B7 !important;
        border: 1px solid #C9A96E55 !important;
        border-radius: 6px !important;
        font-family: 'Nunito Sans', sans-serif !important;
    }
    input:focus, textarea:focus {
        border-color: #C9A96E !important;
        box-shadow: 0 0 0 2px #C9A96E33 !important;
    }

    /* ---- primary buttons ---- */
    .stButton > button {
        background-color: #C9A96E !important;
        color: #1A1A2E !important;
        border: none !important;
        border-radius: 8px !important;
        font-family: 'Nunito Sans', sans-serif !important;
        font-weight: 600 !important;
        padding: 0.5rem 1.4rem !important;
        transition: opacity 0.2s ease;
    }
    .stButton > button:hover {
        opacity: 0.85 !important;
    }

    /* ---- dataframe ---- */
    [data-testid="stDataFrame"] {
        border: 1px solid #C9A96E33;
        border-radius: 10px;
    }

    /* ---- metric cards ---- */
    [data-testid="stMetric"] {
        background-color: #12122099;
        border: 1px solid #C9A96E44;
        border-radius: 12px;
        padding: 1rem;
    }
    [data-testid="stMetricValue"] {
        color: #C9A96E !important;
        font-family: 'Cormorant Garamond', serif !important;
        font-size: 2rem !important;
    }
    [data-testid="stMetricLabel"] {
        color: #E8D5B7 !important;
        font-family: 'Nunito Sans', sans-serif !important;
    }

    /* ---- divider ---- */
    hr {
        border-color: #C9A96E33 !important;
    }

    /* ---- badges ---- */
    .badge-present {
        background-color: #2E5E3E;
        color: #A8DBA8;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .badge-absent {
        background-color: #5E2E2E;
        color: #DBA8A8;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
    }

    /* ---- transcript box ---- */
    .transcript-box {
        background-color: #12122099;
        border: 1px solid #C9A96E44;
        border-radius: 10px;
        padding: 1rem 1.4rem;
        font-style: italic;
        color: #E8D5B7cc;
        line-height: 1.7;
    }

    /* ---- gold accent text ---- */
    .gold { color: #C9A96E; }
    .sand { color: #E8D5B7; }

    /* ---- section card ---- */
    .section-card {
        background-color: #12122099;
        border: 1px solid #C9A96E22;
        border-radius: 14px;
        padding: 1.5rem;
        margin-bottom: 1.2rem;
    }

    /* ---- hide streamlit branding ---- */
    #MainMenu, footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state defaults ────────────────────────────────────────────────────
if "students" not in st.session_state:
    st.session_state.students = [
        "Alice Johnson", "Brian Lim", "Chloe Tan", "Daniel Cruz",
        "Ella Reyes", "Felix Wong", "Grace Kim", "Henry Park",
    ]
if "attendance" not in st.session_state:
    st.session_state.attendance = {}
if "transcript" not in st.session_state:
    st.session_state.transcript = ""
if "session_date" not in st.session_state:
    st.session_state.session_date = date.today()


# ── Sidebar — Roster Management ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## Class Roster")
    st.markdown("---")

    with st.form("add_student_form", clear_on_submit=True):
        new_name = st.text_input("Add a student", placeholder="Full name…")
        add_btn = st.form_submit_button("Add Student")
        if add_btn and new_name.strip():
            name = new_name.strip().title()
            if name not in st.session_state.students:
                st.session_state.students.append(name)
                st.success(f"{name} added.")
            else:
                st.warning("Already on the roster.")

    st.markdown("### Current Roster")
    for i, name in enumerate(st.session_state.students):
        col1, col2 = st.columns([4, 1])
        col1.markdown(f"<span class='sand'>{name}</span>", unsafe_allow_html=True)
        if col2.button("✕", key=f"remove_{i}"):
            st.session_state.students.pop(i)
            st.rerun()

    st.markdown("---")
    st.markdown("### Session Date")
    st.session_state.session_date = st.date_input(
        "Date", value=st.session_state.session_date, label_visibility="collapsed"
    )


# ── Main ──────────────────────────────────────────────────────────────────────
st.markdown(
    "<h1 style='text-align:center; margin-bottom:0;'>🎙️ Voice Attendance</h1>",
    unsafe_allow_html=True,
)
st.markdown(
    f"<p style='text-align:center; color:#C9A96E; font-size:1rem;'>"
    f"{st.session_state.session_date.strftime('%A, %B %d %Y')}"
    f"</p>",
    unsafe_allow_html=True,
)
st.info(
    "🤗 **First run only:** the Whisper Base model (~145 MB) will download automatically "
    "from HuggingFace and be cached locally. This takes a minute once — never again after that.",
    icon="ℹ️",
)
st.markdown("---")

# ── Step 1 — Record ───────────────────────────────────────────────────────────
st.markdown("### Step 1 — Call Out the Names")
st.markdown(
    "<p style='color:#E8D5B7cc; font-size:0.9rem;'>"
    "Press the microphone, read aloud the names of students who are <strong>present</strong>. "
    "Everyone not mentioned will be automatically marked <span class='badge-absent'>Absent</span>."
    "</p>",
    unsafe_allow_html=True,
)

col_rec, col_info = st.columns([1, 2])

with col_rec:
    audio_bytes = audio_recorder(
        text="",
        recording_color="#C9A96E",
        neutral_color="#E8D5B7",
        icon_size="3x",
        pause_threshold=3.0,
    )

with col_info:
    st.markdown(
        """
        <div class='section-card'>
            <p style='margin:0; font-size:0.88rem; color:#E8D5B7cc;'>
                <strong style='color:#C9A96E;'>How it works</strong><br><br>
                1. Click the <strong>microphone</strong> to begin recording.<br>
                2. Read out the names clearly, e.g.:<br>
                &nbsp;&nbsp;&nbsp;<em>"Alice, Brian, Ella, Henry."</em><br>
                3. Click the mic again to stop.<br>
                4. The app transcribes your voice and marks attendance automatically.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Step 2 — Transcribe & Match ───────────────────────────────────────────────
if audio_bytes:
    st.markdown("---")
    st.markdown("### Step 2 — Transcription")

    with st.spinner("Transcribing your voice…"):
        try:
            asr_model = load_asr_model()
            transcript = transcribe_audio(audio_bytes, asr_model)
            st.session_state.transcript = transcript
        except Exception as e:
            st.error(f"Transcription failed: {e}")
            st.stop()

    st.markdown(
        f"<div class='transcript-box'>🗣️ &nbsp;<em>\"{st.session_state.transcript}\"</em></div>",
        unsafe_allow_html=True,
    )

    # Match names
    present = extract_names_from_transcript(
        st.session_state.transcript, st.session_state.students
    )
    records = build_attendance_record(st.session_state.students, present)
    st.session_state.attendance = {r["Name"]: r["Status"] for r in records}

    st.success(f"Detected {len(present)} student(s) present.")

# ── Step 3 — Attendance Table ─────────────────────────────────────────────────
if st.session_state.attendance:
    st.markdown("---")
    st.markdown("### Step 3 — Attendance Record")

    records = [
        {"Name": k, "Status": v}
        for k, v in st.session_state.attendance.items()
    ]
    df = pd.DataFrame(records)

    present_count = df[df["Status"] == "Present"].shape[0]
    absent_count = df[df["Status"] == "Absent"].shape[0]
    total = len(df)
    rate = round((present_count / total) * 100, 1) if total else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Students", total)
    m2.metric("Present", present_count)
    m3.metric("Absent", absent_count)
    m4.metric("Attendance Rate", f"{rate}%")

    st.markdown("<br>", unsafe_allow_html=True)

    # Colour-coded table
    def colour_status(val):
        if val == "Present":
            return "background-color: #2E5E3E; color: #A8DBA8; font-weight:600;"
        return "background-color: #5E2E2E; color: #DBA8A8; font-weight:600;"

    styled_df = df.style.map(colour_status, subset=["Status"])
    st.dataframe(styled_df, use_container_width=True, hide_index=True)

    # ── Manual override ───────────────────────────────────────────────────────
    with st.expander("Manual Override"):
        st.markdown(
            "<p style='color:#E8D5B7cc; font-size:0.85rem;'>"
            "Correct any misidentified student below.</p>",
            unsafe_allow_html=True,
        )
        for name in st.session_state.students:
            current = st.session_state.attendance.get(name, "Absent")
            new_status = st.radio(
                name,
                ["Present", "Absent"],
                index=0 if current == "Present" else 1,
                horizontal=True,
                key=f"override_{name}",
            )
            st.session_state.attendance[name] = new_status

    st.markdown("---")

    # ── Export ────────────────────────────────────────────────────────────────
    st.markdown("### Export")
    export_df = pd.DataFrame(
        [{"Date": str(st.session_state.session_date), "Name": k, "Status": v}
         for k, v in st.session_state.attendance.items()]
    )
    csv_data = export_df.to_csv(index=False).encode("utf-8")

    col_dl, col_reset = st.columns([2, 1])
    col_dl.download_button(
        label="Download Attendance CSV",
        data=csv_data,
        file_name=f"attendance_{st.session_state.session_date}.csv",
        mime="text/csv",
    )
    if col_reset.button("Reset Session"):
        st.session_state.attendance = {}
        st.session_state.transcript = ""
        st.rerun()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown(
    "<br><p style='text-align:center; color:#C9A96E66; font-size:0.78rem;'>"
    "Your moment, preserved.</p>",
    unsafe_allow_html=True,
)
