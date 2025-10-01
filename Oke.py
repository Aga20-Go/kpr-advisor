import os
from typing import List

import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# -----------------------
# Bootstrap & constants
# -----------------------
load_dotenv()  # allow GOOGLE_API_KEY from .env

st.set_page_config(page_title="Interview Ai", page_icon="💬")
APP_TITLE = "💬 Interview Ai"
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_TEMPERATURE = 0.7

# -----------------------
# Helpers
# -----------------------
def resolve_google_api_key() -> str:
    """Resolve Google AI key from st.secrets or environment (.env supported)."""
    try:
        if "GOOGLE_API_KEY" in st.secrets and st.secrets["GOOGLE_API_KEY"]:
            return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass
    env_key = os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key
    return ""

def init_llm(key: str, model_name: str, temp: float) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=key, temperature=temp)

def ensure_messages_initialized(sys_prompt: str, interview_context: str):
    """Initialize chat history, placing system prompts at the top in order: interview -> custom sys prompt."""
    if "messages" not in st.session_state:
        st.session_state.messages: List[dict] = []
        # 1) Interview system prompt
        if interview_context.strip():
            st.session_state.messages.append({"role": "system", "content": interview_context.strip()})
        # 2) Optional extra system prompt from sidebar
        if sys_prompt.strip():
            st.session_state.messages.append({"role": "system", "content": sys_prompt.strip()})

# -----------------------
# Title
# -----------------------
st.title(APP_TITLE)

# -----------------------
# Setup stage (from app3.py pattern)
# -----------------------
if "setup_complete" not in st.session_state:
    st.session_state.setup_complete = False

def complete_setup():
    st.session_state.setup_complete = True

if not st.session_state.setup_complete:
    st.subheader("Personal information", divider="rainbow")

    # Persisted fields
    if "nama" not in st.session_state: st.session_state["nama"] = ""
    if "experience" not in st.session_state: st.session_state["experience"] = ""
    if "skills" not in st.session_state: st.session_state["skills"] = ""

    st.session_state["nama"] = st.text_input("Nama", value=st.session_state["nama"], placeholder="Enter your name")
    st.session_state["experience"] = st.text_area("Experience", value=st.session_state["experience"], placeholder="Describe your experience")
    st.session_state["skills"] = st.text_area("Skills", value=st.session_state["skills"], placeholder="List your skills")

    st.write(f"**Your Nama**: {st.session_state['nama']}")
    st.write(f"**Your Experience**: {st.session_state['experience']}")
    st.write(f"**Your Skills**: {st.session_state['skills']}")

    st.subheader("Company and Position", divider="rainbow")

    if "level" not in st.session_state: st.session_state["level"] = "Junior"
    if "position" not in st.session_state: st.session_state["position"] = "Data Scientist"
    if "company" not in st.session_state: st.session_state["company"] = "Amazon"

    col1, col2 = st.columns(2)
    with col1:
        st.session_state["level"] = st.radio("Choose level", options=["Junior", "Mid-level", "Senior"])
    with col2:
        st.session_state["position"] = st.selectbox(
            "Choose a position",
            ("Data Scientist", "Ai engineer", "ML Engineer", "BI Analyst", "Financial Analyst", "Business Development", "Head of Business")
        )

    st.session_state["company"] = st.selectbox(
        "Choose a Company",
        ("Google", "Meta", "Bank Mandiri", "Microsoft", "Bank BRI", "Bank BCA", "IBM")
    )

    st.write(f"**Your information**: {st.session_state['level']} {st.session_state['position']} at {st.session_state['company']}")

    st.button("Start Interview", on_click=complete_setup, type="primary")

# -----------------------
# Chat stage (Gemini)
# -----------------------
if st.session_state.setup_complete:
    # Sidebar settings (no manual API input here; we load key automatically)
    with st.sidebar:
        st.header("⚙️ Settings")
        model = st.selectbox("Model", ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"], index=0)
        temperature = st.slider("Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE, 0.05)
        sys_prompt = st.text_area("System prompt (optional)", value="", height=80)
        reset_btn = st.button("Reset Conversation 🗑️")

    # Resolve key only now (so users can fill setup first even without key set)
    google_api_key = resolve_google_api_key()
    if not google_api_key:
        st.error(
            "❌ Tidak ditemukan Google API Key.\n\n"
            "Tambahkan di file `.env` sebagai `GOOGLE_API_KEY=your-key`, "
            "set sebagai environment variable, atau taruh di `st.secrets`.\n\n"
            "Buat key di sini 👉 https://aistudio.google.com/api-keys"
        )
        st.stop()

    # Initialize LLM if config changed
    needs_reinit = (
        "llm" not in st.session_state
        or st.session_state.get("_last_key") != google_api_key
        or st.session_state.get("_last_model") != model
        or st.session_state.get("_last_temp") != temperature
    )

    if needs_reinit:
        st.session_state.llm = init_llm(google_api_key, model, temperature)
        st.session_state._last_key = google_api_key
        st.session_state._last_model = model
        st.session_state._last_temp = temperature

    # Reset conversation
    if reset_btn:
        for k in ("messages",):
            st.session_state.pop(k, None)
        st.rerun()

    # Build interview system prompt from setup data
    interview_context = (
        f"You are an HR executive interviewing {st.session_state.get('nama','the candidate')} "
        f"with experience: {st.session_state.get('experience','(not provided)')} "
        f"and skills: {st.session_state.get('skills','(not provided)')}. "
        f"Interview for the role {st.session_state.get('level','') } "
        f"{st.session_state.get('position','')} at {st.session_state.get('company','')}.\n"
        f"Keep answers concise, warmly, helpful, and professional."
    )

    # Initialize messages with system prompts if not done
    ensure_messages_initialized(sys_prompt=sys_prompt, interview_context=interview_context)

    # Render chat history (skip system messages display)
    for msg in st.session_state.messages:
        if msg["role"] == "system":
            continue
        with st.chat_message("user" if msg["role"] == "user" else "assistant"):
            st.markdown(msg["content"])

    # Chat input
    prompt = st.chat_input("Type your message…")
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Convert to LangChain messages
        lc_messages = []
        for m in st.session_state.messages:
            if m["role"] == "system":
                lc_messages.append(SystemMessage(content=m["content"]))
            elif m["role"] == "user":
                lc_messages.append(HumanMessage(content=m["content"]))
            else:
                lc_messages.append(AIMessage(content=m["content"]))

        # Generate response
        try:
            with st.chat_message("assistant"):
                with st.spinner("Thinking…"):
                    result = st.session_state.llm.invoke(lc_messages)
                    ai_text = getattr(result, "content", str(result))
                    st.markdown(ai_text)
            st.session_state.messages.append({"role": "assistant", "content": ai_text})
        except Exception as e:
            st.error(f"Error: {e}")
            
print("Saved combined app to /mnt/data/app2_combined.py")
