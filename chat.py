import os
import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from typing import List
from dotenv import load_dotenv 

load_dotenv()

st.set_page_config(page_title="KPR Chat", page_icon="💬")
APP_TITLE = "💬 Google Chat"
DEFAULT_MODEL = "gemini-2.5-flash"
DEFAULT_TEMPERATURE = 0.7

# -----------------------
# Resolve Google API Key (auto only)
# -----------------------
def resolve_google_api_key():
    # 1. Try st.secrets
    try:
        if "GOOGLE_API_KEY" in st.secrets and st.secrets["GOOGLE_API_KEY"]:
            return st.secrets["GOOGLE_API_KEY"]
    except Exception:
        pass
    # 2. Try environment variable
    env_key = os.getenv("GOOGLE_API_KEY")
    if env_key:
        return env_key
    return ""  # nothing found

google_api_key = resolve_google_api_key()

# -----------------------
# Stop if no API key
# -----------------------
if not google_api_key:
    st.title(APP_TITLE)
    st.subheader("Tanya tentang KPR dan lainnya", divider="rainbow")
    st.error("❌ Tidak ditemukan Google API Key.\n\n"
             "Set environment variable `GOOGLE_API_KEY` atau masukkan ke dalam `st.secrets`. "
             "Buat key di sini 👉 https://aistudio.google.com/api-keys")
    st.stop()

# -----------------------
# Sidebar UI (no manual API input)
# -----------------------
with st.sidebar:
    st.header("⚙️ Settings")
    model = st.selectbox(
        "Model",
        ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
        index=0,
    )
    temperature = st.slider("Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE, 0.05)
    sys_prompt = st.text_area("System prompt (optional)", value="", height=80)
    reset_btn = st.button("Reset Conversation 🗑️")

# -----------------------
# Main Title
# -----------------------
st.title(APP_TITLE)
st.subheader("Silahkan tanya tentang KPR dan lain nya", divider="rainbow")

# -----------------------
# Initialize LLM
# -----------------------
def init_llm(key, model_name, temp):
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=key, temperature=temp)

if (
    "llm" not in st.session_state
    or st.session_state.get("_last_key") != google_api_key
    or st.session_state.get("_last_model") != model
    or st.session_state.get("_last_temp") != temperature
):
    st.session_state.llm = init_llm(google_api_key, model, temperature)
    st.session_state._last_key = google_api_key
    st.session_state._last_model = model
    st.session_state._last_temp = temperature

# -----------------------
# Reset conversation
# -----------------------
if reset_btn:
    st.session_state.pop("messages", None)
    st.rerun()

# -----------------------
# Chat history
# -----------------------
if "messages" not in st.session_state:
    st.session_state.messages: List[dict] = []
    if sys_prompt.strip():
        st.session_state.messages.append({"role": "system", "content": sys_prompt.strip()})

if sys_prompt.strip():
    if not st.session_state.messages or st.session_state.messages[0]["role"] != "system":
        st.session_state.messages.insert(0, {"role": "system", "content": sys_prompt.strip()})
    else:
        st.session_state.messages[0]["content"] = sys_prompt.strip()

# Show history
for msg in st.session_state.messages:
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.markdown(msg["content"])

# -----------------------
# Chat input
# -----------------------
prompt = st.chat_input("Type your message…")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    lc_messages = []
    for m in st.session_state.messages:
        if m["role"] == "system":
            lc_messages.append(SystemMessage(content=m["content"]))
        elif m["role"] == "user":
            lc_messages.append(HumanMessage(content=m["content"]))
        else:
            lc_messages.append(AIMessage(content=m["content"]))

    try:
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                result = st.session_state.llm.invoke(lc_messages)
                ai_text = getattr(result, "content", str(result))
                st.markdown(ai_text)
        st.session_state.messages.append({"role": "assistant", "content": ai_text})
    except Exception as e:
        st.error(f"Error: {e}")
