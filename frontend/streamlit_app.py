
from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

import os
import requests
import streamlit as st

# --------------------------------------
# Config
# --------------------------------------
st.set_page_config(page_title="SOP Assistant", page_icon="📘", layout="centered")

FASTAPI_CHAT_URL = os.getenv("FASTAPI_CHAT_URL", "http://localhost:8000/chat")
FASTAPI_RESET_URL = os.getenv("FASTAPI_RESET_URL", "http://localhost:8000/reset")

# --------------------------------------
# Session state
# --------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "sop_session_id" not in st.session_state:
    st.session_state.sop_session_id = None
if "initialized" not in st.session_state:
    st.session_state.initialized = True  # start clean

# --------------------------------------
# Header
# --------------------------------------
st.title("🤖 SOP & Incident Assistant")
st.caption("Ask your question and get a concise answer based to your query.")

# --------------------------------------
# Show chat history
# --------------------------------------
st.subheader("Chat")
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# --------------------------------------
# Chat input
# --------------------------------------
user_prompt = st.chat_input("Describe your issue...")
if user_prompt is not None:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    text = (user_prompt or "").strip()

    if text.lower() in {"hi", "hello", "hey"}:
        # keep same behavior/message
        st.session_state.messages.append(
            {"role": "assistant", "content": "Hi!👋 How can I help you today?"}
        )

        st.rerun()
        
    if text.lower() in {"ok", "okay", "k", "thanks", "thank you", "thx"}:
      st.session_state.messages.append(
        {"role": "assistant", "content": "Happy to help!"}
      )
      st.rerun()
    if text.lower() in {"yes", "yeah"}:
      st.session_state.messages.append(
        {"role": "assistant", "content": "Thanks for your response, happy to help you."}
      )
      st.rerun()
    if text.lower() in {"No", "no", "nah"}:
      st.session_state.messages.append(
        {"role": "assistant", "content": "Sorry to hear that if the issue continues, you can raise a ServiceNow ticket anytime — I'm here to help!👉 https://www.servicenow.com/"}
      )
      st.rerun()
    elif not text:
        st.session_state.messages.append({"role": "assistant", "content": "Please describe the issue."})
        st.rerun()
    else:
        # ✅ define payload before request
        payload = {"session_id": st.session_state.get("sop_session_id"), "message": text}

        # ✅ correct indentation: spinner inside else block
        with st.spinner("Searching SOP and incident drafting an answer..."):
            try:
                resp = requests.post(FASTAPI_CHAT_URL, json=payload, timeout=90)
                if resp.status_code == 200:
                    data = resp.json()
                    # Track SOP session id (hidden)
                    if isinstance(data, dict) and "session_id" in data:
                        st.session_state.sop_session_id = data["session_id"]

                    # Append only the assistant's answer as text (single, concise)
                    answer = ""
                    if isinstance(data, dict):
                        answer = data.get("answer") or ""
                        if not answer and "detail" in data:
                            answer = f"Backend error: {data['detail']}"
                    if not answer:
                        answer = "No answer returned from SOP backend."

                    st.session_state.messages.append({"role": "assistant", "content": answer})

                else:
                    # Show backend error clearly
                    try:
                        data = resp.json()
                        err_msg = data.get("detail") or data.get("error") or f"HTTP {resp.status_code}"
                    except Exception:
                        err_msg = f"HTTP {resp.status_code}: {resp.text}"
                    st.session_state.messages.append({"role": "assistant", "content": f"Error: {err_msg}"})
            except requests.exceptions.RequestException as e:
                st.session_state.messages.append(
                    {"role": "assistant", "content": f"Couldn’t reach backend. Details: {e}"}
                )

        st.rerun()

# --------------------------------------
# Utilities
# --------------------------------------
st.divider()
col1, col2 = st.columns(2)
with col1:
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.session_state.sop_session_id = None
        st.rerun()
with col2:
    if st.session_state.sop_session_id:
        if st.button("♻️ Reset SOP session"):
            try:
                url = f"{FASTAPI_RESET_URL}/{st.session_state.sop_session_id}"
                r = requests.post(url, timeout=15)
                if r.status_code == 200:
                    st.session_state.sop_session_id = None
                    st.success("SOP session reset.")
                else:
                    st.warning(f"Reset failed: {r.status_code}")
            except requests.exceptions.RequestException as e:
                st.error(f"Reset request failed: {e}")
