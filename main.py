"""Streamlit UI for the college assistant. Your original file is not modified."""
import os
import sys
import types
from pathlib import Path

import streamlit as st

# Change this if your original script has a different name.
BACKEND_FILE = "conditional_RAG.py"

PROGRAMMES = ["BCA", "BBA", "B.Com (H)"]

SOURCES = {
    "academic": ":blue-badge[Academics handbook]",
    "fee": ":green-badge[Fee structure]",
    "general": ":gray-badge[General answer]",
}

STARTERS = [
    "What is the minimum attendance required?",
    "How are grades and credits calculated?",
    "What is the late fee charge?",
    "What is the refund policy?",
]

st.set_page_config(page_title="College Help Desk", page_icon="🎓", layout="centered")

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bitter:wght@600;700&display=swap');
    .block-container { max-width: 780px; padding-top: 3.5rem; }
    .desk {
        background: #17324d; color: #ffffff;
        border-bottom: 6px solid #e0a526; border-radius: 10px 10px 0 0;
        padding: 1.6rem 1.5rem 1.3rem; margin-bottom: 1.2rem;
    }
    .desk h1 {
        font-family: 'Bitter', Georgia, serif; font-size: 2rem;
        color: #ffffff; margin: 0; padding: 0;
    }
    .desk p { margin: .4rem 0 0; color: #d5e0ea; }
    </style>
    <div class="desk">
        <h1>College help desk</h1>
        <p>Ask about attendance, exams, credits, fees or refunds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Reading the handbook and fee structure...")
def load_backend():
    """Run your script up to '#step 6', so the terminal input() loop never starts."""
    path = Path(__file__).resolve().parent / BACKEND_FILE
    source = path.read_text(encoding="utf-8")

    marker = "#step 6"
    if marker not in source:
        raise ValueError(f"Could not find '{marker}' in {BACKEND_FILE}.")

    os.chdir(path.parent)  # so the PDF paths in your code resolve
    module = types.ModuleType("college_backend")
    module.__file__ = str(path)
    sys.modules[module.__name__] = module
    code = compile(source.split(marker)[0], str(path), "exec")
    exec(code, module.__dict__)
    return module.app


try:
    graph_app = load_backend()
except Exception as error:
    st.error(f"The assistant could not start: {error}")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.header("Your details")
    programme = st.radio("Programme", PROGRAMMES)
    st.caption("Answers are tailored to the programme you pick.")
    st.divider()
    if st.button("Clear chat", use_container_width=True):
        st.session_state.history = []
        st.rerun()


def show(message):
    avatar = "🧑‍🎓" if message["role"] == "user" else "🎓"
    with st.chat_message(message["role"], avatar=avatar):
        if message.get("source"):
            st.markdown(SOURCES[message["source"]])
        # Escape $ so amounts are not rendered as maths.
        st.markdown(message["text"].replace("$", "\\$"))


for message in st.session_state.history:
    show(message)

starter = None
if not st.session_state.history:
    placeholder = st.empty()
    with placeholder.container():
        st.write("Try one of these, or type your own question below.")
        columns = st.columns(2)
        for i, question in enumerate(STARTERS):
            if columns[i % 2].button(question, use_container_width=True):
                starter = question

query = st.chat_input("Type your question") or starter

if query:
    if not st.session_state.history:
        placeholder.empty()

    user_message = {"role": "user", "text": query}
    st.session_state.history.append(user_message)
    show(user_message)

    try:
        with st.spinner("Looking it up..."):
            result = graph_app.invoke(
                {"programme": programme, "messages": [("human", query)]}
            )
    except Exception as error:
        st.error(f"No answer this time. Please ask again. Details: {error}")
    else:
        reply = {
            "role": "assistant",
            "text": result["messages"][-1].content,
            "source": result.get("query_type", "general"),
        }
        st.session_state.history.append(reply)
        show(reply)
