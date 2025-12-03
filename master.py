import streamlit as st
from io import BytesIO

from langchain_ollama import ChatOllama
from pdfminer.high_level import extract_text
import docx2txt
from bs4 import BeautifulSoup

# ----------------------------
# App config
# ----------------------------
st.set_page_config(page_title="Doc Chat", page_icon="💬", layout="wide")

SAFE_MEDIUM_TEMPERATURE = 0.2  # keep it "safe medium" without showing UI


# ----------------------------
# Model
# ----------------------------
@st.cache_resource
def get_llm(model_name: str):
    return ChatOllama(model=model_name, temperature=SAFE_MEDIUM_TEMPERATURE)


# ----------------------------
# Helpers
# ----------------------------
def parse_upload(uploaded_file) -> str:
    """Return extracted text from an uploaded file."""
    if uploaded_file is None:
        return ""

    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()

    if name.endswith(".txt"):
        return data.decode("utf-8", errors="replace")

    if name.endswith(".pdf"):
        return extract_text(BytesIO(data))

    if name.endswith(".docx"):
        # docx2txt supports docx; doc is legacy and not reliably supported
        return docx2txt.process(uploaded_file)

    if name.endswith(".html") or name.endswith(".htm"):
        html = data.decode("utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator="\n", strip=True)

    if name.endswith(".doc"):
        return "Unsupported: .doc (old Word). Please convert to .docx or .pdf."

    return "Unsupported file type."


def build_system_prompt(docs: dict) -> str:
    """
    docs: {filename: extracted_text}
    """
    base = (
        "You are a helpful assistant. Use the provided document context when relevant. "
        "If the answer is not in the documents, say so and suggest what to look for. "
        "Be concise but clear.\n"
    )

    if not docs:
        return base + "\n(No documents were provided.)"

    max_total_chars = 120_000  # overall cap so prompts don't explode
    used = 0
    parts = [base, "\nDOCUMENT CONTEXT (multiple files):\n"]

    for fname, text in docs.items():
        if not text:
            continue

        remaining = max_total_chars - used
        if remaining <= 0:
            parts.append("\n[Additional documents omitted due to length]\n")
            break

        # per-file clip so one file doesn't crowd out everything
        per_file_cap = min(60_000, remaining)
        clipped = text[:per_file_cap]
        if len(text) > per_file_cap:
            clipped += "\n\n[This file truncated due to length]"

        parts.append(f"\n--- FILE: {fname} ---\n{clipped}\n")
        used += len(clipped)

    return "".join(parts)


# ----------------------------
# Sidebar
# ----------------------------
with st.sidebar:
    st.title("⚙️ Settings")
    model_name = st.text_input("Model", value="llama3.2:latest")

    st.divider()
    uploads = st.file_uploader(
        "Attach files (used as chat context)",
        type=["pdf", "docx", "txt", "html", "htm", "doc"],
        accept_multiple_files=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🧹 Clear chat"):
            st.session_state.messages = []
            st.session_state.docs = {}
            st.rerun()
    with col2:
        if st.button("🗑️ Clear files"):
            st.session_state.docs = {}
            st.rerun()


# ----------------------------
# Session state
# ----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "docs" not in st.session_state:
    # { filename: extracted_text }
    st.session_state.docs = {}

# If user uploaded multiple files, parse and store/replace by filename
if uploads:
    for uf in uploads:
        # Always refresh content for uploaded filenames this run
        st.session_state.docs[uf.name] = parse_upload(uf)

llm = get_llm(model_name)


# ----------------------------
# Header / status
# ----------------------------
st.markdown("## 💬 Doc Chat")

if st.session_state.docs:
    st.caption(
        "Using files as context: "
        + ", ".join([f"**{name}**" for name in st.session_state.docs.keys()])
    )
else:
    st.caption("No files attached. You can still chat normally.")


# ----------------------------
# Render chat history
# ----------------------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])


# ----------------------------
# Chat input
# ----------------------------
user_text = st.chat_input("Message...")

if user_text:
    # show + store user message
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # Build prompt from docs + conversation
    system_prompt = build_system_prompt(st.session_state.docs)

    history_text = ""
    for msg in st.session_state.messages:
        role = msg["role"].upper()
        history_text += f"{role}: {msg['content']}\n"

    final_prompt = (
        f"{system_prompt}\n\n"
        "Conversation so far:\n"
        f"{history_text}\n"
        "ASSISTANT:"
    )

    # generate + show assistant response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            response = llm.invoke(final_prompt).content
        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})

