import streamlit as st
import faiss
import numpy as np
import io
import os
import hashlib

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq
from dotenv import load_dotenv


# =====================================================
# CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide"
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

CHUNK_SIZE = 700
CHUNK_OVERLAP = 100
TOP_K = 3


# =====================================================
# SESSION STATE
# =====================================================

DEFAULTS = {
    "messages": [],
    "chunks": None,
    "embeddings": None,
    "faiss_index": None,
    "processed_file_hash": None,
    "active_document_name": None,
    "uploader_version": 0,
    "upload_notice": None,
    "user_name": None,
    "awaiting_name": False,
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d1b, #101a35);
    color: #f1f5ff;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #141d3a, #10172d);
    border-right: 1px solid #29365d;
}

.main-header {
    text-align: center;
    padding: 12px 8px 22px 8px;
    border-bottom: 1px solid #29365d;
    margin-bottom: 25px;
}

.main-header h1 {
    color: #eaf1ff;
    font-size: 36px;
    margin-bottom: 4px;
}

.main-header p {
    color: #9caed1;
    margin-top: 0;
}

.document-card {
    background: rgba(35, 49, 85, 0.55);
    border: 1px solid #35466f;
    border-radius: 14px;
    padding: 17px;
    margin-top: 10px;
    margin-bottom: 15px;
}

.document-name {
    color: #eaf1ff;
    font-size: 16px;
    font-weight: 600;
    overflow-wrap: anywhere;
}

.document-status {
    color: #54e69a;
    font-size: 13px;
    margin-top: 8px;
}

.tips-card {
    background: rgba(35, 49, 85, 0.35);
    border: 1px solid #35466f;
    border-radius: 14px;
    padding: 17px;
    margin-top: 22px;
    color: #d7e1f7;
}

.tips-card h4 {
    color: #ffc65c;
    margin-top: 0;
}

.tips-card p {
    margin-bottom: 9px;
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# PDF EXTRACTION
# =====================================================

def extract_text_from_pdf(uploaded_file):
    try:
        pdf_reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))

        if pdf_reader.is_encrypted:
            st.error("Password-protected PDFs are not supported.")
            return None

        extracted_text = ""

        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                extracted_text += page_text + "\n"

        if not extracted_text.strip():
            st.error("No readable text found in this PDF.")
            return None

        return extracted_text

    except Exception as e:
        st.error(f"PDF extraction failed: {e}")
        return None


def validate_pdf(uploaded_file):
    if uploaded_file is None:
        return False

    if not uploaded_file.name.lower().endswith(".pdf"):
        st.error("Please upload a PDF file.")
        return False

    if uploaded_file.size == 0:
        st.error("The uploaded file is empty.")
        return False

    return True


# =====================================================
# TEXT CHUNKING
# =====================================================

def split_text_into_chunks(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# =====================================================
# EMBEDDING MODEL
# =====================================================

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(chunks):
    model = load_embedding_model()

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(embeddings, dtype="float32")


# =====================================================
# FAISS DATABASE
# =====================================================

def create_faiss_index(embeddings):
    embeddings = np.asarray(embeddings, dtype="float32")
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


# =====================================================
# RETRIEVAL
# =====================================================

def retrieve_relevant_chunks(question, index, chunks, top_k=TOP_K):
    if index is None or index.ntotal == 0:
        return []

    model = load_embedding_model()

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(question_embedding, dtype="float32")
    k = min(top_k, index.ntotal)

    distances, indices = index.search(question_embedding, k)

    return [
        chunks[i]
        for i in indices[0]
        if i >= 0
    ]


# =====================================================
# GROQ LLM
# =====================================================

def generate_answer(question, retrieved_chunks):
    if not GROQ_API_KEY:
        raise ValueError("Groq API key not found. Check your .env file.")

    if not retrieved_chunks:
        return "Relevant information was not found in the uploaded document."

    client = Groq(api_key=GROQ_API_KEY)
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are a helpful PDF-based RAG assistant.

Answer the user's question using ONLY the document context below.
Do not use outside knowledge and do not invent information.
If the answer is not present in the context, say:
"The information is not available in the uploaded document."

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content or (
        "I couldn't generate an answer. Please try again."
    )


# =====================================================
# DOCUMENT MANAGEMENT
# =====================================================

def clear_document():
    st.session_state.chunks = None
    st.session_state.embeddings = None
    st.session_state.faiss_index = None
    st.session_state.processed_file_hash = None
    st.session_state.active_document_name = None
    st.session_state.messages = []
    st.session_state.upload_notice = None
    st.session_state.uploader_version += 1

    # Keep the user's name when a PDF is deleted/replaced.
    st.session_state.awaiting_name = False


def process_uploaded_document(uploaded_file):
    file_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

    if file_hash == st.session_state.processed_file_hash:
        return

    extracted_text = extract_text_from_pdf(uploaded_file)

    if not extracted_text:
        return

    try:
        chunks = split_text_into_chunks(extracted_text)

        if not chunks:
            st.error("No text chunks could be created from this PDF.")
            return

        with st.spinner("Processing your PDF..."):
            embeddings = generate_embeddings(chunks)
            index = create_faiss_index(embeddings)

        st.session_state.chunks = chunks
        st.session_state.embeddings = embeddings
        st.session_state.faiss_index = index
        st.session_state.processed_file_hash = file_hash
        st.session_state.active_document_name = uploaded_file.name

        # A new document starts a fresh document conversation.
        st.session_state.messages = []

        st.session_state.upload_notice = {
            "success": f"Successfully uploaded: {uploaded_file.name}",
            "chunks": f"Total chunks created: {len(chunks)}"
        }

        st.rerun()

    except Exception as e:
        st.error(f"Document processing failed: {e}")


# =====================================================
# GREETING AND NAME HANDLING
# =====================================================

def is_greeting(message):
    cleaned = message.lower().strip()
    greeting_words = {
        "hi", "hello", "hey", "hii", "hiii",
        "good morning", "good afternoon", "good evening",
        "vanakkam"
    }
    return cleaned in greeting_words or cleaned in {
        "hi there", "hello there", "hey there"
    }


def extract_name(message):
    """Extract a name from simple introductions such as 'I'm Arun'."""
    import re

    patterns = [
        r"\bmy name is\s+([A-Za-z][A-Za-z .'-]{0,39})",
        r"\bi am\s+([A-Za-z][A-Za-z .'-]{0,39})",
        r"\bi'm\s+([A-Za-z][A-Za-z .'-]{0,39})",
        r"\bcall me\s+([A-Za-z][A-Za-z .'-]{0,39})",
    ]

    for pattern in patterns:
        match = re.search(pattern, message.strip(), flags=re.IGNORECASE)
        if match:
            return match.group(1).strip(" .,!?:;")

    return None


def handle_greeting_and_name(user_message):
    """
    Return a reply for greetings/name setup.
    Return None when the message should go to normal RAG processing.
    """
    if st.session_state.awaiting_name:
        name = user_message.strip().strip(" .,!?:;")

        if len(name) > 40 or not name or len(name.split()) > 3:
            return "Please tell me a short name (up to 3 words)."

        st.session_state.user_name = name
        st.session_state.awaiting_name = False

        return (
            f"Nice to meet you, {name}! 😊 "
            "I'm your document assistant. Upload a PDF and ask me "
            "anything about its contents."
        )

    introduced_name = extract_name(user_message)

    if introduced_name:
        st.session_state.user_name = introduced_name
        return (
            f"Nice to meet you, {introduced_name}! 😊 "
            "I'm your document assistant. You can upload a PDF "
            "and ask me questions about it."
        )

    if is_greeting(user_message):
        if st.session_state.user_name:
            return (
                f"Hi {st.session_state.user_name}! 😊 "
                "How can I help you today?"
            )

        st.session_state.awaiting_name = True
        return "Hi! 👋 Welcome. What should I call you?"

    return None


# =====================================================
# SIDEBAR
# =====================================================

def show_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style="text-align:center; padding:15px 5px 25px 5px;">
            <div style="font-size:48px;">🤖</div>
            <h1 style="font-size:28px; margin:0; color:#eaf1ff;">
                RAG Chatbot
            </h1>
            <p style="color:#9caed1; font-size:14px;">
                Your Personal AI Document Assistant
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("### 📄 Current Document")

        if st.session_state.faiss_index is not None:
            st.markdown(
                f"""
                <div class="document-card">
                    <div class="document-name">
                        📑 {st.session_state.active_document_name}
                    </div>
                    <div class="document-status">● Document ready</div>
                    <p style="color:#b8c7e5; margin-bottom:0;">
                        Total chunks: {len(st.session_state.chunks)}
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            if st.button(
                "🗑️ Delete Document",
                use_container_width=True,
                key="delete_document"
            ):
                clear_document()
                st.rerun()

            if st.button(
                "🔄 Replace Document",
                use_container_width=True,
                key="replace_document"
            ):
                clear_document()
                st.rerun()

        else:
            uploaded_file = st.file_uploader(
                "Upload your PDF document",
                type=["pdf"],
                key=f"pdf_uploader_{st.session_state.uploader_version}"
            )

            if uploaded_file is not None and validate_pdf(uploaded_file):
                process_uploaded_document(uploaded_file)

        st.markdown("""
        <div class="tips-card">
            <h4>💡 Quick Tips</h4>
            <p>✅ Say hi to start a conversation</p>
            <p>✅ Upload a PDF to ask document questions</p>
            <p>✅ Delete or replace your document anytime</p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# MAIN CHAT PAGE
# =====================================================

def chat_page():
    show_sidebar()

    st.markdown("""
    <div class="main-header">
        <h1>🤖 RAG CHATBOT</h1>
        <p>Your Personal AI Document Assistant</p>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.upload_notice:
        st.success(st.session_state.upload_notice["success"])
        st.info(st.session_state.upload_notice["chunks"])
        st.session_state.upload_notice = None

    if st.session_state.active_document_name:
        st.caption(
            f"📄 Chatting with: {st.session_state.active_document_name}"
        )
    else:
        st.info("Upload a PDF from the left sidebar to ask document questions.")

    st.divider()

    # Display previous messages.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    # Exactly one chat input.
    user_question = st.chat_input(
        "Say hi or ask something about your document...",
        key="main_chat_input"
    )

    if not user_question:
        return

    # Display and save the user's message.
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.write(user_question)

    # Greetings and name introduction work even before a PDF is uploaded.
    greeting_reply = handle_greeting_and_name(user_question)

    if greeting_reply is not None:
        st.session_state.messages.append({
            "role": "assistant",
            "content": greeting_reply
        })

        with st.chat_message("assistant"):
            st.write(greeting_reply)

        st.rerun()

    # Non-greeting questions require an uploaded document.
    if st.session_state.faiss_index is None:
        reply = (
            "Please upload a PDF from the left sidebar first. "
            "You can also say hi and tell me your name."
        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply
        })

        with st.chat_message("assistant"):
            st.write(reply)

        st.rerun()

    # RAG question-answering.
    try:
        with st.chat_message("assistant"):
            with st.spinner("Searching your document and preparing an answer..."):
                retrieved_chunks = retrieve_relevant_chunks(
                    user_question,
                    st.session_state.faiss_index,
                    st.session_state.chunks,
                    top_k=TOP_K
                )

                answer = generate_answer(
                    user_question,
                    retrieved_chunks
                )

            st.write(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    except Exception as e:
        error_message = f"Something went wrong: {e}"

        with st.chat_message("assistant"):
            st.error(error_message)

        st.session_state.messages.append({
            "role": "assistant",
            "content": error_message
        })


# =====================================================
# RUN APPLICATION
# =====================================================

chat_page()
