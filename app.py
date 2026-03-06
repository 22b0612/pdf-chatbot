# Streamlit is used to build the web interface for the chatbot
import streamlit as st

# os is used for file handling (creating folders, saving PDFs)
import os

# Import helper modules responsible for PDF processing and RAG pipeline
from pdf_loader import load_and_split_pdfs
from vector_store import create_vector_store
from rag_engine import HFRAGBot
from tools import extract_headers


# ------------------------------------------------
# PAGE CONFIG
# ------------------------------------------------
# Configure Streamlit page settings (title, icon, layout)

st.set_page_config(
    page_title="AI PDF Intelligence",
    page_icon="🤖",
    layout="wide"
)


# ------------------------------------------------
# BACKGROUND + UI STYLING
# ------------------------------------------------
# Custom CSS styling to improve UI appearance
# Adds a galaxy background and styled chat bubbles

st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
background-image:
linear-gradient(rgba(5,10,25,0.92), rgba(5,10,25,0.92)),
url("https://images.unsplash.com/photo-1462331940025-496dfbfc7564");
background-size: cover;
background-position: center;
background-attachment: fixed;
}

.main{
background: transparent;
}

section[data-testid="stSidebar"]{
background: rgba(10,15,35,0.95);
}

.user-msg{
background: linear-gradient(135deg,#4e8cff,#6fb1ff);
padding:14px;
border-radius:16px;
margin-bottom:12px;
color:white;
}

.bot-msg{
background: rgba(20,30,60,0.92);
padding:14px;
border-radius:16px;
margin-bottom:12px;
color:white;
}

h1,h2,h3,h4,p,label,span{
color:white !important;
}

textarea{
color:white !important;
}

</style>
""", unsafe_allow_html=True)


# ------------------------------------------------
# TITLE
# ------------------------------------------------
# Main application title and description

st.markdown(
"""
<h1 style='text-align:center;font-size:55px'>
🤖 AI PDF Intelligence
</h1>
""",
unsafe_allow_html=True
)

st.markdown(
"<p style='text-align:center;font-size:18px'>Upload PDFs and chat with your documents using AI</p>",
unsafe_allow_html=True
)


# ------------------------------------------------
# SESSION STATE
# ------------------------------------------------
# Streamlit session state keeps data persistent across interactions
# This allows the chatbot to remember conversations

if "conversations" not in st.session_state:
    st.session_state.conversations = {"Chat 1": []}

if "current_chat" not in st.session_state:
    st.session_state.current_chat = "Chat 1"

# Stores the initialized chatbot instance
if "chatbot" not in st.session_state:
    st.session_state.chatbot = None


# ------------------------------------------------
# SIDEBAR
# ------------------------------------------------
# Sidebar allows users to upload PDF documents

st.sidebar.title("📂 Upload Documents")

uploaded_files = st.sidebar.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True
)


# ------------------------------------------------
# PROCESS PDFS
# ------------------------------------------------
# When files are uploaded:
# 1. Save them locally
# 2. Load and split the documents
# 3. Build the vector database
# 4. Initialize the RAG chatbot

if uploaded_files:

    pdf_paths = []

    # Create a folder to store uploaded PDFs
    os.makedirs("data", exist_ok=True)

    for file in uploaded_files:

        # Save uploaded file locally
        path = f"data/{file.name}"

        with open(path, "wb") as f:
            f.write(file.read())

        pdf_paths.append(path)

    with st.spinner("🔎 Processing documents..."):

        # Load PDFs and split into chunks for retrieval
        docs = load_and_split_pdfs(pdf_paths)

        # Extract document headers (used internally for agent reasoning)
        headers = extract_headers(docs)

        # Create FAISS vector database from document chunks
        vector_db = create_vector_store(docs)

        # Initialize the RAG chatbot
        st.session_state.chatbot = HFRAGBot(vector_db)

    st.sidebar.success("✅ Documents processed successfully!")

    headers = extract_headers(docs)


# ------------------------------------------------
# CONVERSATION HISTORY
# ------------------------------------------------
# Sidebar chat list allows switching between conversations

st.sidebar.markdown("## 💬 Conversations")

for chat in st.session_state.conversations.keys():

    if st.sidebar.button(chat):
        st.session_state.current_chat = chat


# Button to create a new chat session
if st.sidebar.button("🆕 New Chat"):

    new_chat = f"Chat {len(st.session_state.conversations)+1}"

    st.session_state.conversations[new_chat] = []

    st.session_state.current_chat = new_chat


# ------------------------------------------------
# DISPLAY CHAT
# ------------------------------------------------
# Display all previous messages from the selected conversation

messages = st.session_state.conversations[st.session_state.current_chat]

for msg in messages:

    if msg["role"] == "user":

        st.markdown(
            f"<div class='user-msg'>🧑‍💻 {msg['content']}</div>",
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"<div class='bot-msg'>🤖 {msg['content']}</div>",
            unsafe_allow_html=True
        )


# ------------------------------------------------
# CHAT INPUT
# ------------------------------------------------
# Input box for user questions

prompt = st.chat_input("Ask a question about the PDFs...")


# ------------------------------------------------
# HANDLE QUERY
# ------------------------------------------------
# When a user asks a question:
# 1. Add it to chat history
# 2. Send it to the RAG chatbot
# 3. Display the AI response and sources

if prompt:

    messages.append({
        "role": "user",
        "content": prompt
    })

    st.markdown(
        f"<div class='user-msg'>🧑‍💻 {prompt}</div>",
        unsafe_allow_html=True
    )

    bot = st.session_state.chatbot

    if bot is None:

        st.warning("⚠ Please upload PDFs first")

    else:

        with st.spinner("🤖 Thinking..."):

            # Ask the RAG system to generate an answer
            answer, sources = bot.ask(prompt)

        st.markdown(
            f"<div class='bot-msg'>🤖 {answer}</div>",
            unsafe_allow_html=True
        )

        # Display document sources used to generate the answer
        if sources:

            st.markdown("### 📚 Sources")

            for s in sources:

                st.write(
                    f"📄 {s.metadata['document_name']} | Page {s.metadata.get('page','')}"
                )

        # Save AI response to conversation history
        messages.append({
            "role": "assistant",
            "content": answer
        })