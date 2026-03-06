# PDF RAG Chatbot

A production-ready **Retrieval Augmented Generation (RAG)** chatbot that allows users to upload PDF documents and interact with them using natural language queries.

The system combines **semantic search, vector databases, and large language models** to generate context-aware answers directly from uploaded documents.

---

# Features

## Level 1 – Core RAG Pipeline
- PDF document parsing
- Document chunking
- Semantic vector embeddings
- Similarity-based document retrieval

These components form the foundation of the Retrieval Augmented Generation pipeline.

---

## Level 2 – Scalable Architecture
- Modular project structure
- LangChain-based pipeline
- Environment-based configuration using `.env`

This ensures the system is **maintainable and easy to extend**.

---

## Level 3 – Conversational Intelligence
- Conversational memory using `ConversationBufferMemory`
- Follow-up question handling
- Context-aware multi-turn dialogue

Users can ask **sequential questions without repeating context**.

---

## Level 4 – Document-Aware Retrieval
- Metadata tagging for document chunks
- Multi-document filtering
- Source attribution with page references

This enables the system to **trace answers back to the original document and page**.

---

## Level 5 – Intelligent Document Reasoning
- Internal document header extraction
- Section-aware reasoning
- Improved retrieval for structured documents

The chatbot can identify and reason about document sections such as:

- Introduction
- Methodology
- Results
- Conclusion

This improves accuracy for questions like:

> "Summarize the conclusion of the paper."

---

# System Architecture
