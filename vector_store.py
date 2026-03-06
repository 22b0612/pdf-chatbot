# HuggingFaceEmbeddings converts text chunks into vector embeddings
# These embeddings allow semantic similarity search
from langchain_huggingface import HuggingFaceEmbeddings

# FAISS is a fast vector database used to store and search embeddings
from langchain_community.vectorstores import FAISS

# Import the embedding model configuration
from config import EMBEDDING_MODEL


def create_vector_store(documents):

    # Initialize the embedding model
    # This model converts text into numerical vector representations
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Create a FAISS vector database from the document chunks
    # Each chunk is embedded and stored for fast similarity search
    db = FAISS.from_documents(documents, embeddings)

    # Return the vector store used by the RAG retriever
    return db