# os is used to access environment variables from the system
import os

# dotenv allows loading variables from a .env file
# This keeps sensitive information like API keys out of the code
from dotenv import load_dotenv


# Load environment variables from the .env file
load_dotenv()


# Retrieve the HuggingFace API key from the environment
# This key is used to authenticate requests to the HuggingFace Inference API
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY")


# Large Language Model used for generating answers
# Mistral-7B-Instruct is a strong open-source instruction-following model
LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"


# Embedding model used to convert text chunks into vector representations
# These vectors are stored in FAISS for semantic similarity search
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"