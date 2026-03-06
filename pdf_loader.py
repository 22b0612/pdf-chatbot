# PyPDFLoader is used to read and extract text from PDF files
from langchain_community.document_loaders import PyPDFLoader

# RecursiveCharacterTextSplitter breaks large documents into smaller chunks
# This is important for efficient retrieval in RAG systems
from langchain.text_splitter import RecursiveCharacterTextSplitter


def load_and_split_pdfs(pdf_paths):

    # This list will store all loaded documents from all PDFs
    documents = []

    # Iterate through each uploaded PDF file path
    for path in pdf_paths:

        # Load the PDF and extract text page by page
        loader = PyPDFLoader(path)
        docs = loader.load()

        # Add metadata to each document chunk indicating the source PDF
        # This helps later when displaying sources in the chatbot
        for d in docs:
            d.metadata["document_name"] = path.split("/")[-1]

        # Add the loaded documents to the overall list
        documents.extend(docs)

    # Split documents into smaller overlapping chunks
    # Smaller chunks improve retrieval accuracy in vector search
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,   # Maximum characters per chunk
        chunk_overlap=150 # Overlap helps preserve context between chunks
    )

    # Return the split document chunks
    return splitter.split_documents(documents)