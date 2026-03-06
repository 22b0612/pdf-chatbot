# ChatHuggingFace and HuggingFaceEndpoint allow us to call HuggingFace hosted LLMs
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# ConversationalRetrievalChain combines retrieval + LLM for RAG-based QA
from langchain.chains import ConversationalRetrievalChain

# ConversationBufferMemory stores previous messages so the chatbot remembers context
from langchain.memory import ConversationBufferMemory

# PromptTemplate allows us to control how the LLM receives instructions
from langchain.prompts import PromptTemplate

# Configuration variables for model name and API key
from config import HUGGINGFACE_API_KEY, LLM_MODEL

# Tool used to extract document headers (used internally for better reasoning)
from tools import extract_headers


class HFRAGBot:

    def __init__(self, vectorstore):

        # Store the FAISS vector database created from PDF chunks
        self.vectorstore = vectorstore

        # Extract document headers internally
        # This helps the model understand the structure of the document (sections, headings)
        docs = list(self.vectorstore.docstore._dict.values())
        headers = extract_headers(docs)

        # Limit headers to the first 20 to avoid overly long prompts
        headers_text = "\n".join(headers[:20])

        # Configure the HuggingFace inference endpoint
        # This connects our app to the hosted LLM
        endpoint = HuggingFaceEndpoint(
            repo_id=LLM_MODEL,
            temperature=0.1,
            huggingfacehub_api_token=HUGGINGFACE_API_KEY,
        )

        # Wrap the endpoint in a chat-compatible interface
        llm = ChatHuggingFace(llm=endpoint)

        # Memory stores the conversation history
        # This enables follow-up questions and contextual conversations
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True,
            output_key="answer"
        )

        # Prompt template used to guide the LLM when answering questions
        # It includes document headers so the model can reason about sections
        prompt_template = f"""
You are an intelligent AI assistant answering questions about uploaded PDFs.

The document contains the following sections:

{headers_text}

Rules:
1. Use ONLY the provided context.
2. Do NOT hallucinate or invent information.
3. If the answer is not found say:
"I cannot find this information in the document."

Agent reasoning rules:
- If the question refers to a section (Conclusion, Results, Discussion), search for that header.
- If a section is missing, try synonyms.
- If still not found, check the final pages of the document.

Context:
{{context}}

Question:
{{question}}

Answer clearly and concisely.
"""

        # Create the prompt template used by the chain
        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        # Create the Conversational Retrieval Chain (RAG pipeline)
        # This retrieves relevant chunks from FAISS and feeds them to the LLM
        self.chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=self.vectorstore.as_retriever(
                search_type="mmr",  # MMR improves diversity of retrieved chunks
                search_kwargs={"k": 8}  # Retrieve top 8 relevant chunks
            ),
            memory=self.memory,
            combine_docs_chain_kwargs={"prompt": prompt},
            return_source_documents=True
        )

    def ask(self, query):

        # Detect if the user explicitly references a specific document
        # Example: "In the Transformer paper..."
        filters = None

        for doc in self.vectorstore.docstore._dict.values():
            name = doc.metadata.get("document_name", "").lower()

            if name and name.split(".")[0] in query.lower():
                filters = {"document_name": name}

        # If a document reference is detected, restrict retrieval to that document
        if filters:
            retriever = self.vectorstore.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 4,
                    "filter": filters
                }
            )
            self.chain.retriever = retriever

        # Run the RAG chain to generate an answer
        result = self.chain({"question": query})

        # Extract the generated answer
        answer = result["answer"]

        # Extract source documents used for the answer
        sources = result["source_documents"]

        return answer, sources