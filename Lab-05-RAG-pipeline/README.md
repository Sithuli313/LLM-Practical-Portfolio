# Lab 05: Retrieval-Augmented Generation (RAG) Pipeline

## 1. Laboratory Session
**Module:** PUSL3205 Large Language Models and Generative AI  
**Lab:** 05 - Grounding LLMs with External Knowledge (RAG)

## 2. Objective
To design and implement a Retrieval-Augmented Generation (RAG) application that allows users to upload university PDF documents and ask questions. The system uses vector embeddings and an LLM to generate grounded answers, reducing hallucinations.

## 3. Tasks and Implementation
- **Environment Setup:** Installed required libraries including `langchain`, `chromadb`, `streamlit`, `pymupdf` and `langchain-groq` in Google Colab.
- **Ingestion Pipeline (`ingest.py`):** Loaded the university handbook PDF using `PyMuPDFLoader`, split it using `RecursiveCharacterTextSplitter` (chunk size 500, overlap 50) and stored the vector embeddings in ChromaDB.
- **RAG Pipeline:** Configured a retriever (top-k=3) and connected it to the Groq API (Model: `openai/gpt-oss-20b`) using LangChain's classic `create_retrieval_chain` to ensure accurate context injection.
- **Web Interface (`app.py`):** Built a Streamlit UI that allows users to dynamically upload a PDF and ask questions. The code is included in the repository for local execution.

## 4. Results and Evidence

### RAG Pipeline Backend Test
![RAG Query](screenshots/rag_query.png)
*Observation: The backend LangChain pipeline successfully retrieved the correct chunk regarding the Advanced Mathematics module (MA201.3) from the PDF and the LLM generated a concise answer based strictly on the retrieved context.*

### Architecture
1. **Ingest:** PDF -> Text Splitter -> HuggingFace Embeddings -> ChromaDB.
2. **Retrieve:** User Query -> ChromaDB Similarity Search.
3. **Generate:** Retrieved Context + Query -> Groq LLM -> Final Answer.

## 5. Observations and Reflection
- **RAG vs Base LLM:** Without RAG, the LLM would hallucinate when asked about specific university rules or module codes. With RAG, the answer is grounded in factual evidence extracted directly from the PDF.
- **Challenges:** Managing chunk sizes was a critical learning point. If chunks are too small, they lose context. If they are too large, the LLM gets confused by irrelevant information. Additionally, I had to update the pipeline to use the newer `openai/gpt-oss-20b` model after the older Llama 3.1 model was deprecated by Groq. 
- **Task Requirement (Upload PDFs):** The Streamlit code (`app.py`) implements dynamic file uploading. Users can upload their own syllabi or handbooks and the app temporarily constructs a ChromaDB instance in memory to answer questions in real-time.

## 6. Learning Outcomes
- Mastered the 4 steps of RAG: Indexing, Retrieval, Augmentation and Generation.
- Gained hands on experience with LangChain, ChromaDB and Streamlit.
- Understood how to prevent hallucinations by providing LLMs with external context.
