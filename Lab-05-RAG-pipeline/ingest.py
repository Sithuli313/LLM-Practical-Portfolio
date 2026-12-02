import os
import glob
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

def ingest_documents(data_folder="./data", persist_directory="./chroma_db"):
    # 1. Load all PDFs from the data folder
    pdf_files = glob.glob(os.path.join(data_folder, "*.pdf"))
    
    if not pdf_files:
        print(f"No PDF files found in the '{data_folder}' folder. Please add some PDFs.")
        return

    docs = []
    for file_path in pdf_files:
        print(f"Loading: {file_path}")
        loader = PyMuPDFLoader(file_path)
        docs.extend(loader.load())
    
    print(f"Loaded {len(docs)} pages in total.")
    
    # 2. Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} text chunks.")
    
    # 3. Initialize the Embedding Model (Using HuggingFace for local use)
    # Note: If you are using Ollama locally, change this to OllamaEmbeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # 4. Create and persist the Vector Store (ChromaDB)
    print("Building vector database...")
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    print(f"Vector database created and saved to '{persist_directory}' successfully!")

if __name__ == "__main__":
    # Ensure the data folder exists
    if not os.path.exists("./data"):
        os.makedirs("./data")
        print("Created a 'data' folder. Please put your PDF files inside it and run again.")
    else:
        ingest_documents()
