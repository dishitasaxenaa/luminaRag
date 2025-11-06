"""
Production-Ready RAG System with FastAPI + GroqCloud
Supports PDFs, URLs, and text notes with source citations
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl
from typing import List, Optional
import os
import tempfile
import shutil
from pathlib import Path
import uvicorn

# LangChain imports
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

# Configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
VECTOR_STORE_PATH = "faiss_index"
UPLOAD_DIR = "uploads"

# Ensure directories exist
Path(UPLOAD_DIR).mkdir(exist_ok=True)

app = FastAPI(
    title="RAG System API",
    description="Production-ready RAG system for PDFs, URLs, and text notes",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class URLInput(BaseModel):
    url: HttpUrl
    title: Optional[str] = None

class TextNoteInput(BaseModel):
    content: str
    title: Optional[str] = None

class QueryInput(BaseModel):
    question: str
    k: int = 6

class SourceInfo(BaseModel):
    content: str
    source: str
    page: Optional[int] = None

class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceInfo]
    question: str

# Global variables
vector_store = None
embeddings = None
llm = None

# Custom prompt template
RAG_PROMPT_TEMPLATE = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context:
{context}

Question: {question}

Instructions:
- Provide a detailed, accurate answer based ONLY on the context above
- If the context doesn't contain relevant information, clearly state that
- Be concise but comprehensive
- Cite specific sources when possible

Answer:"""

def initialize_components():
    """Initialize embeddings and LLM"""
    global embeddings, llm
    
    if not GROQ_API_KEY:
        raise ValueError("GROQ_API_KEY environment variable not set")
    
    # Initialize embeddings (using HuggingFace for nomic-embed-text)
    # Note: GroqCloud doesn't provide embeddings API, so we use local embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="nomic-ai/nomic-embed-text-v1.5",
        model_kwargs={'device': 'cpu', 'trust_remote_code': True}
    )
    
    # Initialize Groq LLM
    try:
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name="llama3-70b-8192",
            temperature=0.1,
            max_tokens=1024
        )
    except Exception as e:
        print(f"Failed to initialize llama3-70b-8192, falling back to mixtral: {e}")
        llm = ChatGroq(
            groq_api_key=GROQ_API_KEY,
            model_name="mixtral-8x7b-32768",
            temperature=0.1,
            max_tokens=1024
        )

def load_vector_store():
    """Load existing vector store from disk"""
    global vector_store, embeddings
    
    if embeddings is None:
        initialize_components()
    
    if Path(VECTOR_STORE_PATH).exists():
        try:
            vector_store = FAISS.load_local(
                VECTOR_STORE_PATH, 
                embeddings,
                allow_dangerous_deserialization=True
            )
            print("✓ Loaded existing vector store")
        except Exception as e:
            print(f"Warning: Could not load vector store: {e}")
            vector_store = None

def save_vector_store():
    """Save vector store to disk"""
    if vector_store is not None:
        vector_store.save_local(VECTOR_STORE_PATH)
        print("✓ Vector store saved to disk")

def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into chunks"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    return text_splitter.split_documents(documents)

def add_to_vector_store(documents: List[Document]):
    """Add documents to vector store"""
    global vector_store, embeddings
    
    if embeddings is None:
        initialize_components()
    
    chunks = chunk_documents(documents)
    
    if vector_store is None:
        vector_store = FAISS.from_documents(chunks, embeddings)
    else:
        vector_store.add_documents(chunks)
    
    save_vector_store()
    return len(chunks)

@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    initialize_components()
    load_vector_store()

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "RAG System API",
        "documents_indexed": vector_store.index.ntotal if vector_store else 0
    }

@app.post("/upload/pdf", response_model=dict)
async def upload_pdf(file: UploadFile = File(...)):
    """Upload and process a PDF file"""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(400, "Only PDF files are allowed")
    
    try:
        # Save uploaded file temporarily
        temp_path = Path(UPLOAD_DIR) / file.filename
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        
        # Load and process PDF
        loader = PyPDFLoader(str(temp_path))
        documents = loader.load()
        
        # Add metadata
        for doc in documents:
            doc.metadata["source"] = file.filename
            doc.metadata["type"] = "pdf"
        
        # Add to vector store
        num_chunks = add_to_vector_store(documents)
        
        return {
            "status": "success",
            "filename": file.filename,
            "pages": len(documents),
            "chunks_created": num_chunks
        }
    
    except Exception as e:
        raise HTTPException(500, f"Error processing PDF: {str(e)}")

@app.post("/upload/url", response_model=dict)
async def upload_url(data: URLInput):
    """Scrape and process a URL"""
    try:
        # Load web content
        loader = WebBaseLoader(str(data.url))
        documents = loader.load()
        
        # Add metadata
        title = data.title or str(data.url)
        for doc in documents:
            doc.metadata["source"] = str(data.url)
            doc.metadata["title"] = title
            doc.metadata["type"] = "url"
        
        # Add to vector store
        num_chunks = add_to_vector_store(documents)
        
        return {
            "status": "success",
            "url": str(data.url),
            "title": title,
            "chunks_created": num_chunks
        }
    
    except Exception as e:
        raise HTTPException(500, f"Error processing URL: {str(e)}")

@app.post("/upload/note", response_model=dict)
async def upload_note(data: TextNoteInput):
    """Add a text note"""
    try:
        # Create document from text
        title = data.title or "Text Note"
        doc = Document(
            page_content=data.content,
            metadata={
                "source": title,
                "type": "note"
            }
        )
        
        # Add to vector store
        num_chunks = add_to_vector_store([doc])
        
        return {
            "status": "success",
            "title": title,
            "chunks_created": num_chunks
        }
    
    except Exception as e:
        raise HTTPException(500, f"Error processing note: {str(e)}")

@app.post("/query", response_model=QueryResponse)
async def query(data: QueryInput):
    """Query the RAG system"""
    if vector_store is None:
        raise HTTPException(400, "No documents indexed yet. Please upload documents first.")
    
    if llm is None:
        initialize_components()
    
    try:
        # Create custom prompt
        prompt = PromptTemplate(
            template=RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )
        
        # Create retrieval QA chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vector_store.as_retriever(
                search_kwargs={"k": data.k}
            ),
            return_source_documents=True,
            chain_type_kwargs={"prompt": prompt}
        )
        
        # Run query
        result = qa_chain.invoke({"query": data.question})
        
        # Format sources
        sources = []
        for doc in result.get("source_documents", []):
            sources.append(SourceInfo(
                content=doc.page_content[:300] + "..." if len(doc.page_content) > 300 else doc.page_content,
                source=doc.metadata.get("source", "Unknown"),
                page=doc.metadata.get("page")
            ))
        
        return QueryResponse(
            answer=result["result"],
            sources=sources,
            question=data.question
        )
    
    except Exception as e:
        raise HTTPException(500, f"Error processing query: {str(e)}")

@app.get("/stats")
async def get_stats():
    """Get system statistics"""
    return {
        "total_vectors": vector_store.index.ntotal if vector_store else 0,
        "vector_store_exists": vector_store is not None,
        "llm_model": llm.model_name if llm else None
    }

@app.delete("/reset")
async def reset_system():
    """Reset the entire system (delete all indexed documents)"""
    global vector_store
    
    try:
        # Remove vector store
        if Path(VECTOR_STORE_PATH).exists():
            shutil.rmtree(VECTOR_STORE_PATH)
        
        # Remove uploads
        if Path(UPLOAD_DIR).exists():
            shutil.rmtree(UPLOAD_DIR)
            Path(UPLOAD_DIR).mkdir(exist_ok=True)
        
        vector_store = None
        
        return {"status": "success", "message": "System reset complete"}
    
    except Exception as e:
        raise HTTPException(500, f"Error resetting system: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)