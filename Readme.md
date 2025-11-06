Production-Ready RAG System
A complete Retrieval-Augmented Generation (RAG) system built with FastAPI, GroqCloud, and FAISS for intelligent document querying with source citations.

🚀 Features
Multi-format Support: PDFs, web URLs, and text notes
Production-Ready: FastAPI with auto-generated Swagger docs
Groq-Powered: Lightning-fast LLM inference with llama3-70b-8192
Accurate Retrieval: FAISS vector store with persistent storage
Source Citations: Every answer includes relevant source documents
RESTful API: Complete CRUD operations with proper error handling
Docker Support: Easy deployment with Docker and Docker Compose
📋 Requirements
Python 3.11+
Groq API Key (get one at https://console.groq.com/keys)
4GB+ RAM recommended
🛠️ Installation
Option 1: Docker (Recommended)
bash
# Clone or create project directory
mkdir rag-system && cd rag-system

# Copy all provided files (main.py, requirements.txt, Dockerfile, etc.)

# Create .env file
cp .env.example .env
# Edit .env and add your GROQ_API_KEY

# Build and run
docker-compose up -d

# Check logs
docker-compose logs -f
Option 2: Local Installation
bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set environment variable
export GROQ_API_KEY="your_groq_api_key_here"

# Run the server
python main.py
🔧 Configuration
Environment Variables
GROQ_API_KEY: Your Groq API key (required)
Models Used
Embeddings: nomic-embed-text-v1.5 (via HuggingFace)
LLM: llama3-70b-8192 (fallback to mixtral-8x7b-32768)
Vector Store Settings
Chunk Size: 1000 characters
Chunk Overlap: 200 characters
Default Retrieval: Top 6 sources (configurable per query)
📡 API Endpoints
Health Check
bash
GET /
Upload PDF
bash
POST /upload/pdf
Content-Type: multipart/form-data

file: <PDF file>
Example:

bash
curl -X POST "http://localhost:8000/upload/pdf" \
  -F "file=@document.pdf"
Upload URL
bash
POST /upload/url
Content-Type: application/json

{
  "url": "https://example.com/article",
  "title": "Optional Title"
}
Example:

bash
curl -X POST "http://localhost:8000/upload/url" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://en.wikipedia.org/wiki/Python_(programming_language)"}'
Upload Text Note
bash
POST /upload/note
Content-Type: application/json

{
  "content": "Your text content here",
  "title": "Optional Title"
}
Example:

bash
curl -X POST "http://localhost:8000/upload/note" \
  -H "Content-Type: application/json" \
  -d '{"content": "Python is a programming language...", "title": "Python Notes"}'
Query
bash
POST /query
Content-Type: application/json

{
  "question": "What is Python?",
  "k": 6
}
Example:

bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Python?", "k": 6}'
Response:

json
{
  "answer": "Python is a high-level, interpreted programming language...",
  "sources": [
    {
      "content": "Python was created by Guido van Rossum...",
      "source": "Python Notes",
      "page": null
    }
  ],
  "question": "What is Python?"
}
Get Statistics
bash
GET /stats
Reset System
bash
DELETE /reset
⚠️ This deletes all indexed documents and uploaded files.

🧪 Testing
Using Swagger UI
Open http://localhost:8000/docs
Try out endpoints interactively
View auto-generated documentation
Using Test Script
bash
python test_client.py
Manual Testing with curl
Upload a note:

bash
curl -X POST "http://localhost:8000/upload/note" \
  -H "Content-Type: application/json" \
  -d '{
    "content": "FastAPI is a modern web framework for Python",
    "title": "FastAPI Info"
  }'
Query:

bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is FastAPI?",
    "k": 3
  }'
🏗️ Architecture
┌─────────────┐
│   Client    │
└──────┬──────┘
       │ HTTP/JSON
       ▼
┌─────────────────────────────────┐
│        FastAPI Server           │
├─────────────────────────────────┤
│  • PDF/URL/Text Upload          │
│  • Document Processing          │
│  • Query Handling               │
└──────┬──────────────────┬───────┘
       │                  │
       ▼                  ▼
┌─────────────┐    ┌─────────────┐
│    FAISS    │    │  Groq LLM   │
│ Vector Store│    │ llama3-70b  │
└─────────────┘    └─────────────┘
Components
Document Processing Pipeline
PyPDFLoader for PDFs
WebBaseLoader for URLs (with HTML cleaning)
Plain text for notes
RecursiveCharacterTextSplitter for chunking
Vector Storage
FAISS in-memory index
Persistent disk storage
Automatic save on upload
Retrieval System
Semantic search using embeddings
Top-k retrieval (configurable)
Source document tracking
LLM Chain
RetrievalQA with "stuff" chain type
Custom prompt template
Source citation in responses
🔐 Security Considerations
API key stored as environment variable
Input validation with Pydantic models
File type restrictions for uploads
CORS enabled (configure for production)
No authentication (add JWT/OAuth for production)
🚀 Production Deployment
Using Docker in Production
bash
# Build production image
docker build -t rag-system:prod .

# Run with production settings
docker run -d \
  -p 8000:8000 \
  -e GROQ_API_KEY="your_key" \
  -v $(pwd)/uploads:/app/uploads \
  -v $(pwd)/faiss_index:/app/faiss_index \
  --restart unless-stopped \
  rag-system:prod
Recommended Production Enhancements
Add Authentication: Implement JWT or API key authentication
Rate Limiting: Use slowapi or nginx rate limiting
Monitoring: Add Prometheus metrics and logging
Database: Move metadata to PostgreSQL
Caching: Add Redis for query caching
Load Balancing: Use nginx for multiple instances
HTTPS: Configure SSL/TLS certificates
📊 Performance Tips
Embeddings: First run downloads the model (~1GB)
Vector Store: Loads at startup, takes ~1-5s depending on size
Queries: Sub-second response times with Groq
Scaling: Use multiple workers with Gunicorn
🐛 Troubleshooting
"GROQ_API_KEY not set"
bash
export GROQ_API_KEY="your_key_here"
# or add to .env file
"Could not load vector store"
Normal on first run
Vector store created after first upload
"Model download stuck"
HuggingFace downloads on first run
Check internet connection
May take 5-10 minutes initially
Out of memory
Reduce chunk size in code
Use smaller embedding model
Increase Docker memory limit
📝 License
MIT License - feel free to use in commercial projects

🤝 Contributing
Contributions welcome! Please test thoroughly before submitting PRs.

📞 Support
For issues with:

Groq API: https://console.groq.com/docs
FastAPI: https://fastapi.tiangolo.com
LangChain: https://python.langchain.com
🎯 Roadmap
 Add authentication and user management
 Support for more document formats (DOCX, TXT, MD)
 Multi-tenancy support
 Advanced query filters
 Conversation history and context
 Real-time websocket for streaming responses
 Admin dashboard
 Export functionality
Built with ❤️ using FastAPI, LangChain, and GroqCloud

