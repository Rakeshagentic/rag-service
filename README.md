# RAG System - Advanced Retrieval Augmented Generation

A production-ready RAG (Retrieval Augmented Generation) system built with FastAPI, Streamlit, and LlamaIndex. Features advanced chunking with sentence window retrieval, in-memory vector database, and comprehensive NER extraction.

## Features

### 🔍 **Advanced RAG Pipeline**
- **Sentence Window Retrieval**: Uses LlamaIndex's advanced chunking with context windows
- **Question Rephrasing**: LLM-powered query enhancement for better search results
- **Semantic Search**: FAISS-powered vector similarity search
- **Intelligent Ranking**: Multi-factor scoring combining similarity, length, and metadata

### 🚀 **Production Ready**
- **FastAPI Backend**: High-performance async API with automatic documentation
- **Streamlit Frontend**: Interactive web interface for document upload and querying
- **In-Memory Database**: SQLite + FAISS for fast vector operations
- **Docker Support**: Complete containerization with docker-compose

### 🧠 **AI-Powered Features**
- **OpenAI Integration**: Uses GPT-4 for chat and text-embedding-ada-002 for embeddings
- **Named Entity Recognition**: SpaCy-powered entity extraction and metadata enrichment
- **Multi-format Support**: PDF and text document processing
- **Citation Generation**: Automatic source attribution with similarity scores

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Streamlit UI  │───▶│   FastAPI API    │───▶│   Vector DB     │
│                 │    │                  │    │  (SQLite +     │
│ - File Upload   │    │ - Document       │    │   FAISS)       │
│ - Q&A Interface │    │   Ingestion      │    │                │
│ - Results View  │    │ - Semantic       │    │ - Chunks       │
└─────────────────┘    │   Search         │    │ - Embeddings   │
                       │ - Response       │    │ - Metadata     │
                       │   Generation     │    │ - Q&A Pairs    │
                       └──────────────────┘    └─────────────────┘
                                │
                         ┌──────▼──────┐
                         │  OpenAI API │
                         │             │
                         │ - GPT-4     │
                         │ - Embedding │
                         └─────────────┘
```

## Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone <repository-url>
cd rag_project

# Copy environment template
cp .env.example .env

# Edit .env with your OpenAI API key
OPENAI_API_KEY=your_openai_api_key_here
```

### 2. Using Docker (Recommended)

```bash
# Build and run with docker-compose
docker-compose up --build

# Access the application
# API: http://localhost:8000
# UI: http://localhost:8501
# API Docs: http://localhost:8000/docs
```

### 3. Local Development

```bash
# Install dependencies
pip install -r requirements.txt

# Install spaCy model
python -m spacy download en_core_web_sm

# Run FastAPI server
python -m app.main

# In another terminal, run Streamlit UI
streamlit run ui/streamlit_app.py
```

## Usage Guide

### Document Upload

1. **Via Streamlit UI**:
   - Navigate to "Document Upload" page
   - Upload PDF files or paste text content
   - Add optional metadata (author, category, tags)
   - Click "Upload and Process Document"

2. **Via API**:
   ```python
   import requests
   import base64
   
   # Read and encode file
   with open("document.pdf", "rb") as f:
       content = base64.b64encode(f.read()).decode()
   
   # Upload via API
   response = requests.post("http://localhost:8000/ingestion/upload", json={
       "filename": "document.pdf",
       "content": content,
       "metadata": {"author": "John Doe"}
   })
   ```

### Question & Retrieval

1. **Via Streamlit UI**:
   - Navigate to "Question & Retrieval" page
   - Enter your question
   - Configure advanced options (optional)
   - Click "Search and Generate Answer"

2. **Via API**:
   ```python
   response = requests.post("http://localhost:8000/retrieval/query", json={
       "question": "What is the main topic discussed?",
       "section": "Introduction",
       "top_k": 5,
       "similarity_threshold": 0.7
   })
   ```

## API Endpoints

### Ingestion Endpoints
- `POST /ingestion/upload` - Upload document with base64 content
- `POST /ingestion/upload-file` - Upload file directly
- `POST /ingestion/upload-text` - Upload plain text content
- `GET /ingestion/status/{document_id}` - Get processing status

### Retrieval Endpoints
- `POST /retrieval/query` - Complete RAG pipeline query
- `POST /retrieval/rephrase` - Question rephrasing only
- `POST /retrieval/similar` - Find similar documents
- `GET /retrieval/preview` - Preview context for question

### Health & Monitoring
- `GET /health/` - Service health check
- `GET /health/database` - Database statistics
- `GET /` - API information

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | OpenAI API key (required) |
| `OPENAI_MODEL_CHAT` | gpt-4-turbo-preview | Chat model for responses |
| `OPENAI_MODEL_EMBEDDING` | text-embedding-ada-002 | Embedding model |
| `API_HOST` | 0.0.0.0 | FastAPI host |
| `API_PORT` | 8000 | FastAPI port |
| `CHUNK_SIZE` | 512 | Text chunk size |
| `TOP_K_RESULTS` | 5 | Default number of results |
| `SIMILARITY_THRESHOLD` | 0.7 | Minimum similarity threshold |

### Advanced Configuration

The system supports extensive configuration through `app/core/config.py`:
- Vector database parameters
- NER entity types
- Chunking parameters
- Logging configuration

## Development

### Project Structure

```
rag_project/
├── app/                          # Main application
│   ├── api/                     # FastAPI routes and models
│   │   ├── routes/              # API endpoints
│   │   └── models/              # Request/response models
│   ├── core/                    # Core business logic
│   │   ├── database.py          # Vector database
│   │   ├── embedding.py         # Embedding service
│   │   ├── chunking.py          # Text chunking
│   │   ├── retrieval.py         # Retrieval logic
│   │   └── llm.py              # LLM integration
│   ├── services/                # High-level services
│   │   ├── ingestion_service.py # Document processing
│   │   └── retrieval_service.py # Query processing
│   └── utils/                   # Utilities
├── ui/                          # Streamlit interface
├── tests/                       # Test suites
├── docker-compose.yml           # Container orchestration
├── Dockerfile                   # Container definition
└── requirements.txt             # Python dependencies
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=app

# Run specific test file
pytest tests/test_api/test_ingestion.py
```

### Adding Features

1. **New API Endpoint**:
   - Add route in `app/api/routes/`
   - Define models in `app/api/models/`
   - Implement logic in `app/services/`

2. **New Processing Step**:
   - Add core logic in `app/core/`
   - Update services to use new functionality
   - Add configuration options in `app/core/config.py`

## Performance Optimization

### Memory Usage
- Uses in-memory FAISS index for fast similarity search
- SQLite for metadata storage with optimized queries
- Batch processing for embeddings generation

### Scaling Considerations
- Vector database size limited by available memory
- Consider external vector databases (Pinecone, Weaviate) for larger datasets
- API can be horizontally scaled behind load balancer

## Troubleshooting

### Common Issues

1. **OpenAI API Errors**:
   - Verify API key is correct
   - Check rate limits and quotas
   - Ensure models are available

2. **Memory Issues**:
   - Reduce chunk size or batch size
   - Consider external vector database for large datasets

3. **SpaCy Model Not Found**:
   ```bash
   python -m spacy download en_core_web_sm
   ```

4. **Docker Issues**:
   - Ensure Docker daemon is running
   - Check port availability (8000, 8501)
   - Verify environment variables are set

### Logs

Logs are available in:
- Console output (development)
- `logs/rag_system.log` (production)
- Docker container logs: `docker-compose logs`

## Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/amazing-feature`
3. Commit changes: `git commit -m 'Add amazing feature'`
4. Push to branch: `git push origin feature/amazing-feature`
5. Create Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Support

For support and questions:
- Create an issue on GitHub
- Check the troubleshooting section
- Review API documentation at `/docs`