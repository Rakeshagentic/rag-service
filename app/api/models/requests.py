from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime


# Request Models
class DocumentUploadRequest(BaseModel):
    """Request model for document upload."""
    filename: str = Field(..., description="Name of the uploaded file")
    content: str = Field(..., description="Base64 encoded PDF content or raw text")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")


class RetrievalRequest(BaseModel):
    """Request model for document retrieval."""
    question: str = Field(..., description="User question for retrieval")
    section: Optional[str] = Field(default=None, description="Specific section to focus on")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Filters for search")
    top_k: int = Field(default=5, description="Number of results to return")
    max_chunks: int = Field(default=50, description="Maximum chunks to consider")
    similarity_threshold: float = Field(default=0.7, description="Minimum similarity threshold")


class QuestionRephraseRequest(BaseModel):
    """Request model for question rephrasing."""
    question: str = Field(..., description="Original question")
    section: Optional[str] = Field(default=None, description="Section context")
    filters: Optional[Dict[str, Any]] = Field(default=None, description="Additional filters")


class SimilarDocumentsRequest(BaseModel):
    """Request model for finding similar documents."""
    document_id: str = Field(..., description="ID of the reference document")
    top_k: int = Field(default=5, description="Number of similar documents to return")