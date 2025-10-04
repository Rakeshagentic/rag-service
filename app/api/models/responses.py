from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional
from datetime import datetime


# Response Models
class DocumentUploadResponse(BaseModel):
    """Response model for document upload."""
    success: bool = Field(..., description="Whether upload was successful")
    document_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Name of uploaded file")
    chunks_created: int = Field(..., description="Number of chunks created")
    entities_extracted: int = Field(..., description="Number of entities extracted")
    message: str = Field(..., description="Status message")


class ChunkResult(BaseModel):
    """Model for a single chunk result."""
    id: str = Field(..., description="Chunk ID")
    chunk_text: str = Field(..., description="Text content of chunk")
    similarity_score: float = Field(..., description="Similarity score to query")
    page_number: Optional[int] = Field(default=None, description="Page number")
    sentence_window_before: Optional[str] = Field(default=None, description="Context before")
    sentence_window_after: Optional[str] = Field(default=None, description="Context after")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Chunk metadata")
    result_type: str = Field(..., description="Type of result (chunk/qa_pair)")


class Citation(BaseModel):
    """Model for citation information."""
    id: str = Field(..., description="Citation ID")
    type: str = Field(..., description="Citation type")
    document_id: Optional[str] = Field(default=None, description="Source document ID")
    page: Optional[str] = Field(default=None, description="Page number")
    similarity: str = Field(..., description="Similarity score")


class RetrievalResponse(BaseModel):
    """Response model for document retrieval."""
    success: bool = Field(..., description="Whether retrieval was successful")
    answer: str = Field(..., description="Generated answer")
    rephrased_question: str = Field(..., description="Rephrased version of the question")
    results: List[ChunkResult] = Field(..., description="Retrieved chunks")
    citations: List[Citation] = Field(..., description="Citation information")
    context_used: int = Field(..., description="Number of context items used")
    total_results: int = Field(..., description="Total number of results found")


class QuestionRephraseResponse(BaseModel):
    """Response model for question rephrasing."""
    success: bool = Field(..., description="Whether rephrasing was successful")
    original_question: str = Field(..., description="Original question")
    rephrased_question: str = Field(..., description="Rephrased question")


class DatabaseStatsResponse(BaseModel):
    """Response model for database statistics."""
    documents: int = Field(..., description="Number of documents")
    chunks: int = Field(..., description="Number of chunks")
    qa_pairs: int = Field(..., description="Number of Q&A pairs")
    vector_index_size: int = Field(..., description="Size of vector index")


class HealthResponse(BaseModel):
    """Response model for health check."""
    status: str = Field(..., description="Service status")
    timestamp: datetime = Field(..., description="Current timestamp")
    version: str = Field(default="1.0.0", description="API version")
    database_status: str = Field(..., description="Database status")
    services_status: Dict[str, str] = Field(..., description="Status of individual services")


class ErrorResponse(BaseModel):
    """Response model for errors."""
    success: bool = Field(default=False, description="Always false for errors")
    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(default=None, description="Detailed error information")
    timestamp: datetime = Field(default_factory=datetime.now, description="Error timestamp")