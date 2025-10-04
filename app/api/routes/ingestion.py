from fastapi import APIRouter, HTTPException, UploadFile, File
from app.api.models.requests import DocumentUploadRequest
from app.api.models.responses import DocumentUploadResponse, ErrorResponse
from app.services.ingestion_service import ingestion_service
import base64
from loguru import logger

router = APIRouter(prefix="/ingestion", tags=["ingestion"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(request: DocumentUploadRequest):
    """
    Upload and process a document for ingestion.
    
    This endpoint accepts a document (PDF or text) and processes it through the complete
    ingestion pipeline including chunking, embedding, and NER extraction.
    """
    try:
        result = await ingestion_service.ingest_document(
            filename=request.filename,
            content=request.content,
            metadata=request.metadata,
            is_base64=True
        )
        
        if not result["success"]:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to process document: {result.get('error', 'Unknown error')}"
            )
        
        return DocumentUploadResponse(
            success=True,
            document_id=result["document_id"],
            filename=result["filename"],
            chunks_created=result["chunks_created"],
            entities_extracted=result["entities_extracted"],
            message=result["message"]
        )
        
    except Exception as e:
        logger.error(f"Error in document upload: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload-file", response_model=DocumentUploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    Upload a file directly for processing.
    
    Alternative endpoint that accepts file uploads directly.
    """
    try:
        # Read file content
        content = await file.read()
        
        # Encode to base64
        base64_content = base64.b64encode(content).decode('utf-8')
        
        result = await ingestion_service.ingest_document(
            filename=file.filename,
            content=base64_content,
            metadata={"file_size": len(content), "content_type": file.content_type},
            is_base64=True
        )
        
        if not result["success"]:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to process file: {result.get('error', 'Unknown error')}"
            )
        
        return DocumentUploadResponse(
            success=True,
            document_id=result["document_id"],
            filename=result["filename"],
            chunks_created=result["chunks_created"],
            entities_extracted=result["entities_extracted"],
            message=result["message"]
        )
        
    except Exception as e:
        logger.error(f"Error in file upload: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/upload-text", response_model=DocumentUploadResponse)
async def upload_text(filename: str, text_content: str, metadata: dict = None):
    """
    Upload plain text content for processing.
    
    Simple endpoint for text-only ingestion.
    """
    try:
        result = await ingestion_service.ingest_document(
            filename=filename,
            content=text_content,
            metadata=metadata,
            is_base64=False
        )
        
        if not result["success"]:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to process text: {result.get('error', 'Unknown error')}"
            )
        
        return DocumentUploadResponse(
            success=True,
            document_id=result["document_id"],
            filename=result["filename"],
            chunks_created=result["chunks_created"],
            entities_extracted=result["entities_extracted"],
            message=result["message"]
        )
        
    except Exception as e:
        logger.error(f"Error in text upload: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/status/{document_id}")
async def get_document_status(document_id: str):
    """Get processing status of a document."""
    try:
        status = ingestion_service.get_document_status(document_id)
        
        if not status["success"]:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return status
        
    except Exception as e:
        logger.error(f"Error getting document status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))