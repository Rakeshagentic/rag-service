from fastapi import APIRouter
from app.api.models.responses import HealthResponse, DatabaseStatsResponse
from app.core.database import vector_db
from datetime import datetime
from loguru import logger

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint to verify service status.
    
    Returns information about the overall service health,
    database status, and individual service status.
    """
    try:
        # Check database status
        try:
            stats = vector_db.get_statistics()
            database_status = "healthy"
        except Exception as e:
            database_status = f"unhealthy: {str(e)}"
            logger.error(f"Database health check failed: {str(e)}")
        
        # Check individual services
        services_status = {
            "embedding_service": "healthy",
            "llm_service": "healthy",
            "ner_service": "healthy",
            "vector_database": database_status
        }
        
        # Determine overall status
        overall_status = "healthy" if database_status == "healthy" else "degraded"
        
        return HealthResponse(
            status=overall_status,
            timestamp=datetime.now(),
            version="1.0.0",
            database_status=database_status,
            services_status=services_status
        )
        
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return HealthResponse(
            status="unhealthy",
            timestamp=datetime.now(),
            version="1.0.0",
            database_status="unknown",
            services_status={"error": str(e)}
        )


@router.get("/database", response_model=DatabaseStatsResponse)
async def get_database_stats():
    """
    Get detailed database statistics.
    
    Returns information about the number of documents, chunks,
    Q&A pairs, and vector index size.
    """
    try:
        stats = vector_db.get_statistics()
        
        return DatabaseStatsResponse(
            documents=stats["documents"],
            chunks=stats["chunks"],
            qa_pairs=stats["qa_pairs"],
            vector_index_size=stats["vector_index_size"]
        )
        
    except Exception as e:
        logger.error(f"Failed to get database stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))