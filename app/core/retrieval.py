from fastapi import APIRouter, HTTPException
from app.api.models.requests import RetrievalRequest, QuestionRephraseRequest, SimilarDocumentsRequest
from app.api.models.responses import RetrievalResponse, QuestionRephraseResponse
from app.services.retrieval_service import retrieval_service_api
from loguru import logger

router = APIRouter(prefix="/retrieval", tags=["retrieval"])


@router.post("/query", response_model=RetrievalResponse)
async def process_query(request: RetrievalRequest):
    """
    Process a user query through the complete RAG pipeline.

    This endpoint:
    1. Rephrases the question for better search
    2. Performs semantic search across documents and Q&A pairs
    3. Ranks and filters results
    4. Generates a comprehensive answer with citations
    """
    try:
        result = await retrieval_service_api.process_question(
            question=request.question,
            section=request.section,
            filters=request.filters,
            top_k=request.top_k,
            max_chunks=request.max_chunks,
            similarity_threshold=request.similarity_threshold
        )

        if not result["success"]:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to process query: {result.get('error', 'Unknown error')}"
            )

        return RetrievalResponse(
            success=True,
            answer=result["answer"],
            rephrased_question=result["rephrased_question"],
            results=result["results"],
            citations=result["citations"],
            context_used=result["context_used"],
            total_results=result["total_results"]
        )

    except Exception as e:
        logger.error(f"Error in query processing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/rephrase", response_model=QuestionRephraseResponse)
async def rephrase_question(request: QuestionRephraseRequest):
    """
    Rephrase a question to make it more specific and searchable.

    This endpoint takes a user question and enhances it with section context
    and filters to create a more comprehensive search query.
    """
    try:
        result = await retrieval_service_api.rephrase_question_only(
            question=request.question,
            section=request.section,
            filters=request.filters
        )

        if not result["success"]:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to rephrase question: {result.get('error', 'Unknown error')}"
            )

        return QuestionRephraseResponse(
            success=True,
            original_question=result["original_question"],
            rephrased_question=result["rephrased_question"]
        )

    except Exception as e:
        logger.error(f"Error in question rephrasing: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/similar")
async def find_similar_documents(request: SimilarDocumentsRequest):
    """
    Find documents similar to a given document.

    This endpoint finds content similar to a reference document using
    semantic similarity search.
    """
    try:
        result = await retrieval_service_api.find_similar_content(
            document_id=request.document_id,
            top_k=request.top_k
        )

        if not result["success"]:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to find similar documents: {result.get('error', 'Unknown error')}"
            )

        return result

    except Exception as e:
        logger.error(f"Error finding similar documents: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/preview")
async def get_context_preview(question: str, max_preview: int = 3):
    """
    Get a preview of context that would be used for a question.

    Useful for understanding what information the system would use
    to answer a question before generating the full response.
    """
    try:
        result = await retrieval_service_api.get_context_preview(
            question=question,
            max_preview=max_preview
        )

        if not result["success"]:
            raise HTTPException(
                status_code=422,
                detail=f"Failed to get preview: {result.get('error', 'Unknown error')}"
            )

        return result

    except Exception as e:
        logger.error(f"Error getting context preview: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))