from typing import List, Dict, Any, Tuple
from app.core.llm import llm_service
from loguru import logger


class RetrievalService:
    """High-level retrieval service that orchestrates the complete retrieval flow."""

    def __init__(self):
        #self.retrieval_service = retrieval_service
        self.llm_service = llm_service

    async def process_question(
            self,
            question: str,
            section: str = None,
            filters: Dict[str, Any] = None,
            top_k: int = 5,
            max_chunks: int = 50,
            similarity_threshold: float = 0.7,
            persona: str = "helpful assistant",
            tone: str = "professional and engaging"
    ) -> Dict[str, Any]:
        """
        Process a user question through the complete RAG pipeline.

        Returns comprehensive results with answer, context, and citations.
        """

        try:
            # Step 1: Retrieve and rank relevant information
            results, rephrased_question = await self.retrieval_service.retrieve_and_rank(
                question=question,
                section=section,
                filters=filters,
                top_k=max_chunks,
                max_chunks=max_chunks,
                similarity_threshold=similarity_threshold
            )

            if not results:
                return {
                    "success": True,
                    "answer": "I couldn't find any relevant information to answer your question. Please try rephrasing or ask about a different topic.",
                    "rephrased_question": rephrased_question,
                    "results": [],
                    "citations": [],
                    "context_used": 0,
                    "total_results": 0
                }

            # Step 2: Select top results for context
            top_results = results[:top_k]

            # Step 3: Generate comprehensive response using LLM
            response_data = await self.llm_service.generate_response(
                context=top_results,
                question=question,
                persona=persona,
                tone=tone,
                format_type="markdown"
            )

            # Step 4: Format results for API response
            formatted_results = self._format_results(top_results)

            return {
                "success": True,
                "answer": response_data["answer"],
                "rephrased_question": rephrased_question,
                "results": formatted_results,
                "citations": response_data["citations"],
                "context_used": response_data["context_used"],
                "total_results": len(results)
            }

        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to process question"
            }

    async def rephrase_question_only(
            self,
            question: str,
            section: str = None,
            filters: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Rephrase a question without performing retrieval."""

        try:
            rephrased_question = await self.llm_service.rephrase_question(
                original_question=question,
                section=section,
                filters=filters
            )

            return {
                "success": True,
                "original_question": question,
                "rephrased_question": rephrased_question
            }

        except Exception as e:
            logger.error(f"Error rephrasing question: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to rephrase question"
            }

    async def find_similar_content(
            self,
            document_id: str,
            top_k: int = 5
    ) -> Dict[str, Any]:
        """Find content similar to a given document."""

        try:
            similar_results = await self.retrieval_service.retrieve_similar_documents(
                document_id=document_id,
                top_k=top_k
            )

            formatted_results = self._format_results(similar_results)

            return {
                "success": True,
                "similar_documents": formatted_results,
                "total_found": len(similar_results)
            }

        except Exception as e:
            logger.error(f"Error finding similar content: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to find similar content"
            }

    def _format_results(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Format results for API response."""

        formatted_results = []

        for result in results:
            formatted_result = {
                "id": result.get("id", ""),
                "chunk_text": result.get("chunk_text", "") or result.get("answer", ""),
                "similarity_score": result.get("similarity_score", 0.0),
                "page_number": result.get("page_number"),
                "sentence_window_before": result.get("sentence_window_before"),
                "sentence_window_after": result.get("sentence_window_after"),
                "metadata": self._parse_metadata(result.get("metadata", "{}")),
                "result_type": result.get("type", "chunk")
            }

            formatted_results.append(formatted_result)

        return formatted_results

    def _parse_metadata(self, metadata) -> Dict[str, Any]:
        """Parse metadata from string format if needed."""
        if isinstance(metadata, str):
            try:
                import json
                return json.loads(metadata)
            except json.JSONDecodeError:
                return {}
        return metadata if isinstance(metadata, dict) else {}

    async def get_context_preview(
            self,
            question: str,
            max_preview: int = 3
    ) -> Dict[str, Any]:
        """Get a preview of context that would be used for a question."""

        try:
            results, rephrased_question = await self.retrieval_service.retrieve_and_rank(
                question=question,
                top_k=max_preview,
                max_chunks=10,
                similarity_threshold=0.5
            )

            preview_results = self._format_results(results[:max_preview])

            return {
                "success": True,
                "preview_results": preview_results,
                "rephrased_question": rephrased_question,
                "total_available": len(results)
            }

        except Exception as e:
            logger.error(f"Error getting context preview: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to get context preview"
            }


# Global high-level retrieval service instance
retrieval_service_api = RetrievalService()