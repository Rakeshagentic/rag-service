import openai
from typing import List, Dict, Any, Optional
from app.core.config import settings
from loguru import logger


class LLMService:
    """Service for LLM operations using OpenAI API."""
    
    def __init__(self):
        openai.api_key = settings.openai_api_key
        self.chat_model = settings.openai_model_chat
    
    async def rephrase_question(
        self, 
        original_question: str, 
        section: str = None, 
        filters: Dict[str, Any] = None
    ) -> str:
        """Rephrase and enhance the user question with section and filters."""
        
        system_prompt = """You are an expert at rephrasing questions to make them more specific and searchable for a RAG system. 
        Your task is to combine the original question with section information and filters to create a comprehensive, well-structured question.
        
        Guidelines:
        1. Maintain the original intent of the question
        2. Integrate section context naturally
        3. Include relevant filter information
        4. Make the question more specific and detailed
        5. Ensure the rephrased question is clear and searchable
        """
        
        user_prompt = f"""
        Original Question: {original_question}
        Section: {section or 'Not specified'}
        Filters: {filters or 'None'}
        
        Please rephrase this question to be more comprehensive and specific for document search.
        """
        
        try:
            response = await openai.ChatCompletion.acreate(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=200
            )
            
            rephrased_question = response.choices[0].message.content.strip()
            logger.info(f"Question rephrased from '{original_question}' to '{rephrased_question}'")
            return rephrased_question
            
        except Exception as e:
            logger.error(f"Error rephrasing question: {str(e)}")
            return original_question  # Fallback to original
    
    async def generate_response(
        self, 
        context: List[Dict[str, Any]], 
        question: str,
        persona: str = "helpful assistant",
        tone: str = "professional and engaging",
        format_type: str = "markdown"
    ) -> Dict[str, Any]:
        """Generate a comprehensive response based on context and question."""
        
        # Prepare context information
        context_text = self._prepare_context(context)
        
        system_prompt = f"""You are a {persona} providing detailed answers based on the given context.
        
        Your response characteristics:
        - Tone: {tone}
        - Format: {format_type}
        - Style: Comprehensive, well-structured, and informative
        
        Guidelines:
        1. Base your answer primarily on the provided context
        2. If context is insufficient, clearly state the limitations
        3. Structure your response with clear headings and sections
        4. Provide specific examples and details from the context
        5. Include citations to source documents when relevant
        6. Make the response engaging and conversational
        7. Follow guardrails: only use information from the provided context
        8. If no relevant information is found, politely indicate this
        
        Context Restrictions:
        - Only use information explicitly provided in the context
        - Do not make assumptions beyond the given information
        - Clearly distinguish between facts and interpretations
        """
        
        user_prompt = f"""
        Question: {question}
        
        Context Information:
        {context_text}
        
        Please provide a comprehensive answer in {format_type} format with proper citations to source documents.
        """
        
        try:
            response = await openai.ChatCompletion.acreate(
                model=self.chat_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.4,
                max_tokens=1500
            )
            
            answer = response.choices[0].message.content.strip()
            
            # Extract citations from context
            citations = self._extract_citations(context)
            
            result = {
                "answer": answer,
                "citations": citations,
                "context_used": len(context),
                "format": format_type
            }
            
            logger.info(f"Generated response with {len(citations)} citations")
            return result
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}")
            raise
    
    def _prepare_context(self, context: List[Dict[str, Any]]) -> str:
        """Prepare context information for the LLM prompt."""
        context_parts = []
        
        for i, item in enumerate(context, 1):
            if item.get('type') == 'chunk':
                # Document chunk
                chunk_info = f"""
                [Source {i}] Document Chunk
                Text: {item.get('chunk_text', '')}
                Page: {item.get('page_number', 'Unknown')}
                Before Context: {item.get('sentence_window_before', '')}
                After Context: {item.get('sentence_window_after', '')}
                Similarity Score: {item.get('similarity_score', 0):.3f}
                ---
                """
            elif item.get('type') == 'qa_pair':
                # Q&A pair
                chunk_info = f"""
                [Source {i}] Q&A Pair
                Question: {item.get('question', '')}
                Answer: {item.get('answer', '')}
                Similarity Score: {item.get('similarity_score', 0):.3f}
                ---
                """
            else:
                # Generic content
                chunk_info = f"""
                [Source {i}] Content
                Text: {str(item)}
                ---
                """
            
            context_parts.append(chunk_info)
        
        return '\n'.join(context_parts)
    
    def _extract_citations(self, context: List[Dict[str, Any]]) -> List[Dict[str, str]]:
        """Extract citation information from context."""
        citations = []
        
        for i, item in enumerate(context, 1):
            if item.get('type') == 'chunk':
                citations.append({
                    'id': f"source_{i}",
                    'type': 'document_chunk',
                    'document_id': item.get('document_id', ''),
                    'page': str(item.get('page_number', 'Unknown')),
                    'similarity': f"{item.get('similarity_score', 0):.3f}"
                })
            elif item.get('type') == 'qa_pair':
                citations.append({
                    'id': f"source_{i}",
                    'type': 'qa_pair',
                    'question': item.get('question', ''),
                    'similarity': f"{item.get('similarity_score', 0):.3f}"
                })
        
        return citations


# Global LLM service instance
llm_service = LLMService()