import openai
import numpy as np
from typing import List, Dict, Any
from app.core.config import settings
from loguru import logger


class EmbeddingService:
    """Service for generating embeddings using OpenAI API."""
    
    def __init__(self):
        openai.api_key = settings.openai_api_key
        self.model = settings.openai_model_embedding
        
    async def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        try:
            response = await openai.Embedding.acreate(
                input=text,
                model=self.model
            )
            
            embedding = np.array(response['data'][0]['embedding'], dtype=np.float32)
            logger.info(f"Generated embedding for text of length {len(text)}")
            return embedding
            
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            raise
    
    async def generate_embeddings_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for multiple texts in batch."""
        try:
            response = await openai.Embedding.acreate(
                input=texts,
                model=self.model
            )
            
            embeddings = []
            for item in response['data']:
                embedding = np.array(item['embedding'], dtype=np.float32)
                embeddings.append(embedding)
            
            logger.info(f"Generated {len(embeddings)} embeddings in batch")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error generating batch embeddings: {str(e)}")
            raise


# Global embedding service instance
embedding_service = EmbeddingService()