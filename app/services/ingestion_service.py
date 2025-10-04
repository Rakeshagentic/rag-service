from typing import List, Dict, Any
import base64
import io
from app.core.database import vector_db
from app.core.embedding import embedding_service
from app.core.chunking import sentence_window_chunker
from app.services.ner_service import ner_service
from app.utils.pdf_processor import pdf_processor
from loguru import logger


class IngestionService:
    """Service for document ingestion and processing."""
    
    def __init__(self):
        self.vector_db = vector_db
        self.embedding_service = embedding_service
        self.chunker = sentence_window_chunker
        self.ner_service = ner_service
        self.pdf_processor = pdf_processor
    
    async def ingest_document(
        self, 
        filename: str, 
        content: str, 
        metadata: Dict[str, Any] = None,
        is_base64: bool = True
    ) -> Dict[str, Any]:
        """
        Ingest a document with full processing pipeline.
        
        Args:
            filename: Name of the file
            content: File content (base64 encoded if is_base64=True, otherwise plain text)
            metadata: Additional metadata
            is_base64: Whether content is base64 encoded
            
        Returns:
            Dictionary with ingestion results
        """
        
        try:
            # Step 1: Extract text content
            if filename.lower().endswith('.pdf') and is_base64:
                # Process PDF
                pdf_content = base64.b64decode(content)
                text_content, pdf_metadata = self.pdf_processor.extract_text_and_metadata(
                    io.BytesIO(pdf_content)
                )
                
                # Merge metadata
                if metadata:
                    pdf_metadata.update(metadata)
                metadata = pdf_metadata
                
            elif is_base64:
                # Decode base64 content
                text_content = base64.b64decode(content).decode('utf-8')
            else:
                # Plain text content
                text_content = content
            
            # Step 2: Add document to database
            document_id = self.vector_db.add_document(
                filename=filename,
                content=text_content,
                metadata=metadata
            )
            
            # Step 3: Chunk the document using sentence window approach
            chunks = self.chunker.chunk_text_with_sentence_window(
                text=text_content,
                metadata=metadata
            )
            
            logger.info(f"Created {len(chunks)} chunks for document {filename}")
            
            # Step 4: Process chunks in batches
            chunk_ids = []
            total_entities = 0
            
            # Prepare texts for batch embedding
            chunk_texts = [chunk['chunk_text'] for chunk in chunks]
            
            # Generate embeddings in batch
            embeddings = await self.embedding_service.generate_embeddings_batch(chunk_texts)
            
            # Process each chunk
            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                # Extract NER entities and create metadata
                chunk_metadata = self.ner_service.create_metadata(
                    text=chunk['chunk_text'],
                    additional_metadata=chunk.get('original_metadata', {})
                )
                
                total_entities += len(chunk_metadata.get('entities', []))
                
                # Add chunk to vector database
                chunk_id = self.vector_db.add_chunk_with_vector(
                    document_id=document_id,
                    chunk_text=chunk['chunk_text'],
                    chunk_index=chunk['chunk_index'],
                    embedding=embedding,
                    sentence_window_before=chunk.get('sentence_window_before'),
                    sentence_window_after=chunk.get('sentence_window_after'),
                    page_number=chunk.get('page_number', 1),
                    metadata=chunk_metadata
                )
                
                chunk_ids.append(chunk_id)
            
            logger.info(f"Successfully ingested document {filename} with {len(chunks)} chunks")
            
            return {
                "success": True,
                "document_id": document_id,
                "filename": filename,
                "chunks_created": len(chunks),
                "entities_extracted": total_entities,
                "chunk_ids": chunk_ids,
                "message": f"Successfully processed {filename} with {len(chunks)} chunks"
            }
            
        except Exception as e:
            logger.error(f"Error ingesting document {filename}: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": f"Failed to process {filename}"
            }
    
    async def ingest_multiple_documents(
        self, 
        documents: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Ingest multiple documents."""
        results = []
        
        for doc in documents:
            result = await self.ingest_document(
                filename=doc.get('filename', 'unknown.txt'),
                content=doc.get('content', ''),
                metadata=doc.get('metadata', {}),
                is_base64=doc.get('is_base64', True)
            )
            results.append(result)
        
        return results
    
    async def add_qa_pair(
        self, 
        question: str, 
        answer: str, 
        document_ids: List[str]
    ) -> Dict[str, Any]:
        """Add a Q&A pair to the knowledge base."""
        try:
            # Generate embedding for the question
            question_embedding = await self.embedding_service.generate_embedding(question)
            
            # Add to vector database
            qa_id = self.vector_db.add_qa_pair(
                question=question,
                answer=answer,
                document_ids=document_ids,
                embedding=question_embedding
            )
            
            logger.info(f"Added Q&A pair with ID: {qa_id}")
            
            return {
                "success": True,
                "qa_id": qa_id,
                "message": "Q&A pair added successfully"
            }
            
        except Exception as e:
            logger.error(f"Error adding Q&A pair: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to add Q&A pair"
            }
    
    def get_document_status(self, document_id: str) -> Dict[str, Any]:
        """Get processing status of a document."""
        try:
            chunks = self.vector_db.get_document_chunks(document_id)
            
            if not chunks:
                return {
                    "success": False,
                    "message": "Document not found"
                }
            
            # Calculate statistics
            total_entities = 0
            entity_types = set()
            
            for chunk in chunks:
                try:
                    import json
                    metadata_str = chunk.get('metadata', '{}')
                    if isinstance(metadata_str, str):
                        metadata = json.loads(metadata_str)
                    else:
                        metadata = metadata_str
                    
                    entities = metadata.get('entities', [])
                    total_entities += len(entities)
                    
                    for entity in entities:
                        entity_types.add(entity.get('label', 'UNKNOWN'))
                        
                except json.JSONDecodeError:
                    continue
            
            return {
                "success": True,
                "document_id": document_id,
                "total_chunks": len(chunks),
                "total_entities": total_entities,
                "entity_types": list(entity_types),
                "processing_status": "completed"
            }
            
        except Exception as e:
            logger.error(f"Error getting document status: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "message": "Failed to get document status"
            }


# Global ingestion service instance
ingestion_service = IngestionService()