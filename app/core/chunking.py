from llama_index.core import Document
from llama_index.core.node_parser import SentenceWindowNodeParser
from typing import List, Dict, Any, Tuple
import re
from app.core.config import settings
from loguru import logger


class SentenceWindowChunker:
    """Advanced chunking using LlamaIndex's SentenceWindowNodeParser."""
    
    def __init__(self):
        self.window_size = 3  # Number of sentences before and after
        self.chunk_size = settings.chunk_size
        self.chunk_overlap = settings.chunk_overlap
        
        # Initialize the sentence window parser
        self.node_parser = SentenceWindowNodeParser.from_defaults(
            window_size=self.window_size,
            window_metadata_key="window",
            original_text_metadata_key="original_text"
        )
    
    def chunk_text_with_sentence_window(
        self, 
        text: str, 
        metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """
        Chunk text using sentence window approach.
        Returns list of chunks with sentence windows for better context.
        """
        try:
            # Create LlamaIndex document
            document = Document(
                text=text,
                metadata=metadata or {}
            )
            
            # Parse into nodes with sentence windows
            nodes = self.node_parser.get_nodes_from_documents([document])
            
            chunks = []
            for i, node in enumerate(nodes):
                # Extract the main chunk text
                chunk_text = node.text
                
                # Extract sentence windows
                window_text = node.metadata.get("window", "")
                original_text = node.metadata.get("original_text", "")
                
                # Split window to get before and after context
                sentence_window_before, sentence_window_after = self._extract_window_context(
                    chunk_text, window_text, original_text
                )
                
                # Extract page number if available in metadata
                page_number = self._extract_page_number(chunk_text, metadata)
                
                chunk_data = {
                    "chunk_text": chunk_text,
                    "chunk_index": i,
                    "sentence_window_before": sentence_window_before,
                    "sentence_window_after": sentence_window_after,
                    "page_number": page_number,
                    "original_metadata": metadata or {},
                    "window_metadata": node.metadata
                }
                
                chunks.append(chunk_data)
                
            logger.info(f"Created {len(chunks)} chunks with sentence windows")
            return chunks
            
        except Exception as e:
            logger.error(f"Error in sentence window chunking: {str(e)}")
            # Fallback to simple chunking
            return self._fallback_simple_chunking(text, metadata)
    
    def _extract_window_context(
        self, 
        chunk_text: str, 
        window_text: str, 
        original_text: str
    ) -> Tuple[str, str]:
        """Extract before and after context from window text."""
        try:
            # Find the position of chunk in window
            chunk_start = window_text.find(chunk_text)
            if chunk_start == -1:
                return "", ""
            
            # Extract before context
            before_context = window_text[:chunk_start].strip()
            
            # Extract after context
            chunk_end = chunk_start + len(chunk_text)
            after_context = window_text[chunk_end:].strip()
            
            # Limit context size to avoid too much noise
            before_context = self._limit_context(before_context, max_sentences=2)
            after_context = self._limit_context(after_context, max_sentences=2)
            
            return before_context, after_context
            
        except Exception as e:
            logger.warning(f"Error extracting window context: {str(e)}")
            return "", ""
    
    def _limit_context(self, context: str, max_sentences: int = 2) -> str:
        """Limit context to maximum number of sentences."""
        if not context:
            return ""
            
        # Split into sentences
        sentences = re.split(r'[.!?]+', context)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Return limited sentences
        if len(sentences) <= max_sentences:
            return context
        else:
            return '. '.join(sentences[:max_sentences]) + '.'
    
    def _extract_page_number(self, chunk_text: str, metadata: Dict[str, Any]) -> int:
        """Extract page number from chunk text or metadata."""
        try:
            # First, check metadata
            if metadata and 'page' in metadata:
                return int(metadata['page'])
            
            # Try to find page number in text
            page_patterns = [
                r'page\s+(\d+)',
                r'p\.\s*(\d+)',
                r'^(\d+)$'  # Just a number at the beginning
            ]
            
            for pattern in page_patterns:
                match = re.search(pattern, chunk_text.lower())
                if match:
                    return int(match.group(1))
            
            return 1  # Default page number
            
        except Exception:
            return 1
    
    def _fallback_simple_chunking(
        self, 
        text: str, 
        metadata: Dict[str, Any] = None
    ) -> List[Dict[str, Any]]:
        """Fallback to simple text chunking if sentence window fails."""
        chunks = []
        
        # Split text into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Group sentences into chunks
        current_chunk = []
        current_length = 0
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            
            if current_length + sentence_length > self.chunk_size and current_chunk:
                # Create chunk
                chunk_text = '. '.join(current_chunk) + '.'
                chunks.append({
                    "chunk_text": chunk_text,
                    "chunk_index": len(chunks),
                    "sentence_window_before": "",
                    "sentence_window_after": "",
                    "page_number": 1,
                    "original_metadata": metadata or {},
                    "window_metadata": {}
                })
                
                # Start new chunk with overlap
                overlap_sentences = current_chunk[-1:] if self.chunk_overlap > 0 else []
                current_chunk = overlap_sentences + [sentence]
                current_length = sum(len(s) for s in current_chunk)
            else:
                current_chunk.append(sentence)
                current_length += sentence_length
        
        # Add final chunk
        if current_chunk:
            chunk_text = '. '.join(current_chunk) + '.'
            chunks.append({
                "chunk_text": chunk_text,
                "chunk_index": len(chunks),
                "sentence_window_before": "",
                "sentence_window_after": "",
                "page_number": 1,
                "original_metadata": metadata or {},
                "window_metadata": {}
            })
        
        logger.info(f"Fallback chunking created {len(chunks)} chunks")
        return chunks


# Global chunker instance
sentence_window_chunker = SentenceWindowChunker()