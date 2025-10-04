import sqlite3
import faiss
import numpy as np
import pickle
import os
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import uuid
from app.core.config import settings
from loguru import logger


class InMemoryVectorDatabase:
    """In-memory vector database using FAISS for similarity search and SQLite for metadata."""
    
    def __init__(self):
        self.dimension = settings.vector_dimension
        
        # Initialize FAISS index for vector similarity search
        self.vector_index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        
        # Initialize SQLite for metadata storage
        self.db_path = settings.database_path
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.init_database()
        
        # In-memory mappings
        self.id_to_faiss_idx = {}  # Maps document/chunk ID to FAISS index
        self.faiss_idx_to_id = {}  # Maps FAISS index to document/chunk ID
        self.current_faiss_idx = 0
        
    def init_database(self):
        """Initialize SQLite database with required tables."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Documents table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content TEXT NOT NULL,
                upload_timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT  -- JSON string
            )
        ''')
        
        # Chunks table with sentence window retrieval support
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_text TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                sentence_window_before TEXT,
                sentence_window_after TEXT,
                page_number INTEGER,
                metadata TEXT,  -- JSON string for NER entities
                embedding_vector BLOB,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (document_id) REFERENCES documents (id)
            )
        ''')
        
        # Q&A table for storing question-answer pairs
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS qa_pairs (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                document_ids TEXT,  -- JSON array of related document IDs
                embedding_vector BLOB,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        conn.close()
        logger.info("Database initialized successfully")
    
    def add_document(self, filename: str, content: str, metadata: Dict[str, Any] = None) -> str:
        """Add a document to the database."""
        doc_id = str(uuid.uuid4())
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO documents (id, filename, content, metadata)
            VALUES (?, ?, ?, ?)
        ''', (doc_id, filename, content, str(metadata or {})))
        
        conn.commit()
        conn.close()
        
        logger.info(f"Document {filename} added with ID: {doc_id}")
        return doc_id
    
    def add_chunk_with_vector(
        self, 
        document_id: str, 
        chunk_text: str, 
        chunk_index: int,
        embedding: np.ndarray,
        sentence_window_before: str = None,
        sentence_window_after: str = None,
        page_number: int = None,
        metadata: Dict[str, Any] = None
    ) -> str:
        """Add a chunk with its vector embedding to both FAISS and SQLite."""
        chunk_id = str(uuid.uuid4())
        
        # Normalize embedding for cosine similarity
        embedding = embedding.astype('float32')
        embedding = embedding / np.linalg.norm(embedding)
        
        # Add to FAISS index
        self.vector_index.add(embedding.reshape(1, -1))
        
        # Update mappings
        self.id_to_faiss_idx[chunk_id] = self.current_faiss_idx
        self.faiss_idx_to_id[self.current_faiss_idx] = chunk_id
        self.current_faiss_idx += 1
        
        # Add to SQLite
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO chunks (
                id, document_id, chunk_text, chunk_index, 
                sentence_window_before, sentence_window_after,
                page_number, metadata, embedding_vector
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            chunk_id, document_id, chunk_text, chunk_index,
            sentence_window_before, sentence_window_after,
            page_number, str(metadata or {}), pickle.dumps(embedding)
        ))
        
        conn.commit()
        conn.close()
        
        return chunk_id
    
    def add_qa_pair(self, question: str, answer: str, document_ids: List[str], embedding: np.ndarray) -> str:
        """Add a question-answer pair with embedding."""
        qa_id = str(uuid.uuid4())
        
        # Normalize embedding
        embedding = embedding.astype('float32')
        embedding = embedding / np.linalg.norm(embedding)
        
        # Add to FAISS index
        self.vector_index.add(embedding.reshape(1, -1))
        
        # Update mappings
        self.id_to_faiss_idx[qa_id] = self.current_faiss_idx
        self.faiss_idx_to_id[self.current_faiss_idx] = qa_id
        self.current_faiss_idx += 1
        
        # Add to SQLite
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO qa_pairs (id, question, answer, document_ids, embedding_vector)
            VALUES (?, ?, ?, ?, ?)
        ''', (qa_id, question, answer, str(document_ids), pickle.dumps(embedding)))
        
        conn.commit()
        conn.close()
        
        return qa_id
    
    def semantic_search(
        self, 
        query_embedding: np.ndarray, 
        top_k: int = 5,
        search_chunks: bool = True,
        search_qa: bool = True,
        similarity_threshold: float = 0.7
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Perform semantic search across chunks and Q&A pairs."""
        
        # Normalize query embedding
        query_embedding = query_embedding.astype('float32')
        query_embedding = query_embedding / np.linalg.norm(query_embedding)
        
        # Search FAISS index
        similarities, indices = self.vector_index.search(query_embedding.reshape(1, -1), top_k * 2)
        
        chunks_results = []
        qa_results = []
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        for sim, idx in zip(similarities[0], indices[0]):
            if sim < similarity_threshold:
                continue
                
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
                
            result_id = self.faiss_idx_to_id.get(idx)
            if not result_id:
                continue
            
            # Check if it's a chunk or Q&A pair
            cursor.execute('SELECT * FROM chunks WHERE id = ?', (result_id,))
            chunk_row = cursor.fetchone()
            
            if chunk_row and search_chunks:
                chunks_results.append({
                    'id': chunk_row[0],
                    'document_id': chunk_row[1],
                    'chunk_text': chunk_row[2],
                    'chunk_index': chunk_row[3],
                    'sentence_window_before': chunk_row[4],
                    'sentence_window_after': chunk_row[5],
                    'page_number': chunk_row[6],
                    'metadata': chunk_row[7],
                    'similarity_score': float(sim),
                    'type': 'chunk'
                })
            else:
                # Check Q&A table
                cursor.execute('SELECT * FROM qa_pairs WHERE id = ?', (result_id,))
                qa_row = cursor.fetchone()
                
                if qa_row and search_qa:
                    qa_results.append({
                        'id': qa_row[0],
                        'question': qa_row[1],
                        'answer': qa_row[2],
                        'document_ids': qa_row[3],
                        'similarity_score': float(sim),
                        'type': 'qa_pair'
                    })
        
        conn.close()
        
        # Limit results
        chunks_results = chunks_results[:top_k] if search_chunks else []
        qa_results = qa_results[:top_k] if search_qa else []
        
        return chunks_results, qa_results
    
    def get_document_chunks(self, document_id: str) -> List[Dict[str, Any]]:
        """Get all chunks for a specific document."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index
        ''', (document_id,))
        
        rows = cursor.fetchall()
        conn.close()
        
        chunks = []
        for row in rows:
            chunks.append({
                'id': row[0],
                'document_id': row[1],
                'chunk_text': row[2],
                'chunk_index': row[3],
                'sentence_window_before': row[4],
                'sentence_window_after': row[5],
                'page_number': row[6],
                'metadata': row[7]
            })
        
        return chunks
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*) FROM documents')
        doc_count = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM chunks')
        chunk_count = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM qa_pairs')
        qa_count = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'documents': doc_count,
            'chunks': chunk_count,
            'qa_pairs': qa_count,
            'vector_index_size': self.vector_index.ntotal
        }


# Global database instance
vector_db = InMemoryVectorDatabase()