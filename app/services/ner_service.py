import spacy
from typing import List, Dict, Any
import json
from app.core.config import settings
from loguru import logger


class NERService:
    """Named Entity Recognition service using spaCy."""
    
    def __init__(self):
        try:
            self.nlp = spacy.load(settings.ner_model)
            logger.info(f"Loaded spaCy model: {settings.ner_model}")
        except OSError:
            logger.warning(f"Could not load {settings.ner_model}, using fallback")
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                logger.error("No spaCy model found. Please install: python -m spacy download en_core_web_sm")
                self.nlp = None
        
        self.extract_entities = settings.extract_entities
    
    def extract_entities(self, text: str) -> Dict[str, List[Dict[str, Any]]]:
        """Extract named entities from text."""
        if not self.nlp:
            return {"entities": [], "entity_summary": {}}
        
        try:
            doc = self.nlp(text)
            entities = []
            entity_summary = {}
            
            for ent in doc.ents:
                if ent.label_ in self.extract_entities:
                    entity_data = {
                        "text": ent.text,
                        "label": ent.label_,
                        "start": ent.start_char,
                        "end": ent.end_char,
                        "description": spacy.explain(ent.label_) or ent.label_
                    }
                    entities.append(entity_data)
                    
                    # Update summary
                    if ent.label_ not in entity_summary:
                        entity_summary[ent.label_] = []
                    if ent.text not in entity_summary[ent.label_]:
                        entity_summary[ent.label_].append(ent.text)
            
            result = {
                "entities": entities,
                "entity_summary": entity_summary,
                "total_entities": len(entities)
            }
            
            logger.info(f"Extracted {len(entities)} entities from text")
            return result
            
        except Exception as e:
            logger.error(f"Error extracting entities: {str(e)}")
            return {"entities": [], "entity_summary": {}}
    
    def extract_key_phrases(self, text: str) -> List[str]:
        """Extract key phrases from text using linguistic patterns."""
        if not self.nlp:
            return []
        
        try:
            doc = self.nlp(text)
            key_phrases = []
            
            # Extract noun phrases
            for chunk in doc.noun_chunks:
                if len(chunk.text.split()) >= 2 and len(chunk.text) <= 50:
                    key_phrases.append(chunk.text.strip())
            
            # Extract patterns with adjectives + nouns
            for token in doc:
                if token.pos_ == "ADJ" and token.head.pos_ == "NOUN":
                    phrase = f"{token.text} {token.head.text}"
                    if phrase not in key_phrases:
                        key_phrases.append(phrase)
            
            # Remove duplicates and short phrases
            key_phrases = list(set(key_phrases))
            key_phrases = [phrase for phrase in key_phrases if len(phrase) > 5]
            
            logger.info(f"Extracted {len(key_phrases)} key phrases")
            return key_phrases[:20]  # Limit to top 20
            
        except Exception as e:
            logger.error(f"Error extracting key phrases: {str(e)}")
            return []
    
    def create_metadata(self, text: str, additional_metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Create comprehensive metadata for a text chunk."""
        try:
            # Extract entities
            entity_data = self.extract_entities(text)
            
            # Extract key phrases
            key_phrases = self.extract_key_phrases(text)
            
            # Basic text statistics
            words = text.split()
            sentences = text.split('.')
            
            metadata = {
                "text_length": len(text),
                "word_count": len(words),
                "sentence_count": len([s for s in sentences if s.strip()]),
                "entities": entity_data["entities"],
                "entity_summary": entity_data["entity_summary"],
                "key_phrases": key_phrases,
                "has_entities": len(entity_data["entities"]) > 0
            }
            
            # Add any additional metadata
            if additional_metadata:
                metadata.update(additional_metadata)
            
            return metadata
            
        except Exception as e:
            logger.error(f"Error creating metadata: {str(e)}")
            return additional_metadata or {}
    
    def filter_by_entities(
        self, 
        chunks: List[Dict[str, Any]], 
        required_entities: List[str]
    ) -> List[Dict[str, Any]]:
        """Filter chunks by required entity types."""
        filtered_chunks = []
        
        for chunk in chunks:
            metadata_str = chunk.get('metadata', '{}')
            try:
                if isinstance(metadata_str, str):
                    metadata = json.loads(metadata_str)
                else:
                    metadata = metadata_str
                
                entity_summary = metadata.get('entity_summary', {})
                
                # Check if chunk contains any of the required entities
                has_required_entity = any(
                    entity_type in entity_summary 
                    for entity_type in required_entities
                )
                
                if has_required_entity:
                    filtered_chunks.append(chunk)
                    
            except json.JSONDecodeError:
                continue
        
        logger.info(f"Filtered {len(chunks)} chunks to {len(filtered_chunks)} with required entities")
        return filtered_chunks


# Global NER service instance
ner_service = NERService()