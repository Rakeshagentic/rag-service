import io
from typing import Dict, Any, Tuple
import PyPDF2
import pdfplumber
from loguru import logger


class PDFProcessor:
    """PDF processing utility for text extraction and metadata."""
    
    def __init__(self):
        self.use_pdfplumber = True  # Primary method
        self.use_pypdf2_fallback = True  # Fallback method
    
    def extract_text_and_metadata(self, pdf_file: io.BytesIO) -> Tuple[str, Dict[str, Any]]:
        """
        Extract text and metadata from PDF file.
        
        Args:
            pdf_file: BytesIO object containing PDF data
            
        Returns:
            Tuple of (extracted_text, metadata)
        """
        
        text_content = ""
        metadata = {}
        
        try:
            # Try pdfplumber first (better text extraction)
            if self.use_pdfplumber:
                text_content, metadata = self._extract_with_pdfplumber(pdf_file)
            
            # Fallback to PyPDF2 if pdfplumber fails
            if not text_content and self.use_pypdf2_fallback:
                logger.warning("pdfplumber failed, trying PyPDF2 fallback")
                pdf_file.seek(0)  # Reset file pointer
                text_content, fallback_metadata = self._extract_with_pypdf2(pdf_file)
                metadata.update(fallback_metadata)
            
            if not text_content:
                raise Exception("Could not extract text from PDF using any method")
            
            logger.info(f"Extracted {len(text_content)} characters from PDF")
            return text_content, metadata
            
        except Exception as e:
            logger.error(f"Error extracting PDF content: {str(e)}")
            raise
    
    def _extract_with_pdfplumber(self, pdf_file: io.BytesIO) -> Tuple[str, Dict[str, Any]]:
        """Extract text using pdfplumber (preferred method)."""
        
        text_parts = []
        metadata = {
            "extraction_method": "pdfplumber",
            "pages": [],
            "total_pages": 0
        }
        
        try:
            with pdfplumber.open(pdf_file) as pdf:
                metadata["total_pages"] = len(pdf.pages)
                
                # Extract metadata from PDF info
                if hasattr(pdf, 'metadata') and pdf.metadata:
                    metadata.update({
                        "title": pdf.metadata.get("Title", ""),
                        "author": pdf.metadata.get("Author", ""),
                        "subject": pdf.metadata.get("Subject", ""),
                        "creator": pdf.metadata.get("Creator", ""),
                        "producer": pdf.metadata.get("Producer", "")
                    })
                
                # Extract text from each page
                for page_num, page in enumerate(pdf.pages, 1):
                    try:
                        page_text = page.extract_text()
                        if page_text:
                            # Clean and process page text
                            page_text = self._clean_text(page_text)
                            text_parts.append(page_text)
                            
                            # Store page information
                            metadata["pages"].append({
                                "page_number": page_num,
                                "text_length": len(page_text),
                                "has_tables": len(page.extract_tables()) > 0,
                                "has_images": len(page.images) > 0
                            })
                        else:
                            logger.warning(f"No text found on page {page_num}")
                            
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num}: {str(e)}")
                        continue
                
                full_text = "\n\n".join(text_parts)
                metadata["text_length"] = len(full_text)
                metadata["extraction_success"] = len(text_parts) > 0
                
                return full_text, metadata
                
        except Exception as e:
            logger.error(f"pdfplumber extraction failed: {str(e)}")
            return "", metadata
    
    def _extract_with_pypdf2(self, pdf_file: io.BytesIO) -> Tuple[str, Dict[str, Any]]:
        """Extract text using PyPDF2 (fallback method)."""
        
        text_parts = []
        metadata = {
            "extraction_method": "pypdf2",
            "pages": [],
            "total_pages": 0
        }
        
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            metadata["total_pages"] = len(pdf_reader.pages)
            
            # Extract metadata
            if pdf_reader.metadata:
                metadata.update({
                    "title": pdf_reader.metadata.get("/Title", ""),
                    "author": pdf_reader.metadata.get("/Author", ""),
                    "subject": pdf_reader.metadata.get("/Subject", ""),
                    "creator": pdf_reader.metadata.get("/Creator", ""),
                    "producer": pdf_reader.metadata.get("/Producer", "")
                })
            
            # Extract text from each page
            for page_num, page in enumerate(pdf_reader.pages, 1):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        page_text = self._clean_text(page_text)
                        text_parts.append(page_text)
                        
                        metadata["pages"].append({
                            "page_number": page_num,
                            "text_length": len(page_text)
                        })
                    else:
                        logger.warning(f"No text found on page {page_num}")
                        
                except Exception as e:
                    logger.warning(f"Error extracting text from page {page_num}: {str(e)}")
                    continue
            
            full_text = "\n\n".join(text_parts)
            metadata["text_length"] = len(full_text)
            metadata["extraction_success"] = len(text_parts) > 0
            
            return full_text, metadata
            
        except Exception as e:
            logger.error(f"PyPDF2 extraction failed: {str(e)}")
            return "", metadata
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text."""
        if not text:
            return ""
        
        # Remove excessive whitespace
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line:  # Skip empty lines
                # Remove excessive spaces
                line = ' '.join(line.split())
                cleaned_lines.append(line)
        
        # Join with single newlines and normalize spacing
        cleaned_text = '\n'.join(cleaned_lines)
        
        # Remove excessive newlines (more than 2 consecutive)
        import re
        cleaned_text = re.sub(r'\n{3,}', '\n\n', cleaned_text)
        
        return cleaned_text.strip()
    
    def extract_page_text(self, pdf_file: io.BytesIO, page_number: int) -> str:
        """Extract text from a specific page."""
        try:
            with pdfplumber.open(pdf_file) as pdf:
                if 1 <= page_number <= len(pdf.pages):
                    page = pdf.pages[page_number - 1]
                    page_text = page.extract_text()
                    return self._clean_text(page_text) if page_text else ""
                else:
                    raise ValueError(f"Page {page_number} not found in PDF")
                    
        except Exception as e:
            logger.error(f"Error extracting page {page_number}: {str(e)}")
            return ""
    
    def get_pdf_info(self, pdf_file: io.BytesIO) -> Dict[str, Any]:
        """Get basic PDF information without extracting text."""
        try:
            with pdfplumber.open(pdf_file) as pdf:
                info = {
                    "total_pages": len(pdf.pages),
                    "metadata": pdf.metadata or {},
                    "has_images": any(len(page.images) > 0 for page in pdf.pages),
                    "has_tables": any(len(page.extract_tables()) > 0 for page in pdf.pages)
                }
                return info
                
        except Exception as e:
            logger.error(f"Error getting PDF info: {str(e)}")
            return {"error": str(e)}


# Global PDF processor instance
pdf_processor = PDFProcessor()