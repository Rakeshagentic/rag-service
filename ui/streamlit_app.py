import streamlit as st
import requests
import base64
import json
from typing import Dict, Any
import os

# Configure page
st.set_page_config(
    page_title="RAG System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# API Configuration
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

# Custom CSS
st.markdown("""
<style>
    .main-header {
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #1f77b4;
        margin-bottom: 2rem;
    }
    
    .upload-section {
        background-color: #f0f7ff;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #1f77b4;
        margin-bottom: 2rem;
    }
    
    .retrieval-section {
        background-color: #f8f9fa;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #28a745;
        margin-bottom: 2rem;
    }
    
    .result-box {
        background-color: #ffffff;
        padding: 1rem;
        border-radius: 8px;
        border: 1px solid #dee2e6;
        margin: 1rem 0;
    }
    
    .citation-box {
        background-color: #fff3cd;
        padding: 0.5rem;
        border-radius: 5px;
        border-left: 3px solid #ffc107;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<h1 class="main-header">🔍 SIVA/VENU RAG System</h1>', unsafe_allow_html=True)
    
    # Sidebar for navigation
    with st.sidebar:
        st.header("Navigation")
        page = st.selectbox(
            "Select Page",
            ["Document Upload", "Question & Retrieval", "System Status"]
        )
        
        # API Health Check
        st.subheader("API Status")
        if st.button("Check API Health"):
            try:
                response = requests.get(f"{API_BASE_URL}/health/")
                if response.status_code == 200:
                    data = response.json()
                    st.success(f"API Status: {data['status']}")
                    st.json(data)
                else:
                    st.error("API not responding")
            except Exception as e:
                st.error(f"Cannot connect to API: {str(e)}")
    
    # Main content based on selected page
    if page == "Document Upload":
        document_upload_page()
    elif page == "Question & Retrieval":
        retrieval_page()
    elif page == "System Status":
        system_status_page()


def document_upload_page():
    """Document upload page."""
    
    st.markdown('<div class="upload-section">', unsafe_allow_html=True)
    st.header("📄 Document Upload & Ingestion")
    
    st.markdown("""
    Upload PDF documents or text files to add them to the knowledge base. 
    The system will automatically:
    - Extract text content
    - Create chunks using sentence window retrieval
    - Generate embeddings
    - Extract named entities (NER)
    - Store in vector database
    """)
    
    # File upload options
    upload_type = st.radio(
        "Select upload method:",
        ["Upload File", "Paste Text Content"]
    )
    
    if upload_type == "Upload File":
        uploaded_file = st.file_uploader(
            "Choose a PDF or text file",
            type=["pdf", "txt"],
            help="Supported formats: PDF, TXT"
        )
        
        if uploaded_file is not None:
            # Show file details
            st.info(f"File: {uploaded_file.name} | Size: {uploaded_file.size} bytes")
            
            # Additional metadata
            with st.expander("Additional Metadata (Optional)"):
                col1, col2 = st.columns(2)
                with col1:
                    author = st.text_input("Author")
                    category = st.text_input("Category")
                with col2:
                    tags = st.text_input("Tags (comma-separated)")
                    priority = st.selectbox("Priority", ["Low", "Medium", "High"])
                
                metadata = {
                    "author": author,
                    "category": category,
                    "tags": [tag.strip() for tag in tags.split(",") if tag.strip()],
                    "priority": priority.lower(),
                    "uploaded_via": "streamlit"
                }
            
            if st.button("Upload and Process Document", type="primary"):
                process_uploaded_file(uploaded_file, metadata)
    
    else:  # Paste Text Content
        st.subheader("Paste Text Content")
        
        filename = st.text_input("Document Name", value="pasted_content.txt")
        text_content = st.text_area(
            "Paste your text content here:",
            height=200,
            help="Paste any text content you want to add to the knowledge base"
        )
        
        if text_content.strip() and st.button("Process Text Content", type="primary"):
            process_text_content(filename, text_content)
    
    st.markdown('</div>', unsafe_allow_html=True)


def process_uploaded_file(uploaded_file, metadata: Dict[str, Any]):
    """Process uploaded file."""
    
    with st.spinner("Processing document..."):
        try:
            # Read and encode file
            file_bytes = uploaded_file.read()
            base64_content = base64.b64encode(file_bytes).decode('utf-8')
            
            # Prepare request
            request_data = {
                "filename": uploaded_file.name,
                "content": base64_content,
                "metadata": metadata
            }
            
            # Send to API
            response = requests.post(
                f"{API_BASE_URL}/ingestion/upload",
                json=request_data,
                timeout=120  # 2 minutes timeout for large files
            )
            
            if response.status_code == 200:
                result = response.json()
                
                st.success("✅ Document processed successfully!")
                
                # Show results
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Chunks Created", result["chunks_created"])
                with col2:
                    st.metric("Entities Extracted", result["entities_extracted"])
                with col3:
                    st.info(f"Document ID: {result['document_id'][:8]}...")
                
                st.write(f"**Message:** {result['message']}")
                
                # Store document ID in session state
                if "uploaded_documents" not in st.session_state:
                    st.session_state.uploaded_documents = []
                
                st.session_state.uploaded_documents.append({
                    "id": result["document_id"],
                    "filename": result["filename"],
                    "chunks": result["chunks_created"]
                })
                
            else:
                st.error(f"❌ Upload failed: {response.text}")
                
        except Exception as e:
            st.error(f"❌ Error processing file: {str(e)}")


def process_text_content(filename: str, text_content: str):
    """Process pasted text content."""
    
    with st.spinner("Processing text content..."):
        try:
            # Send to API
            response = requests.post(
                f"{API_BASE_URL}/ingestion/upload-text",
                params={
                    "filename": filename,
                    "text_content": text_content,
                    "metadata": json.dumps({"uploaded_via": "streamlit_text"})
                },
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                
                st.success("✅ Text content processed successfully!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Chunks Created", result["chunks_created"])
                with col2:
                    st.metric("Entities Extracted", result["entities_extracted"])
                
                st.write(f"**Message:** {result['message']}")
                
            else:
                st.error(f"❌ Processing failed: {response.text}")
                
        except Exception as e:
            st.error(f"❌ Error processing text: {str(e)}")


def retrieval_page():
    """Question and retrieval page."""
    
    st.markdown('<div class="retrieval-section">', unsafe_allow_html=True)
    st.header("❓ Question & Retrieval")
    
    st.markdown("""
    Ask questions about your uploaded documents. The system will:
    - Rephrase your question for better search
    - Perform semantic search across documents
    - Generate comprehensive answers with citations
    """)
    
    # Question input
    question = st.text_area(
        "Enter your question:",
        height=100,
        placeholder="What is the main topic discussed in the documents?"
    )
    
    # Advanced options
    with st.expander("Advanced Options"):
        col1, col2 = st.columns(2)
        
        with col1:
            section = st.text_input(
                "Section Focus",
                help="Specific section or topic to focus on"
            )
            
            top_k = st.slider(
                "Number of Results",
                min_value=1,
                max_value=20,
                value=5,
                help="Number of relevant chunks to use for answer generation"
            )
            
            similarity_threshold = st.slider(
                "Similarity Threshold",
                min_value=0.3,
                max_value=1.0,
                value=0.7,
                step=0.1,
                help="Minimum similarity score for results"
            )
        
        with col2:
            max_chunks = st.slider(
                "Max Chunks to Consider",
                min_value=10,
                max_value=100,
                value=50,
                help="Maximum number of chunks to evaluate"
            )
            
            persona = st.selectbox(
                "Response Persona",
                ["helpful assistant", "expert analyst", "technical writer", "teacher"],
                help="Style of response generation"
            )
            
            tone = st.selectbox(
                "Response Tone",
                ["professional and engaging", "casual and friendly", "formal and precise", "conversational"],
                help="Tone for the generated response"
            )
    
    # Process question
    if question.strip() and st.button("🔍 Search and Generate Answer", type="primary"):
        process_question(question, section, top_k, max_chunks, similarity_threshold, persona, tone)
    
    # Question rephrasing preview
    if question.strip():
        with st.expander("Preview Question Rephrasing"):
            if st.button("Preview Rephrased Question"):
                preview_question_rephrase(question, section)
    
    st.markdown('</div>', unsafe_allow_html=True)


def process_question(question: str, section: str, top_k: int, max_chunks: int, 
                    similarity_threshold: float, persona: str, tone: str):
    """Process user question and generate response."""
    
    with st.spinner("Searching and generating answer..."):
        try:
            # Prepare request
            request_data = {
                "question": question,
                "section": section if section else None,
                "filters": None,  # Could be extended for more filters
                "top_k": top_k,
                "max_chunks": max_chunks,
                "similarity_threshold": similarity_threshold
            }
            
            # Send to API
            response = requests.post(
                f"{API_BASE_URL}/retrieval/query",
                json=request_data,
                timeout=120
            )
            
            if response.status_code == 200:
                result = response.json()
                
                # Display results
                st.success("✅ Answer generated successfully!")
                
                # Show metrics
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Context Used", result["context_used"])
                with col2:
                    st.metric("Total Results", result["total_results"])
                with col3:
                    st.metric("Results Returned", len(result["results"]))
                
                # Show rephrased question
                if result["rephrased_question"] != question:
                    st.info(f"**Rephrased Question:** {result['rephrased_question']}")
                
                # Display answer
                st.markdown("### 📝 Generated Answer")
                st.markdown('<div class="result-box">', unsafe_allow_html=True)
                st.markdown(result["answer"])
                st.markdown('</div>', unsafe_allow_html=True)
                
                # Display citations
                if result["citations"]:
                    st.markdown("### 📚 Citations")
                    for i, citation in enumerate(result["citations"], 1):
                        st.markdown(f'<div class="citation-box">', unsafe_allow_html=True)
                        st.markdown(f"**[{i}]** {citation['type']} - Page: {citation.get('page', 'N/A')} - Similarity: {citation['similarity']}")
                        st.markdown('</div>', unsafe_allow_html=True)
                
                # Display detailed results
                with st.expander("View Detailed Results"):
                    for i, result_item in enumerate(result["results"], 1):
                        st.markdown(f"**Result {i} (Score: {result_item['similarity_score']:.3f})**")
                        st.text_area(
                            f"Content {i}:",
                            value=result_item['chunk_text'],
                            height=150,
                            key=f"result_{i}"
                        )
                        
                        if result_item.get('page_number'):
                            st.caption(f"Page: {result_item['page_number']}")
                        
                        st.markdown("---")
                
            else:
                st.error(f"❌ Query failed: {response.text}")
                
        except Exception as e:
            st.error(f"❌ Error processing question: {str(e)}")


def preview_question_rephrase(question: str, section: str = None):
    """Preview how the question would be rephrased."""
    
    with st.spinner("Rephrasing question..."):
        try:
            request_data = {
                "question": question,
                "section": section,
                "filters": None
            }
            
            response = requests.post(
                f"{API_BASE_URL}/retrieval/rephrase",
                json=request_data,
                timeout=30
            )
            
            if response.status_code == 200:
                result = response.json()
                
                st.markdown("**Original Question:**")
                st.info(result["original_question"])
                
                st.markdown("**Rephrased Question:**")
                st.success(result["rephrased_question"])
                
            else:
                st.error(f"❌ Rephrasing failed: {response.text}")
                
        except Exception as e:
            st.error(f"❌ Error rephrasing question: {str(e)}")


def system_status_page():
    """System status and statistics page."""
    
    st.header("📊 System Status")
    
    # Database statistics
    if st.button("Refresh Statistics"):
        try:
            # Get database stats
            response = requests.get(f"{API_BASE_URL}/health/database")
            if response.status_code == 200:
                stats = response.json()
                
                st.subheader("Database Statistics")
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    st.metric("Documents", stats["documents"])
                with col2:
                    st.metric("Chunks", stats["chunks"])
                with col3:
                    st.metric("Q&A Pairs", stats["qa_pairs"])
                with col4:
                    st.metric("Vector Index Size", stats["vector_index_size"])
            
            # Get overall health
            response = requests.get(f"{API_BASE_URL}/health/")
            if response.status_code == 200:
                health = response.json()
                
                st.subheader("Service Health")
                
                # Overall status
                status_color = "🟢" if health["status"] == "healthy" else "🟡" if health["status"] == "degraded" else "🔴"
                st.markdown(f"{status_color} **Overall Status:** {health['status']}")
                
                # Individual services
                st.markdown("**Service Status:**")
                for service, status in health["services_status"].items():
                    status_icon = "✅" if status == "healthy" else "❌"
                    st.markdown(f"{status_icon} {service}: {status}")
                
                # Additional info
                st.markdown(f"**Version:** {health['version']}")
                st.markdown(f"**Last Check:** {health['timestamp']}")
                
        except Exception as e:
            st.error(f"❌ Error getting system status: {str(e)}")
    
    # Show uploaded documents from session state
    if "uploaded_documents" in st.session_state and st.session_state.uploaded_documents:
        st.subheader("Recently Uploaded Documents")
        
        for doc in st.session_state.uploaded_documents:
            st.markdown(f"- **{doc['filename']}** (ID: {doc['id'][:8]}...) - {doc['chunks']} chunks")


if __name__ == "__main__":
    main()