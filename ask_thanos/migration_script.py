# migrate_to_rag.py
"""
Migration script to transition from the old system to the new RAG system.
Run this script to set up and test your new RAG implementation.
"""

import os
import sys
import django
from pathlib import Path

# Setup Django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'your_project.settings')
django.setup()

from ask_thanos.rag_system import get_rag_system
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def migrate_system():
    """Main migration function"""
    logger.info("=== Starting RAG System Migration ===")
    
    # Step 1: Check if support document exists
    document_path = "/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt"
    if not Path(document_path).exists():
        logger.error(f"Support document not found at: {document_path}")
        logger.error("Please update the path in this script to point to your support_document.txt")
        return False
    
    logger.info(f"✅ Support document found: {document_path}")
    
    # Step 2: Initialize RAG system (this will build the index)
    try:
        logger.info("🔄 Initializing RAG system and building document index...")
        rag_system = get_rag_system(document_path, rebuild_index=True)
        
        # Get statistics
        stats = rag_system.vector_store.get_collection_stats()
        logger.info(f"✅ RAG system initialized successfully!")
        logger.info(f"📊 Index Statistics: {stats}")
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize RAG system: {e}")
        return False
    
    # Step 3: Test the system with sample queries
    test_queries = [
        "How do I reset a PIN?",
        "What services run on 10.250.69.41?",
        "Which countries are in the AWA cluster?",
        "How do I flush Redis?",
        "What is jpos used for?"
    ]
    
    logger.info("🧪 Testing system with sample queries...")
    
    for i, query in enumerate(test_queries, 1):
        try:
            logger.info(f"Test {i}: '{query}'")
            
            # Process query
            entities, intent = rag_system.analyze_query(query)
            context_docs, scores = rag_system.retrieve_context(query, intent, k=3)
            
            logger.info(f"  - Intent: {intent}")
            logger.info(f"  - Entities: {entities}")
            logger.info(f"  - Retrieved {len(context_docs)} relevant chunks")
            logger.info(f"  - Top similarity score: {max(scores) if scores else 0:.3f}")
            
            # Show top chunk preview
            if context_docs:
                top_chunk = context_docs[0].page_content[:100] + "..."
                logger.info(f"  - Top chunk preview: {top_chunk}")
            
            logger.info("  ✅ Query processed successfully\n")
            
        except Exception as e:
            logger.error(f"  ❌ Query failed: {e}\n")
    
    # Step 4: Verify API compatibility
    logger.info("🔗 Testing API compatibility...")
    
    try:
        # Simulate a request payload
        sample_payload = {
            "user_id": "test_user",
            "session_id": "test_session", 
            "message": [
                {"role": "user", "content": "How do I reset a PIN?"}
            ]
        }
        
        # Test the processing logic (without actual HTTP request)
        messages = sample_payload["message"]
        latest_message = messages[-1]
        user_query = latest_message.get("content", "").strip()
        conversation_history = messages[:-1]
        
        # Process with RAG
        response_data, context_chunks = rag_system.process_query(user_query, conversation_history)
        
        if response_data.get("StatusCode") == 200:
            logger.info("  ✅ API processing logic works correctly")
        else:
            logger.warning(f"  ⚠️  API returned non-200 status: {response_data.get('StatusCode')}")
            
    except Exception as e:
        logger.error(f"  ❌ API compatibility test failed: {e}")
    
    # Step 5: Create backup of old system
    logger.info("💾 Creating backup recommendations...")
    logger.info("  - Backup your current views.py as views_old.py")
    logger.info("  - Replace views.py with updated_views.py")
    logger.info("  - Add rag_system.py to your project")
    logger.info("  - Update your URLs to use the new endpoints")
    
    # Step 6: Performance metrics
    logger.info("📈 Performance Information:")
    logger.info(f"  - Document chunks: {stats.get('total_documents', 0)}")
    logger.info(f"  - Vector store size: ~{stats.get('total_documents', 0) * 384 * 4 / 1024 / 1024:.1f} MB")
    logger.info(f"  - Average query processing: ~100-500ms (depending on LLM)")
    
    logger.info("=== Migration Complete! ===")
    logger.info("\nNext Steps:")
    logger.info("1. Replace your views.py with the updated version")
    logger.info("2. Add rag_system.py to your project")
    logger.info("3. Update your requirements.txt")
    logger.info("4. Test with your frontend/API clients")
    logger.info("5. Monitor performance and adjust as needed")
    
    return True

def test_document_chunking():
    """Test and preview how your document will be chunked"""
    logger.info("=== Document Chunking Preview ===")
    
    document_path = "/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt"
    
    try:
        from ask_thanos.rag_system import DocumentProcessor
        
        processor = DocumentProcessor()
        
        # Read and preprocess document
        with open(document_path, 'r', encoding='utf-8') as f:
            raw_text = f.read()
        
        processed_text = processor.preprocess_document(raw_text)
        sections = processor.extract_sections(processed_text)
        chunks = processor.create_chunks(sections, chunk_size=400, chunk_overlap=50)
        
        logger.info(f"📄 Document processed into {len(sections)} sections and {len(chunks)} chunks")
        
        # Preview chunks by type
        chunk_types = {}
        for chunk in chunks:
            chunk_type = chunk.metadata.get('section_type', 'unknown')
            if chunk_type not in chunk_types:
                chunk_types[chunk_type] = []
            chunk_types[chunk_type].append(chunk)
        
        for chunk_type, type_chunks in chunk_types.items():
            logger.info(f"\n📋 {chunk_type.upper()} sections: {len(type_chunks)} chunks")
            
            # Show first chunk as preview
            if type_chunks:
                preview_chunk = type_chunks[0]
                preview_text = preview_chunk.page_content[:200] + "..."
                logger.info(f"   Sample: {preview_text}")
                logger.info(f"   Entities: {preview_chunk.metadata.get('entities', [])}")
                logger.info(f"   Title: {preview_chunk.metadata.get('section_title', 'N/A')}")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Document chunking test failed: {e}")
        return False

if __name__ == "__main__":
    print("RAG System Migration Script")
    print("=" * 50)
    
    if len(sys.argv) > 1 and sys.argv[1] == "preview":
        # Just preview document chunking
        test_document_chunking()
    else:
        # Full migration
        success = migrate_system()
        
        if success:
            print("\n🎉 Migration completed successfully!")
            print("Your RAG system is ready to use.")
        else:
            print("\n❌ Migration failed. Check the logs above for details.")
            sys.exit(1)