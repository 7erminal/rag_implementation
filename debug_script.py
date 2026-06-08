# debug_zero_results.py
"""
Debug script to identify why you're getting zero search results
"""

import os
import sys
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def debug_document_processing():
    """Check if document is being processed at all"""
    print("=== DEBUGGING ZERO RESULTS ISSUE ===")
    
    document_path = "/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt"
    
    # Step 1: Basic file check
    if not os.path.exists(document_path):
        print(f"❌ CRITICAL: Document file doesn't exist at {document_path}")
        return False
    
    with open(document_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"✅ Document exists: {len(content)} characters")
    
    # Step 2: Check what sections are being extracted
    import re
    
    print("\n--- Testing Section Extraction Patterns ---")
    
    # Test the patterns from your current implementation
    patterns = [
        (r'## SECTION: ([A-Z_]+)(.*?)(?=## SECTION:|$)', 'SECTION markers'),
        (r'## (\d+\..*?)(?=\n)(.*?)(?=##|\[|$)', 'Numbered sections'), 
        (r'## (.*?)\n(.*?)(?=##|$)', 'General ## headers'),
        (r'\[([A-Z\s]+)\](.*?)(?=\[|##|$)', 'Bracketed [SECTION]'),
    ]
    
    total_matches = 0
    for pattern, name in patterns:
        matches = re.findall(pattern, content, re.DOTALL)
        print(f"{name}: {len(matches)} matches")
        total_matches += len(matches)
        
        # Show first match details
        if matches:
            first_match = matches[0]
            if isinstance(first_match, tuple) and len(first_match) == 2:
                title, body = first_match
                print(f"  First match: '{title[:50]}' -> {len(body.strip())} chars")
    
    if total_matches == 0:
        print("❌ CRITICAL: NO SECTIONS EXTRACTED! This explains zero results.")
        print("\nYour document format doesn't match the extraction patterns.")
        print("Let's check what your document actually looks like...")
        
        # Show actual document structure
        lines = content.split('\n')
        print(f"\nDocument has {len(lines)} lines. First 20 lines:")
        for i, line in enumerate(lines[:20]):
            if line.strip():
                print(f"  {i+1:2d}: {line[:80]}")
        
        return False
    
    print(f"✅ Found {total_matches} total sections")
    return True

def debug_chromadb_directly():
    """Test ChromaDB directly with simple data"""
    print("\n--- Testing ChromaDB Directly ---")
    
    try:
        import chromadb
        from chromadb.config import Settings
        from sentence_transformers import SentenceTransformer
        
        # Create test client
        client = chromadb.PersistentClient(
            path="./debug_chroma",
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Delete any existing test collection
        try:
            client.delete_collection("debug_test")
        except:
            pass
        
        # Create fresh collection
        collection = client.create_collection("debug_test")
        
        # Add test documents that should definitely match
        test_docs = [
            "How to reset a PIN: Login to database and update pin_status to 2",
            "Server 10.250.69.41 handles Pesalink inbound requests",
            "AWA cluster includes Ghana, Liberia, Gambia, Sierra Leone",
            "JPOS service is used for bank-to-wallet transactions",
            "To disable cross currency transactions, update mul_ccy_transfer_allow table"
        ]
        
        # Generate embeddings
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode(test_docs).tolist()
        
        # Add to collection
        collection.add(
            documents=test_docs,
            embeddings=embeddings,
            ids=[f"test_{i}" for i in range(len(test_docs))],
            metadatas=[{"type": "test"} for _ in test_docs]
        )
        
        print(f"✅ Added {len(test_docs)} test documents")
        print(f"✅ Collection count: {collection.count()}")
        
        # Test search
        test_queries = [
            "How do I reset a PIN?",
            "What server handles Pesalink?", 
            "Which countries are in AWA?",
            "What is JPOS used for?",
            "How do I disable cross currency transactions?",
            "Where is the transaction status scheduler?"
        ]
        
        print("\n--- Testing Search ---")
        for query in test_queries:
            query_embedding = model.encode([query]).tolist()[0]
            
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=2,
                include=["documents", "distances"]
            )
            
            print(f"Query: '{query}'")
            if results['documents'] and len(results['documents'][0]) > 0:
                for i, (doc, distance) in enumerate(zip(results['documents'][0], results['distances'][0])):
                    similarity = 1 - distance
                    print(f"  Result {i+1}: {doc[:60]}... (similarity: {similarity:.3f})")
            else:
                print("  ❌ No results!")
        
        # Cleanup
        client.delete_collection("debug_test")
        import shutil
        if os.path.exists("./debug_chroma"):
            shutil.rmtree("./debug_chroma")
        
        return True
        
    except Exception as e:
        print(f"❌ ChromaDB test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def debug_your_rag_system():
    """Debug your actual RAG system step by step"""
    print("\n--- Testing Your RAG System ---")
    
    try:
        # Add current directory to path to import your modules
        sys.path.insert(0, '.')
        
        # Try to import your system
        try:
            from ask_thanos.rag_system import get_rag_system
            print("✅ Successfully imported your RAG system")
        except ImportError as e:
            print(f"❌ Cannot import your RAG system: {e}")
            try:
                from fixed_rag_system import get_rag_system
                print("✅ Using fixed RAG system instead")
            except ImportError:
                print("❌ Cannot import fixed RAG system either")
                return False
        
        # Initialize system
        document_path = "/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt"
        
        print("Initializing RAG system...")
        rag_system = get_rag_system(document_path, rebuild_index=True)
        
        # Check if documents were actually added
        stats = rag_system.vector_store.get_collection_stats()
        print(f"Vector store stats: {stats}")
        
        if stats["total_documents"] == 0:
            print("❌ CRITICAL: Zero documents in vector store!")
            print("The issue is in document processing/chunking.")
            return False
        
        print(f"✅ Vector store has {stats['total_documents']} documents")
        
        # Test a simple query
        test_query = "Where do I check the transaction status scheduler?"
        print(f"\nTesting query: '{test_query}'")
        
        # Step-by-step debugging
        entities, intent = rag_system.analyze_query(test_query)
        print(f"Analysis: intent={intent}, entities={entities}")
        
        docs, scores = rag_system.retrieve_context(test_query, intent, k=3)
        print(f"Retrieved {len(docs)} documents")
        
        if len(docs) == 0:
            print("❌ CRITICAL: retrieve_context returned zero documents!")
            
            # Test direct vector store search
            print("Testing direct vector store search...")
            direct_results = rag_system.vector_store.similarity_search(test_query, k=5)
            print(f"Direct search returned {len(direct_results)} results")
            
            if len(direct_results) == 0:
                print("❌ Even direct search returns zero results!")
                print("Issue is definitely in the vector store or embeddings.")
            else:
                print("✅ Direct search works, issue is in retrieve_context filtering")
                
        else:
            print("✅ Retrieved documents successfully")
            for i, (doc, score) in enumerate(zip(docs, scores)):
                section = doc.metadata.get('section_title', 'Unknown')
                print(f"  Doc {i+1}: {section} (score: {score:.3f})")
                print(f"    Content preview: {doc.page_content[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing RAG system: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("🔍 Debugging Zero Results Issue")
    print("=" * 50)
    
    # Test 1: Document processing
    if not debug_document_processing():
        print("\n💡 SOLUTION: Your document format doesn't match the extraction patterns.")
        print("Either:")
        print("1. Restructure your document to use the format I provided, OR") 
        print("2. Fix the regex patterns to match your actual document format")
        return
    
    # Test 2: ChromaDB basics
    if not debug_chromadb_directly():
        print("\n💡 SOLUTION: ChromaDB or embedding model issues.")
        print("Check your ChromaDB and sentence-transformers installation.")
        return
    
    # Test 3: Your RAG system
    debug_your_rag_system()
    
    print("\n" + "=" * 50)
    print("🎯 DIAGNOSIS COMPLETE")

if __name__ == "__main__":
    main()