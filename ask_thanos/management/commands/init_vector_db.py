from django.core.management.base import BaseCommand
from ask_thanos.rag_system import DocumentInitializer, VectorDatabase
import os

class Command(BaseCommand):
    help = 'Initialize or update the vector database with support documents'
    
    def add_arguments(self, parser):
        parser.add_argument(
            '--document-path',
            type=str,
            default='/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt',
            help='Path to the support document'
        )
        parser.add_argument(
            '--rebuild',
            action='store_true',
            help='Rebuild the entire vector database'
        )
        parser.add_argument(
            '--collection-name',
            type=str,
            default='ecobank_support_v2',
            help='Name of the vector database collection'
        )
    
    def handle(self, *args, **options):
        document_path = options['document_path']
        rebuild = options['rebuild']
        collection_name = options['collection_name']
        
        if not os.path.exists(document_path):
            self.stdout.write(
                self.style.ERROR(f'Document file not found: {document_path}')
            )
            return
        
        # Initialize vector database
        vector_db = VectorDatabase(collection_name=collection_name)
        
        if rebuild:
            # Clear existing collection
            try:
                vector_db.client.delete_collection(collection_name)
                self.stdout.write(self.style.WARNING('Cleared existing collection'))
            except:
                pass
            
            # Recreate collection
            vector_db = VectorDatabase(collection_name=collection_name)
        
        # Check current state
        current_stats = vector_db.get_collection_stats()
        self.stdout.write(f'Current collection has {current_stats["total_documents"]} documents')
        
        if current_stats['total_documents'] == 0 or rebuild:
            # Initialize documents
            self.stdout.write('Initializing vector database...')
            chunks = DocumentInitializer.initialize_from_file(document_path, vector_db)
            
            # Print summary
            final_stats = vector_db.get_collection_stats()
            self.stdout.write(
                self.style.SUCCESS(
                    f'Successfully initialized vector database with {final_stats["total_documents"]} document chunks'
                )
            )
            
            # Print chunk breakdown
            chunk_types = {}
            for chunk in chunks:
                chunk_type = chunk.metadata.get('type', 'unknown')
                chunk_types[chunk_type] = chunk_types.get(chunk_type, 0) + 1
            
            self.stdout.write('Chunk breakdown by type:')
            for chunk_type, count in chunk_types.items():
                self.stdout.write(f'  {chunk_type}: {count} chunks')
        else:
            self.stdout.write(
                self.style.SUCCESS('Vector database already initialized')
            )

# Test and debugging utilities
class RAGTestUtils:
    """Utilities for testing and debugging your RAG system"""
    
    @staticmethod
    def test_retrieval(query: str, vector_db: VectorDatabase, top_k: int = 5):
        """Test document retrieval for a given query"""
        results = vector_db.search(query, top_k=top_k)
        
        print(f"\nQuery: '{query}'")
        print(f"Found {len(results)} relevant chunks:")
        print("-" * 50)
        
        for i, result in enumerate(results, 1):
            print(f"\n[{i}] Distance: {result['distance']:.4f}")
            print(f"Section: {result['metadata'].get('section', 'Unknown')}")
            print(f"Type: {result['metadata'].get('type', 'Unknown')}")
            print(f"Content: {result['content'][:200]}...")
            print("-" * 30)
    
    @staticmethod
    def analyze_document_coverage(vector_db: VectorDatabase):
        """Analyze what types of content are in your vector database"""
        
        # This would require querying all documents - implement based on your needs
        print("Document coverage analysis:")
        stats = vector_db.get_collection_stats()
        print(f"Total documents: {stats['total_documents']}")
        
        # You could extend this to show breakdown by section, type, etc.