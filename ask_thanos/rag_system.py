# rag_system.py
import os
import json
import logging
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path

# Core libraries
import spacy
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import pipeline
import chromadb
from chromadb.config import Settings

# Text processing
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document

logger = logging.getLogger("django")

@dataclass
class ChunkMetadata:
    """Metadata for document chunks"""
    chunk_id: str
    section_type: str
    section_title: str
    source: str
    chunk_index: int
    total_chunks: int
    entities: str
    keywords: str

class ImprovedDocumentProcessor:
    """Handles document preprocessing and chunking"""
    
    def __init__(self):
        try:
            logger.info("Loading spaCy model...")
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.error("spaCy model not found. Run: python -m spacy download en_core_web_sm")
            raise
        
    def preprocess_document(self, raw_text: str) -> str:
        """Clean and structure the document"""
        logger.info("Preprocessing document...")
        # Remove excessive whitespace while preserving structure
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', raw_text)  # Multiple newlines to double
        text = re.sub(r'[ \t]+', ' ', text)  # Multiple spaces/tabs to single space
        text = text.strip()
        
        return text
    
    def extract_sections(self, text: str) -> List[Dict]:
        """Extract sections using improved patterns"""
        sections = []
        logger.info("Extracting sections from document...")
        
        # Method 1: Extract by SECTION: markers (if using improved document structure)
        section_pattern = r'## SECTION: ([A-Z_]+)(.*?)(?=## SECTION:|$)'
        section_matches = re.findall(section_pattern, text, re.DOTALL)
        
        for section_type, content in section_matches:
            logger.info(f"Found section: {section_type}")
            sections.append({
                'title': section_type.replace('_', ' ').title(),
                'type': section_type.lower(),
                'content': content.strip()
            })
        
        logger.info(f"Sections found with SECTION markers: {len(sections)}")
        
        # Method 2: If no SECTION markers found, try original document format
        if not sections:
            logger.info("No SECTION markers found, trying original document format")
            # Extract main numbered sections
            main_section_pattern = r'## (\d+\..*?)(?=\n)(.*?)(?=##|\[|$)'
            main_matches = re.findall(main_section_pattern, text, re.DOTALL)
            
            for title, content in main_matches:
                logger.info(f"Found main section: {title.strip()}")
                sections.append({
                    'title': title.strip(),
                    'type': 'main_section',
                    'content': content.strip()
                })
            
            # Extract special bracketed sections
            special_sections = self._extract_special_sections(text)
            sections.extend(special_sections)
        
        # Method 3: If still no sections, split by major headers
        if not sections:
            logger.info("No sections found yet, splitting by general headers")
            header_pattern = r'## (.*?)\n(.*?)(?=##|$)'
            header_matches = re.findall(header_pattern, text, re.DOTALL)
            
            for title, content in header_matches:
                logger.info(f"Found general header section: {title.strip()}")
                sections.append({
                    'title': title.strip(),
                    'type': 'general',
                    'content': content.strip()
                })
        
        logger.info(f"Extracted {len(sections)} sections from document")
        for i, section in enumerate(sections):
            logger.info(f"Section {i+1}: {section['title'][:50]}... (type: {section['type']}, length: {len(section['content'])})")
        
        return sections
    
    def _extract_special_sections(self, text: str) -> List[Dict]:
        """Extract sections marked with [SECTION_NAME]"""
        special_sections = []
        logger.info("Extracting special bracketed sections...")
        
        # Map of patterns to section types
        section_patterns = [
            (r'\[GENERAL KNOWLEDGE\](.*?)(?=\[|##|$)', 'reference', 'General Knowledge'),
            (r'\[SERVERS AND THEIR SERVICES\](.*?)(?=\[|##|$)', 'server_config', 'Server Configuration'),
            (r'\[ABOUT SERVICES\](.*?)(?=\[|##|$)', 'service_info', 'Service Information'),
            (r'\[HOW TO\](.*?)(?=\[|##|$)', 'procedure', 'Procedures'),
            (r'### \*\*COUNTRIES\*\*(.*?)(?=###|\[|##|$)', 'reference', 'Countries and Clusters'),
            (r'### \*\*WEBLOGIC SERVERS\*\*(.*?)(?=###|\[|##|$)', 'server_config', 'WebLogic Servers'),
        ]
        
        for pattern, section_type, title in section_patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            for match in matches:
                if match.strip():
                    special_sections.append({
                        'title': title,
                        'type': section_type,
                        'content': match.strip()
                    })
        
        return special_sections
    
    def create_smart_chunks(self, sections: List[Dict], chunk_size: int = 500, chunk_overlap: int = 50) -> List[Document]:
        """Create intelligent chunks based on content type"""
        all_chunks = []
        logger.info("Creating smart chunks from sections...")
        
        for section in sections:
            section_type = section['type']
            content = section['content']
            title = section['title']
            
            # Different chunking strategies based on section type
            logger.info(f"Chunking section '{title}' of type '{section_type}'")
            if section_type == 'procedure':
                chunks = self._chunk_procedures(content, title)
            elif section_type == 'server_config':
                chunks = self._chunk_server_info(content, title)
            elif section_type == 'server_configuration':
                chunks = self._chunk_server_info(content, title)
            elif section_type == 'service_descriptions':
                logger.info("Chunking service descriptions...")
                chunks = self._chunk_service_description(content, title)
            elif section_type == 'reference':
                chunks = self._chunk_reference_data(content, title)
            elif section_type == 'troubleshooting':
                chunks = self._chunk_troubleshooting(content, title)
            elif section_type == 'resolved_tickets':
                chunks = self._chunk_tickets(content, title)
            else:
                chunks = self._chunk_general_content(content, title, chunk_size, chunk_overlap)
            
            # Convert to Document objects with metadata
            for i, chunk_text in enumerate(chunks):
                if not chunk_text.strip():
                    continue
                    
                # Extract entities and keywords
                entities, keywords = self._extract_metadata(chunk_text)
                
                # Create metadata (ensuring all values are strings)
                metadata = ChunkMetadata(
                    chunk_id=f"{section_type}_{i}",
                    section_type=section_type,
                    section_title=title,
                    source="support_document.txt",
                    chunk_index=i,
                    total_chunks=len(chunks),
                    entities=", ".join(entities),
                    keywords=", ".join(keywords)
                ).__dict__
                
                # Add full chunk with title context
                full_chunk_text = f"Section: {title}\n\n{chunk_text}"
                
                chunk_doc = Document(
                    page_content=full_chunk_text,
                    metadata=metadata
                )
                all_chunks.append(chunk_doc)
        
        logger.info(f"Created {len(all_chunks)} total chunks from {len(sections)} sections")
        return all_chunks

    def _chunk_procedures(self, content: str, title: str) -> List[str]:
        """Chunk procedural content keeping steps together"""
        chunks = []
        logger.info("Chunking procedural content...")
        
        # Split by procedure headers (###)
        procedures = re.split(r'\n### ', content)
        
        for procedure in procedures:
            if not procedure.strip():
                continue
                
            # Add back the ### if it was split
            if not procedure.startswith('###'):
                procedure = '### ' + procedure
                
            chunks.append(procedure.strip())
        
        return chunks if chunks else [content]
    
    def _chunk_server_info(self, content: str, title: str) -> List[str]:
        """Chunk server information keeping each server config together"""
        chunks = []
        logger.info("Chunking server information...")
        
        # Split by server entries (looking for IP patterns or **Server** patterns)
        server_pattern = r'(?=(?:\*\*\d+\.\d+\.\d+\.\d+\*\*|### \*\*|^- \*\*))'
        server_chunks = re.split(server_pattern, content, flags=re.MULTILINE)
        
        for chunk in server_chunks:
            if chunk.strip() and len(chunk.strip()) > 10:
                chunks.append(chunk.strip())
        
        return chunks if chunks else [content]
    
    def _chunk_server_config_info(self, content: str, title: str) -> List[str]:
        """Chunk server information keeping each server config together"""
        chunks = []
        logger.info("Chunking server configuration information...")
        
        # Split by server entries (looking for IP patterns or **Server** patterns)
        server_pattern = r'\n### '
        server_chunks = re.split(server_pattern, content, flags=re.MULTILINE)
        
        for chunk in server_chunks:
            if chunk.strip() and len(chunk.strip()) > 10:
                chunks.append(chunk.strip())
        
        return chunks if chunks else [content]
    
    def _chunk_service_description(self, content: str, title: str) -> List[str]:
        """Chunk server information keeping each server config together"""
        chunks = []
        logger.info("Chunking service description information...")
        
        # Split by server entries (looking for IP patterns or **Server** patterns)
        server_pattern = r'\n### '
        server_chunks = re.split(server_pattern, content, flags=re.MULTILINE)
        
        for chunk in server_chunks:
            if chunk.strip() and len(chunk.strip()) > 10:
                logger.info(f"Service description chunk: {chunk}...")
                chunks.append(chunk.strip())
        
        return chunks if chunks else [content]
    
    def _chunk_reference_data(self, content: str, title: str) -> List[str]:
        """Chunk reference data like country clusters"""
        chunks = []
        logger.info("Chunking reference data...")
        
        # Split by cluster or major groupings
        cluster_pattern = r'(?=- \*\*[A-Z]+ Cluster)'
        cluster_chunks = re.split(cluster_pattern, content)
        
        for chunk in cluster_chunks:
            if chunk.strip() and len(chunk.strip()) > 10:
                chunks.append(chunk.strip())
        
        return chunks if chunks else [content]
    
    def _chunk_troubleshooting(self, content: str, title: str) -> List[str]:
        """Chunk troubleshooting content keeping steps together"""
        chunks = []
        logger.info("Chunking troubleshooting content...")
        
        # Split by procedure headers (###)
        procedures = re.split(r'\n### ', content)
        
        for procedure in procedures:
            if not procedure.strip():
                continue
                
            # Add back the ### if it was split
            if not procedure.startswith('###'):
                procedure = '### ' + procedure
                
            chunks.append(procedure.strip())
        
        return chunks if chunks else [content]
    
    def _chunk_tickets(self, content: str, title: str) -> List[str]:
        """Chunk troubleshooting content keeping steps together"""
        chunks = []
        logger.info("Chunking resolved tickets content...")
        
        # Split by procedure headers (###)
        procedures = re.split(r'\n### ', content)
        
        for procedure in procedures:
            if not procedure.strip():
                continue
                
            # Add back the ### if it was split
            if not procedure.startswith('###'):
                procedure = '### ' + procedure
                
            chunks.append(procedure.strip())
        
        return chunks if chunks else [content]
    
    def _chunk_general_content(self, content: str, title: str, chunk_size: int, chunk_overlap: int) -> List[str]:
        """Default chunking for general content"""
        logger.info("Chunking general content...")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "! ", "? ", ", ", " ", ""]
        )
        
        return splitter.split_text(content)
    
    def _extract_metadata(self, text: str) -> Tuple[List[str], List[str]]:
        """Extract entities and keywords from text"""
        logger.info("Extracting metadata from chunk...")
        try:
            doc = self.nlp(text)
            
            # Extract entities
            entities = [ent.text for ent in doc.ents if ent.label_ in ['ORG', 'PERSON', 'GPE', 'PRODUCT']]
            
            # Extract keywords (important nouns and technical terms)
            keywords = []
            for token in doc:
                logger.debug(f"Token: {token.text}, POS: {token.pos_}, Stop: {token.is_stop}, Punct: {token.is_punct}")
                if (token.pos_ in ['NOUN', 'PROPN'] and 
                    not token.is_stop and 
                    not token.is_punct and 
                    len(token.text) > 2 and
                    token.text.lower() not in ['section', 'description', 'purpose']):
                    keywords.append(token.lemma_.lower())
            
            # Add technical patterns
            technical_patterns = [
                r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',  # IP addresses
                r'\b[A-Z]{2,4}\b',  # Acronyms
                r'/[a-z/]+',  # File paths
                r'\b\w+_\w+\b',  # Underscore terms
            ]
            
            for pattern in technical_patterns:
                matches = re.findall(pattern, text)
                keywords.extend([match.lower() for match in matches])
            
            # Remove duplicates and limit
            entities = list(set(entities))[:5]
            keywords = list(set(keywords))[:10]

            logger.info(f"Extracted entities: {entities}")
            logger.info(f"Extracted keywords: {keywords}")
            
            return entities, keywords
            
        except Exception as e:
            logger.error(f"Error extracting metadata: {e}")
            return [], []


class EnhancedRAGSystem:
    """Enhanced RAG system with better document processing"""
    
    def __init__(self, document_path: str, rebuild_index: bool = False):
        logger.info("Initializing Enhanced RAG System...")
        self.document_path = document_path
        
        # Initialize components
        self.processor = ImprovedDocumentProcessor()
        self.vector_store = VectorStore()
        
        # Load models with error handling
        try:
            logger.info("Loading spaCy model for query analysis...")
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.error("spaCy model not found")
            raise
            
        try:
            logger.info("Loading intent classifier model...")
            self.intent_classifier = pipeline(
                "zero-shot-classification", 
                model="facebook/bart-large-mnli"
            )
        except Exception as e:
            logger.error(f"Error loading intent classifier: {e}")
            raise
        
        # Initialize or load document index
        self._initialize_system(rebuild_index)
    
    def _initialize_system(self, rebuild_index: bool = False):
        """Initialize the RAG system"""
        logger.info("Checking vector store status...")
        stats = self.vector_store.get_collection_stats()
        if rebuild_index or stats["total_documents"] == 0:
            logger.info("Building/rebuilding document index...")
            self._build_index()
        else:
            logger.info(f"Using existing index with {stats['total_documents']} documents")
    
    def _build_index(self):
        """Build the document index from scratch"""
        logger.info("Building document index...")
        try:
            # Read document
            if not os.path.exists(self.document_path):
                raise FileNotFoundError(f"Document not found: {self.document_path}")
                
            with open(self.document_path, 'r', encoding='utf-8') as f:
                raw_text = f.read()
            
            logger.info(f"Read document: {len(raw_text)} characters")
            
            # Process document
            processed_text = self.processor.preprocess_document(raw_text)
            sections = self.processor.extract_sections(processed_text)
            
            if not sections:
                logger.error("No sections extracted from document!")
                raise ValueError("Document processing failed - no sections found")
            
            chunks = self.processor.create_smart_chunks(sections, chunk_size=300, chunk_overlap=30)
            
            if not chunks:
                logger.error("No chunks created from sections!")
                raise ValueError("Chunking failed - no chunks created")
            
            logger.info(f"Created {len(chunks)} chunks from {len(sections)} sections")
            
            # Clear and rebuild collection
            try:
                logger.info("Clearing existing collection...{self.vector_store.collection_name}")
                self.vector_store.client.delete_collection(self.vector_store.collection_name)
                logger.info("Deleted existing collection")
            except Exception as e:
                logger.info(f"Collection didn't exist: {e}")
            
            # Create fresh collection
            self.vector_store.collection = self.vector_store.client.create_collection(
                name=self.vector_store.collection_name,
                metadata={"description": "Support documentation chunks", "version": "3.0"}
            )
            
            # Add documents
            self.vector_store.add_documents(chunks)
            
            # Verify addition
            final_count = self.vector_store.get_collection_stats()["total_documents"]
            logger.info(f"Successfully built index with {final_count} chunks")
            
            if final_count == 0:
                raise ValueError("No documents were added to vector store!")
            
        except Exception as e:
            logger.error(f"Error building index: {e}")
            raise
    
    def analyze_query(self, query: str) -> Tuple[List[str], str]:
        """Analyze query for entities and intent"""
        try:
            # Extract entities
            doc = self.nlp(query)
            entities = [ent.text for ent in doc.ents]
            
            # Classify intent with better categories
            intents = [
                "troubleshooting", "procedural", "server_info", 
                "configuration", "reference", "general"
            ]
            result = self.intent_classifier(query, intents)
            logger.info(f"Intent classification result: {result}")
            logger.info(f"Scores: {result['scores']}, Labels: {result['labels']}")
            intent = result['labels'][0]
            
            return entities, intent
            
        except Exception as e:
            logger.error(f"Error analyzing query: {e}")
            return [], "general"
    
    def retrieve_context(self, query: str, intent: str, k: int = 5) -> Tuple[List[Document], List[float]]:
        """Retrieve relevant context with better filtering"""
        try:
            # Enhanced section type mapping
            logger.info(f"Retrieving context for intent: {intent}")
            section_type_mapping = {
                "troubleshooting": ["procedure", "server_configuration", "troubleshooting", "server_config", "resolved_tickets", "main_section", "general"],
                "procedural": ["procedure", "main_section", "general"],
                "server_info": ["server_config", "server_configuration", "service_description", "main_section", "general"], 
                "configuration": ["server_config", "main_section", "general"],
                "reference": ["server_configuration", "service_description", "general", "troubleshooting", "resolved_tickets"],
                "general": None  # Search all sections
            }
            
            section_types = section_type_mapping.get(intent)
            logger.info(f"Using section types for retrieval: {section_types if section_types else 'All sections'}")
            
            logger.info(f"Performing similarity search for query: {query} with k={k}")
            # First try with filtering
            results = self.vector_store.similarity_search(
                query=query,
                k=k,
                section_types=section_types
            )
            
            # If filtering returns nothing, try without filtering
            if not results or len(results) == 0:
                logger.warning(f"No results with filtering for query: {query}, trying without filter")
                results = self.vector_store.similarity_search(
                    query=query,
                    k=k,
                    section_types=None  # Search all types
                )
            
            if not results:
                logger.warning(f"No results found even without filtering for query: {query}")
                return [], []
            logger.info(f"Similarity scores: {[score for _, score in results]}")
            
            documents = [result[0] for result in results]
            scores = [result[1] for result in results]
            
            logger.info(f"Retrieved {len(documents)} documents with scores: {[round(s, 3) for s in scores]}")
            
            return documents, scores
            
        except Exception as e:
            logger.error(f"Error retrieving context: {e}")
            return [], []
    
    def build_prompt(self, query: str, context_docs: List[Document], entities: List[str], intent: str, conversation_history: List[Dict] = None) -> str:
        """Build enhanced prompt for the LLM"""
        
        if not context_docs:
            context_text = "No relevant documentation found for this query."
        else:
            context_parts = []
            for i, doc in enumerate(context_docs, 1):
                section_title = doc.metadata.get('section_title', 'Unknown')
                content = doc.page_content
                context_parts.append(f"[Reference {i}: {section_title}]\n{content}")
            
            context_text = "\n\n".join(context_parts)
        
        # Build conversation context
        history_text = ""
        if conversation_history and len(conversation_history) > 0:
            recent_history = conversation_history[-3:]  # Last 3 messages
            history_context = []
            for msg in recent_history:
                role = msg.get('role', 'user').title()
                content = msg.get('content', '')[:200] + ('...' if len(msg.get('content', '')) > 200 else '')
                history_context.append(f"{role}: {content}")
            history_text = f"\n**Recent Conversation**:\n{chr(10).join(history_context)}\n"
        
        prompt = f"""You are an expert Ecobank technical support engineer. Provide accurate, helpful responses based ONLY on the provided documentation in a conversational friendly manner.   
                {history_text}
                **Current Query**: {query}
                **Intent**: {intent}
                **Key Entities**: {', '.join(entities) if entities else 'None detected'}

                **Available Documentation**:
                {context_text}

                **Instructions**:
                1. Answer ONLY using information from the provided documentation references
                2. For procedures, provide clear numbered steps exactly as documented
                3. For server information, include specific IP addresses and services
                4. For country/cluster queries, specify the exact cluster name (AWA, FWA, CESA1, ENG)
                5. If the documentation doesn't contain enough information, clearly state this limitation
                6. Use exact terminology from the documentation
                7. Reference specific sections when providing answers

                **Response Format**:
                - Start with a direct answer to the query
                - Provide step-by-step instructions if it's a procedure
                - Include relevant IP addresses, file paths, or technical details from the documentation
                - If unsure, ask for clarification rather than guessing

                Please provide your response as an friendly Ecobank technical support engineer:"""

        return prompt
    
    def process_query(self, query: str, conversation_history: List[Dict] = None) -> Tuple[Dict, List[Document]]:
        """Process a user query and return response"""
        try:
            logger.info(f"Processing query: {query}")
            
            # Step 1: Analyze query
            # Combine conversation history with current query
            history_preview = ""
            if conversation_history and len(conversation_history) > 0:
                recent_messages = conversation_history[-5:]
                history_preview = " | ".join([msg.get('content', '')[:100] for msg in recent_messages])
                if history_preview:
                    history_preview += " | " + query
            else:
                history_preview = query

            logger.info(f"Analyzing query with history preview: {history_preview}")
            entities, intent = self.analyze_query(history_preview)
            logger.info(f"Query analysis - Intent: {intent}, Entities: {entities}")
            
            # Step 2: Retrieve relevant context
            context_docs, similarity_scores = self.retrieve_context(history_preview, intent, k=5)
            logger.info(f"Retrieved {len(context_docs)} relevant documents")
            
            # Step 3: Build prompt
            prompt = self.build_prompt(query, context_docs, entities, intent, conversation_history)
            
            # Step 4: Generate response
            response_data = self._call_llm_api(prompt, conversation_history)
            
            # Add metadata to response
            if response_data.get("StatusCode") == 200:
                response_data["entities_found"] = entities
                response_data["intent"] = intent
                response_data["context_sources"] = [
                    {
                        "section": doc.metadata.get("section_title"),
                        "type": doc.metadata.get("section_type"), 
                        "similarity": round(score, 3)
                    }
                    for doc, score in zip(context_docs, similarity_scores)
                ]
                response_data["chunks_used"] = len(context_docs)
            
            return response_data, context_docs
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return {
                "StatusDesc": "Error",
                "Result": f"Error processing query: {str(e)}",
                "StatusCode": 500
            }, []
    
    def _call_llm_api(self, prompt: str, conversation_history: List[Dict] = None) -> Dict:
        """Call the LLM API with the generated prompt"""
        import requests
        
        try:
            # Prepare message history
            messages = []
            if conversation_history:
                messages.extend(conversation_history)
            
            messages.append({
                "role": "user",
                "content": prompt
            })
            
            payload = {
                "model": 'ecobankSupportModel',
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": 0.1,  # Lower temperature for more consistent responses
                    "top_p": 0.9
                }
            }
            
            logger.info(f"Making API request with {len(messages)} messages")
            
            api_url = "http://localhost:11434/api/chat"
            response = requests.post(api_url, json=payload, timeout=60)
            
            if response.status_code == 200:
                response_data = response.json()
                logger.info("API request successful")
                return {
                    "StatusDesc": "Success",
                    "Result": response_data,
                    "StatusCode": 200
                }
            else:
                logger.error(f"API request failed with status {response.status_code}")
                return {
                    "StatusDesc": "Error",
                    "Result": "API request failed",
                    "StatusCode": response.status_code
                }
                
        except Exception as e:
            logger.error(f"Error calling LLM API: {e}")
            return {
                "StatusDesc": "Error",
                "Result": f"API call failed: {str(e)}",
                "StatusCode": 500
            }

class VectorStore:
    """Manages vector storage using ChromaDB with improved error handling"""
    
    def __init__(self, collection_name: str = "support_docs_v9", persist_directory: str = "./chroma_db"):
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        # Create directory if it doesn't exist
        os.makedirs(persist_directory, exist_ok=True)
        
        # Initialize ChromaDB
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(collection_name)
            logger.info(f"Loaded existing collection: {collection_name}")
        except Exception:
            self.collection = self.client.create_collection(
                name=collection_name,
                metadata={"description": "Enhanced support documentation chunks", "version": "2.0"}
            )
            logger.info(f"Created new collection: {collection_name}")
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store with better error handling"""
        if not documents:
            logger.warning("No documents provided to add_documents")
            return
        
        try:
            # Extract texts and clean metadata
            texts = [doc.page_content for doc in documents]
            
            # Clean metadata - ensure all values are strings and no None values
            metadatas = []
            for doc in documents:
                clean_metadata = {}
                for key, value in doc.metadata.items():
                    if value is None:
                        clean_metadata[key] = ""
                    elif isinstance(value, list):
                        clean_metadata[key] = ", ".join(str(v) for v in value)
                    else:
                        clean_metadata[key] = str(value)
                metadatas.append(clean_metadata)
            
            ids = [f"chunk_{i}_{hash(doc.page_content[:100]) % 10000}" for i, doc in enumerate(documents)]
            
            # Generate embeddings
            logger.info(f"Generating embeddings for {len(texts)} documents...")
            embeddings = self.embedding_model.encode(texts, show_progress_bar=True).tolist()
            
            # Add to collection in batches to avoid memory issues
            batch_size = 100
            for i in range(0, len(documents), batch_size):
                end_idx = min(i + batch_size, len(documents))
                batch_embeddings = embeddings[i:end_idx]
                batch_texts = texts[i:end_idx]
                batch_metadatas = metadatas[i:end_idx]
                batch_ids = ids[i:end_idx]
                
                logger.info(f"Adding {len(documents)} sections to vector store")
                self.collection.add(
                    embeddings=batch_embeddings,
                    documents=batch_texts,
                    metadatas=batch_metadatas,
                    ids=batch_ids
                )
                logger.info(f"Added batch {i//batch_size + 1}/{(len(documents)-1)//batch_size + 1}")
            
            logger.info(f"Successfully added {len(documents)} documents to vector store")
            
        except Exception as e:
            logger.error(f"Error adding documents to vector store: {e}")
            raise
    
    def similarity_search(self, query: str, k: int = 5, section_types: Optional[List[str]] = None) -> List[Tuple[Document, float]]:
        """Search for similar documents with improved filtering"""
        try:
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query]).tolist()[0]

            logger.info(f"Searching for query: '{query}' with section_types filter: {section_types}")
            
            # Build where clause for filtering
            where_clause = {}
            if section_types:
                where_clause["type"] = {"$in": section_types}
            
            # Search with error handling
            try:
                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(k, self.collection.count()),  # Don't request more than available
                    where=where_clause if where_clause else None,
                    include=["documents", "metadatas", "distances"]
                )
            except Exception as e:
                logger.error(f"ChromaDB query failed: {e}")
                # Fallback: search without filtering
                results = self.collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(k, self.collection.count()),
                    include=["documents", "metadatas", "distances"]
                )
            
            # Convert results to Document objects with similarity scores
            search_results = []
            if results and results["documents"] and len(results["documents"]) > 0:
                for i in range(len(results["documents"][0])):
                    doc = Document(
                        page_content=results["documents"][0][i],
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {}
                    )
                    # Convert distance to similarity score (0-1, higher is better)
                    distance = results["distances"][0][i]
                    similarity_score = max(0, 1 - distance)  # Ensure non-negative
                    search_results.append((doc, similarity_score))
            
            return search_results
            
        except Exception as e:
            logger.error(f"Error in similarity search: {e}")
            return []
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the collection"""
        try:
            count = self.collection.count()
            return {
                "total_documents": count,
                "collection_name": self.collection_name
            }
        except Exception as e:
            logger.error(f"Error getting collection stats: {e}")
            return {
                "total_documents": 0,
                "collection_name": self.collection_name
            }

# Singleton instance
_rag_system = None

def get_rag_system(document_path: str = "/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt", rebuild_index: bool = False) -> EnhancedRAGSystem:
    """Get or create RAG system instance"""
    global _rag_system
    
    logger.info("Accessing RAG system instance...")
    if _rag_system is None or rebuild_index:
        _rag_system = EnhancedRAGSystem(document_path, rebuild_index)
    
    return _rag_system