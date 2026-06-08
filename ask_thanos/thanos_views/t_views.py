from django.shortcuts import render
# import requests

# Create your views here.
from rest_framework.response import Response
from rest_framework import status, viewsets

from ask_thanos.serializers import ChatReqSerializer, EnhancedChatRespSerializer
from ask_thanos.rag_system import get_rag_system

import logging

logger = logging.getLogger("django")

class Resp:
    def __init__(self, StatusDesc, Result, StatusCode):
        self.StatusDesc = StatusDesc
        self.Result = Result
        self.StatusCode = StatusCode

class OptimizedChatReqView(viewsets.ViewSet):
    """Enhanced chat view using the new RAG system"""
    
    def create(self, request):
        logger.info("=== OptimizedChatReqView: Processing new request ===")
        
        # Validate request data
        serializer = ChatReqSerializer(data=request.data)
        if not serializer.is_valid():
            logger.error(f"Invalid request data: {serializer.errors}")
            response = Resp("Error", serializer.errors, 400)
            return Response(response.__dict__, status=status.HTTP_400_BAD_REQUEST)
        
        try:
            # Extract and validate data
            user_id = serializer.validated_data.get("user_id")
            messages = serializer.validated_data.get("message", [])
            session_id = serializer.validated_data.get("session_id")
            
            logger.info(f"Request details - User: {user_id}, Session: {session_id}, Messages: {len(messages)}")
            
            # Validate messages
            if not isinstance(messages, list) or len(messages) == 0:
                error_response = Resp("Error", "No messages provided", 400)
                return Response(error_response.__dict__, status=status.HTTP_400_BAD_REQUEST)
            
            # Get the latest user message
            latest_message = messages[-1]
            user_query = latest_message.get("content", "").strip()
            
            if not user_query:
                error_response = Resp("Error", "Empty message content", 400)
                return Response(error_response.__dict__, status=status.HTTP_400_BAD_REQUEST)
            
            logger.info(f"Processing query: '{user_query}'")
            
            # Get RAG system instance
            document_path = "/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt"
            rag_system = get_rag_system(document_path)
            
            # Process query with conversation history (exclude the current message)
            conversation_history = messages[:-1] if len(messages) > 1 else []
            
            logger.info(f"Using conversation history with {len(conversation_history)} previous messages")
            
            # Process with RAG
            response_data, context_chunks = rag_system.process_query(user_query, conversation_history)
            
            logger.info(f"RAG processing complete - Status: {response_data.get('StatusCode')}, Context chunks: {len(context_chunks)}")
            
            # Handle API response
            if response_data.get("StatusCode") != 200:
                logger.error(f"RAG system error: {response_data}")
                error_response = Resp(
                    "Error", 
                    response_data.get("Result", "Unknown error from RAG system"), 
                    response_data.get("StatusCode", 500)
                )
                return Response(error_response.__dict__, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            
            # Prepare successful response
            result_data = response_data.get("Result", {})

            logger.info(f"Result data: {result_data}")
            
            # Enhanced response with metadata
            enhanced_result = {
                "ai_response": result_data,
                "metadata": {
                    "query_analysis": {
                        "intent": response_data.get("intent", "unknown"),
                        "entities": response_data.get("entities_found", []),
                    },
                    "retrieval_info": {
                        "chunks_used": len(context_chunks),
                        "sources": response_data.get("context_sources", []),
                    },
                    "session_info": {
                        "session_id": session_id,
                        "user_id": user_id,
                        "message_count": len(messages)
                    }
                }
            }
            
            success_response = Resp("Success", enhanced_result, 200)

            # if response_data.get("StatusCode") != 200:
            #     logger.error(f"Error in response data: {response_data}")
            #     logger.error(f"Error in response data: {response_data.get("StatusCode")}")
            #     response = response_data.get("Result")
            #     return Response(response, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            # response = Resp("Success", response_data.get("Result"), 200)
            # return Response(ChatRespSerializer(response.__dict__).data, status=status.HTTP_200_OK)
            
            # logger.info("=== Request processed successfully ===")
            logger.info("Response to be sent: %s", success_response.__dict__)
            return Response(EnhancedChatRespSerializer(success_response.__dict__).data, status=status.HTTP_200_OK)
            
        except FileNotFoundError as e:
            logger.error(f"Support document not found: {e}")
            error_response = Resp("Error", "Support documentation not available", 500)
            return Response(error_response.__dict__, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
            
        except Exception as e:
            logger.error(f"Unexpected error in OptimizedChatReqView: {e}", exc_info=True)
            error_response = Resp("Error", f"Internal server error: {str(e)}", 500)
            return Response(error_response.__dict__, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

class AdminView(viewsets.ViewSet):
    """Admin endpoints for managing the RAG system"""
    
    def rebuild_index(self, request):
        """Rebuild the document index"""
        try:
            logger.info("Admin: Rebuilding document index")
            
            document_path = request.data.get("document_path", 
                "/Users/bedeabbe/Documents/projects/ai_stuff/ecobank_support/support_document.txt")
            
            # Force rebuild of the index
            rag_system = get_rag_system(document_path, rebuild_index=True)
            
            # Get stats
            stats = rag_system.vector_store.get_collection_stats()
            
            response = Resp(
                "Success", 
                {
                    "message": "Index rebuilt successfully",
                    "stats": stats
                }, 
                200
            )
            
            logger.info(f"Index rebuilt successfully: {stats}")
            return Response(response.__dict__, status=status.HTTP_200_OK)
            
        except Exception as e:
            logger.error(f"Error rebuilding index: {e}")
            response = Resp("Error", f"Failed to rebuild index: {str(e)}", 500)
            return Response(response.__dict__, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
    
    def get_stats(self, request):
        """Get RAG system statistics"""
        try:
            rag_system = get_rag_system()
            stats = rag_system.vector_store.get_collection_stats()
            
            response = Resp("Success", stats, 200)
            return Response(response.__dict__, status=status.HTTP_200_OK)
            
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            response = Resp("Error", f"Failed to get stats: {str(e)}", 500)
            return Response(response.__dict__, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
    
    def search_documents(self, request):
        """Search documents in the vector store"""
        try:
            query = request.data.get("query")
            if not query:
                response = Resp("Error", "Query parameter is required", 400)
                return Response(response.__dict__, status=status.HTTP_400_BAD_REQUEST)
            
            rag_system = get_rag_system()
            
            # Perform search
            entities, intent = rag_system.analyze_query(query)
            context_docs, scores = rag_system.retrieve_context(query, intent, k=10)
            
            # Format results
            results = []
            for doc, score in zip(context_docs, scores):
                results.append({
                    "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "similarity_score": round(score, 3),
                    "section_title": doc.metadata.get("section_title"),
                    "section_type": doc.metadata.get("section_type"),
                    "chunk_id": doc.metadata.get("chunk_id")
                })
            
            search_results = {
                "query": query,
                "intent": intent,
                "entities": entities,
                "results": results,
                "total_results": len(results)
            }
            
            response = Resp("Success", search_results, 200)
            return Response(response.__dict__, status=status.HTTP_200_OK)
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            response = Resp("Error", f"Search failed: {str(e)}", 500)
            return Response(response.__dict__, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

class LegacyChatReqView(viewsets.ViewSet):
    """Legacy view for backward compatibility"""
    
    def create(self, request):
        """Legacy endpoint - redirects to optimized view"""
        logger.info("Legacy endpoint called - redirecting to optimized view")
        
        optimized_view = OptimizedChatReqView()
        return optimized_view.create(request)