from django.apps import AppConfig
import logging

logger = logging.getLogger("django")


class AskThanosConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'ask_thanos'

    def ready(self):
        # Initialize RAG system when Django starts
        try:
            from .rag_system import get_rag_system
            rag_system = get_rag_system()
            logger.info("RAG system initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize RAG system: {e}")
