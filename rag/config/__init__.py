"""
Configuration settings for the Vertex AI RAG engine.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent.parent.parent / ".env"
load_dotenv(env_path)

# Google Cloud Project Settings
# Vertex AI (embeddings + Gemini generation + the RAG corpus/index itself) is
# a managed Google Cloud service, so a project/location is still required even
# though document STORAGE is now local. Auth is via Application Default
# Credentials (run `gcloud auth application-default login` once on this
# machine) or a service account key referenced by GOOGLE_APPLICATION_CREDENTIALS.
PROJECT_ID = os.environ.get("GOOGLE_CLOUD_PROJECT")  # Replace with your project ID
LOCATION = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")  # Default location for Vertex AI resources

# Local Storage Settings (replaces the old GCS-bucket-based storage layer)
# All "storage tools" now read/write files under this root directory instead
# of Google Cloud Storage. Vertex AI RAG ingestion reads straight from these
# local files (see rag/tools/corpus_tools.py -> import_document_to_corpus),
# so no GCS bucket is used anywhere in the pipeline.
LOCAL_STORAGE_ROOT = os.environ.get("LOCAL_STORAGE_ROOT", r"D:\Work\INDOSAT\Github_RAG\local")
LOCAL_LIST_FOLDERS_MAX_RESULTS = 50
LOCAL_LIST_FILES_MAX_RESULTS = 100
LOCAL_DEFAULT_CONTENT_TYPE = "application/pdf"  # Default content type for uploaded files

# RAG Corpus Settings
RAG_DEFAULT_EMBEDDING_MODEL = "text-embedding-004"
RAG_DEFAULT_TOP_K = 10  # Default number of results for single corpus query
RAG_DEFAULT_SEARCH_TOP_K = 5  # Default number of results per corpus for search_all
RAG_DEFAULT_VECTOR_DISTANCE_THRESHOLD = 0.5
RAG_DEFAULT_PAGE_SIZE = 50  # Default page size for listing files

# Agent Settings
AGENT_NAME = "rag_corpus_manager"
AGENT_MODEL = os.environ.get("AGENT_MODEL", "gemini-2.0-flash-exp")
AGENT_OUTPUT_KEY = "last_response"

# Logging Settings
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

# Local LLM Settings (LM Studio, OpenAI-compatible endpoint)
USE_LOCAL_LLM = os.environ.get("USE_LOCAL_LLM", "false").lower() == "true"
LOCAL_LLM_BASE_URL = os.environ.get("LOCAL_LLM_BASE_URL", "http://localhost:1234/v1")
LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "gemma-4-e4b")