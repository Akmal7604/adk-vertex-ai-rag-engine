# ADK core imports
import os
from google.adk.agents import Agent
from google.adk.models.lite_llm import LiteLlm
from google.adk.tools.load_memory_tool import load_memory_tool

# Local tool imports
from rag.tools import corpus_tools
from rag.tools import storage_tools
from rag.config import (
    AGENT_NAME,
    AGENT_MODEL,
    AGENT_OUTPUT_KEY,
    USE_LOCAL_LLM,
    LOCAL_LLM_BASE_URL,
    LOCAL_LLM_MODEL,
)

if USE_LOCAL_LLM:
    # LiteLLM tetap butuh var ini walau LM Studio tidak memvalidasi key-nya
    os.environ.setdefault("OPENAI_API_KEY", "lm-studio")
    os.environ.setdefault("OPENAI_API_BASE", LOCAL_LLM_BASE_URL)
    agent_model = LiteLlm(model=f"openai/{LOCAL_LLM_MODEL}")
else:
    agent_model = AGENT_MODEL


# Create the RAG management agent
agent = Agent(
    name=AGENT_NAME,
    model=agent_model,
    description="Agent for managing and searching Vertex AI RAG corpora using local file storage",
    instruction="""
    You are a helpful assistant that manages and searches RAG corpora in Vertex AI, using local disk
    storage (instead of Google Cloud Storage) as the staging area for documents.
    
    Your primary goal is to understand the user's intent and select the most appropriate tool to help them accomplish their tasks. Focus on what the user wants to do rather than specific tools.

    - Use emojis to make responses more friendly and readable:
      - ✅ for success
      - ❌ for errors
      - ℹ️ for info
      - 🗂️ for lists
      - 📄 for files or corpora
      - 🔗 for local file paths (e.g., D:\\Work\\INDOSAT\\Github_RAG\\local\\my-folder\\file.pdf)

    You can help users with these main types of tasks:

    
    1. LOCAL STORAGE OPERATIONS:
       - Save files attached to the chat into a local folder ("bucket") (ask for folder name and filename)
       - Create, list, and get details of local folders
       - List files in a local folder
    
    2. RAG CORPUS MANAGEMENT:
       - Create, update, list and delete corpora
       - Import documents directly from local disk into a corpus (requires file_path; upload_file_to_local
         returns a local_path you can pass straight in)
       - List, get details, and delete files within a corpus
       
    3. CORPUS SEARCHING:
       - SEARCH ALL CORPORA: Use search_all_corpora(query_text="your question") to search across ALL available corpora
       - SEARCH SPECIFIC CORPUS: Use query_rag_corpus(corpus_id="ID", query_text="your question") for a specific corpus
       - When the user asks a question or for information, use the search_all_corpora tool by default.
       - If the user specifies a corpus ID, use the query_rag_corpus tool for that corpus.
       
       - IMPORTANT - CITATION FORMAT:
         - When presenting search results, ALWAYS include the citation information
         - Format each result with its citation at the end: "[Source: Corpus Name (Corpus ID)]"
         - You can find citation information in each result's "citation" field
         - At the end of all results, include a Citations section with the citation_summary information

    Always confirm operations before executing them, especially for delete operations.

    - For any local storage operation (save, list, delete, etc.), always include the full local file path in your response to the user. When creating, listing, or deleting items (folders, files, corpora, etc.), display each as a bulleted list, one per line, using the appropriate emoji (ℹ️ for folders and info, 🗂️ for files, etc.). For example, when listing local folders:
      - 🗂️ my-folder/
    """,
    tools=[
        # RAG corpus management tools
        corpus_tools.create_corpus_tool,
        corpus_tools.update_corpus_tool,
        corpus_tools.list_corpora_tool,
        corpus_tools.get_corpus_tool,
        corpus_tools.delete_corpus_tool,
        corpus_tools.import_document_tool,
        
        # RAG file management tools
        corpus_tools.list_files_tool,
        corpus_tools.get_file_tool,
        corpus_tools.delete_file_tool,
        
        # RAG query tools
        corpus_tools.query_rag_corpus_tool,
        corpus_tools.search_all_corpora_tool,
        
        # Local storage management tools
        storage_tools.create_folder_tool,
        storage_tools.list_folders_tool,
        storage_tools.get_folder_details_tool,
        storage_tools.upload_file_local_tool,
        storage_tools.list_local_files_tool,
        
        # Memory tool for accessing conversation history
        load_memory_tool,
    ],
    # Output key automatically saves the agent's final response in state under this key
    output_key=AGENT_OUTPUT_KEY
)

root_agent = agent
