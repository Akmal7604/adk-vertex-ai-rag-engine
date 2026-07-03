"""
Local Filesystem Storage Management Tools for ADK

Drop-in local replacement for the former Google Cloud Storage (GCS) based
storage tools. "Buckets" are now just subfolders under LOCAL_STORAGE_ROOT
(config.LOCAL_STORAGE_ROOT, default D:\\Work\\INDOSAT\\Github_RAG\\local on
Windows). Vertex AI RAG corpus ingestion reads these files directly off disk
(see rag/tools/corpus_tools.py -> import_document_to_corpus), so no GCS
bucket is used anywhere in the pipeline.
"""

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from google.adk.tools import FunctionTool, ToolContext

from rag.config import (
    LOCAL_DEFAULT_CONTENT_TYPE,
    LOCAL_LIST_FILES_MAX_RESULTS,
    LOCAL_LIST_FOLDERS_MAX_RESULTS,
    LOCAL_STORAGE_ROOT,
    LOG_FORMAT,
    LOG_LEVEL,
)

# Configure logging
logging.basicConfig(level=getattr(logging, LOG_LEVEL), format=LOG_FORMAT)
logger = logging.getLogger(__name__)

# Root directory that stands in for the old GCS "project" of buckets.
STORAGE_ROOT = Path(LOCAL_STORAGE_ROOT)
STORAGE_ROOT.mkdir(parents=True, exist_ok=True)


def _resolve_folder(folder_name: str) -> Path:
    """
    Resolve a bucket/folder name to a path inside STORAGE_ROOT.
    Rejects names that would escape the storage root (e.g. '..', absolute paths).
    """
    candidate = (STORAGE_ROOT / folder_name).resolve()
    root = STORAGE_ROOT.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"Invalid folder name '{folder_name}': must stay inside the local storage root")
    return candidate


def _local_uri(path: Path) -> str:
    """Return a stable, human-readable local file reference (replaces gs:// URIs)."""
    return f"local://{path.relative_to(STORAGE_ROOT.resolve()).as_posix()}"


def create_local_folder(
    tool_context: ToolContext,
    bucket_name: str,
) -> Dict[str, Any]:
    """
    Creates a new local storage folder (the local replacement for a GCS bucket).

    Args:
        tool_context: The tool context for ADK
        bucket_name: The name of the folder/"bucket" to create under the local storage root

    Returns:
        A dictionary containing the result of the folder creation
    """
    try:
        folder_path = _resolve_folder(bucket_name)

        if folder_path.exists():
            return {
                "status": "error",
                "message": f"Folder '{bucket_name}' already exists"
            }

        folder_path.mkdir(parents=True, exist_ok=False)

        if hasattr(tool_context, "state"):
            tool_context.state["last_bucket_name"] = bucket_name

        return {
            "status": "success",
            "bucket_name": bucket_name,
            "local_path": str(folder_path),
            "local_uri": _local_uri(folder_path),
            "message": f"Successfully created local folder '{bucket_name}' at {folder_path}"
        }
    except ValueError as e:
        return {"status": "error", "error_message": str(e), "message": str(e)}
    except Exception as e:
        return {
            "status": "error",
            "error_message": str(e),
            "message": f"An unexpected error occurred: {str(e)}"
        }


def list_local_folders(
    prefix: Optional[str] = None,
    max_results: Optional[int] = None
) -> Dict[str, Any]:
    """
    Lists local storage folders (the local replacement for GCS buckets) under the storage root.

    Args:
        prefix: Optional prefix to filter folder names
        max_results: Maximum number of results to return (default: 50)

    Returns:
        A dictionary containing the list of folders
    """
    if max_results is None:
        max_results = LOCAL_LIST_FOLDERS_MAX_RESULTS
    try:
        folders = [p for p in STORAGE_ROOT.iterdir() if p.is_dir()]
        if prefix:
            folders = [p for p in folders if p.name.startswith(prefix)]
        folders = sorted(folders, key=lambda p: p.name)[:max_results]

        folder_list = []
        for folder in folders:
            stat = folder.stat()
            folder_list.append({
                "name": folder.name,
                "local_path": str(folder),
                "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "updated": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            })

        return {
            "status": "success",
            "buckets": folder_list,
            "count": len(folder_list),
            "message": f"Found {len(folder_list)} folder(s)" + (f" with prefix '{prefix}'" if prefix else "")
        }
    except Exception as e:
        return {
            "status": "error",
            "error_message": str(e),
            "message": f"An unexpected error occurred: {str(e)}"
        }


def get_local_folder_details(
    bucket_name: str
) -> Dict[str, Any]:
    """
    Gets detailed information about a specific local storage folder, including a list of all files.

    Args:
        bucket_name: The name of the folder ("bucket") to get details for

    Returns:
        A dictionary containing the folder details and a list of files
    """
    try:
        folder_path = _resolve_folder(bucket_name)
        if not folder_path.is_dir():
            return {"status": "error", "message": f"Folder '{bucket_name}' does not exist"}

        file_list = []
        for f in sorted(folder_path.rglob("*")):
            if f.is_file():
                stat = f.stat()
                file_list.append({
                    "name": f.relative_to(folder_path).as_posix(),
                    "size": stat.st_size,
                    "updated": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "local_path": str(f),
                    "local_uri": _local_uri(f),
                })

        stat = folder_path.stat()
        return {
            "status": "success",
            "bucket": {
                "name": bucket_name,
                "local_path": str(folder_path),
                "created": datetime.fromtimestamp(stat.st_ctime).isoformat(),
                "updated": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "files": file_list,
                "file_count": len(file_list),
            },
            "message": f"Successfully retrieved details and {len(file_list)} file(s) for folder '{bucket_name}'"
        }
    except ValueError as e:
        return {"status": "error", "error_message": str(e), "message": str(e)}
    except Exception as e:
        return {
            "status": "error",
            "error_message": str(e),
            "message": f"An unexpected error occurred: {str(e)}"
        }


def list_local_files(
    bucket_name: str,
    prefix: Optional[str] = None,
    max_results: Optional[int] = None
) -> Dict[str, Any]:
    """
    Lists files in a local storage folder ("bucket").

    Args:
        bucket_name: The name of the folder to list files from
        prefix: Optional prefix to filter files by relative name
        max_results: Maximum number of results to return (default: 100)

    Returns:
        A dictionary containing the list of files
    """
    if max_results is None:
        max_results = LOCAL_LIST_FILES_MAX_RESULTS
    try:
        folder_path = _resolve_folder(bucket_name)
        if not folder_path.is_dir():
            return {"status": "error", "message": f"Folder '{bucket_name}' does not exist"}

        files = [f for f in folder_path.rglob("*") if f.is_file()]
        if prefix:
            files = [f for f in files if f.relative_to(folder_path).as_posix().startswith(prefix)]
        files = sorted(files, key=lambda f: f.name)[:max_results]

        blob_list = []
        for f in files:
            stat = f.stat()
            blob_list.append({
                "name": f.relative_to(folder_path).as_posix(),
                "size": stat.st_size,
                "updated": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                "local_path": str(f),
                "local_uri": _local_uri(f),
            })

        return {
            "status": "success",
            "bucket_name": bucket_name,
            "blobs": blob_list,
            "count": len(blob_list),
            "message": f"Found {len(blob_list)} file(s) in folder '{bucket_name}'"
                      + (f" with prefix '{prefix}'" if prefix else "")
        }
    except ValueError as e:
        return {"status": "error", "error_message": str(e), "message": str(e)}
    except Exception as e:
        return {
            "status": "error",
            "error_message": str(e),
            "message": f"An unexpected error occurred: {str(e)}"
        }


def upload_file_to_local(
    tool_context: ToolContext,
    bucket_name: str,
    file_artifact_name: str,
    destination_blob_name: Optional[str] = None,
    content_type: Optional[str] = None
) -> Dict[str, Any]:
    """
    Saves a file attached to the current message to a local storage folder ("bucket").

    Args:
        tool_context: The tool context for ADK
        bucket_name: The name of the local folder to save to
        file_artifact_name: The name of the artifact file in the ADK session
        destination_blob_name: The file name to save as (defaults to artifact name)
        content_type: The content type of the file (defaults to PDF)

    Returns:
        A dictionary containing the save status and details, including the local
        file path that can be passed straight to the RAG import tool.
    """
    if content_type is None:
        content_type = LOCAL_DEFAULT_CONTENT_TYPE
    try:
        if (hasattr(tool_context, "user_content") and
                tool_context.user_content and
                tool_context.user_content.parts):

            file_data = None
            for part in tool_context.user_content.parts:
                if hasattr(part, "inline_data") and part.inline_data:
                    if part.inline_data.mime_type.startswith("application/"):
                        file_data = part.inline_data.data
                        break

            if file_data:
                if not destination_blob_name:
                    destination_blob_name = file_artifact_name
                    if content_type == "application/pdf" and not destination_blob_name.lower().endswith(".pdf"):
                        destination_blob_name += ".pdf"

                folder_path = _resolve_folder(bucket_name)
                folder_path.mkdir(parents=True, exist_ok=True)

                dest_path = (folder_path / destination_blob_name).resolve()
                if folder_path.resolve() not in dest_path.parents and dest_path != folder_path.resolve():
                    raise ValueError(f"Invalid destination file name '{destination_blob_name}'")

                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(file_data)

                return {
                    "status": "success",
                    "bucket": bucket_name,
                    "filename": destination_blob_name,
                    "local_path": str(dest_path),
                    "local_uri": _local_uri(dest_path),
                    "size_bytes": len(file_data),
                    "content_type": content_type,
                    "message": f"Successfully saved file to {dest_path} "
                               f"(pass this local_path to import_document_to_corpus to index it)"
                }

        return {
            "status": "error",
            "message": "No file found in the current message. Please upload a file and try again.",
            "details": "Files must be attached directly to the current message."
        }
    except ValueError as e:
        return {"status": "error", "error_message": str(e), "message": str(e)}
    except Exception as e:
        return {
            "status": "error",
            "error_message": str(e),
            "message": f"An unexpected error occurred: {str(e)}"
        }


# Create FunctionTools from the functions
create_folder_tool = FunctionTool(create_local_folder)
list_folders_tool = FunctionTool(list_local_folders)
get_folder_details_tool = FunctionTool(get_local_folder_details)
list_local_files_tool = FunctionTool(list_local_files)
upload_file_local_tool = FunctionTool(upload_file_to_local)
