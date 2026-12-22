import uuid
from deepagents.backends import StateBackend
from langchain.tools import tool
from indexing import vectore_store
from retrieval import DEFAULT_RETRIEVAL_CONFIG, retrieve_documents


backend = StateBackend()

@tool(parse_docstring=True)
def search_documentation(query: str) -> str:
    """Search LangChain documentation and save matching chunks to the agent filesystem.

    Args:
        query: Natural language search query.

    Returns:
        File paths where retrieved chunks were saved under /retrieved/.
    """
    retrieved_docs = retrieve_documents(vectore_store, query, DEFAULT_RETRIEVAL_CONFIG)
    batch_id = uuid.uuid4().hex[:8]
    uploads: list[tuple[str, bytes]] = []
    saved_paths: list[str] = []

    for index, doc in enumerate(retrieved_docs, start=1):
        path = f"/retrieved/{batch_id}/chunk_{index}.md" 
        header_lines = [f"# Source: {doc.metadata.get('source', 'unknown')}"]
        if doc.metadata.get("page") is not None:
            header_lines.append(f"# Page: {doc.metadata['page']}")
        if doc.metadata.get("chunk_index") is not None:
            header_lines.append(f"# Chunk: {doc.metadata['chunk_index']}")
        if doc.metadata.get("start_index") is not None:
            header_lines.append(f"# Start index: {doc.metadata['start_index']}")
        if doc.metadata.get("chunk_id"):
            header_lines.append(f"# Chunk ID: {doc.metadata['chunk_id']}")
        content = "\n".join(header_lines) + f"\n\n{doc.page_content}"
        uploads.append((path, content.encode("utf-8")))
        saved_paths.append(path)
    
    if uploads:
        backend.upload_files(uploads)
    return(
        f"saved {len(saved_paths)} documentation chunks:\n"
        + "\n".join(saved_paths)
    )
