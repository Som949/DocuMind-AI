import hashlib
import json

from langchain_core.vectorstores import InMemoryVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from filereader import read_multiple_pdfs

load_dotenv()

# embeddings = OpenAIEmbeddings(model="text-embedding-3-large")
# Initialize Gemini Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001"
)

vectore_store = InMemoryVectorStore(embeddings)

DOC_PATHS = [
    "pdfs/climate_change.pdf",
    "pdfs/global_warming.pdf"
]

docs = read_multiple_pdfs(DOC_PATHS)

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True,
)

all_splits = text_splitter.split_documents(docs)

chunk_counts: dict[tuple[str, int | None], int] = {}
for chunk in all_splits:
    source = str(chunk.metadata.get("source", "unknown"))
    page = chunk.metadata.get("page")
    key = (source, page)
    chunk_counts[key] = chunk_counts.get(key, 0) + 1
    chunk.metadata["chunk_index"] = chunk_counts[key]
    chunk_identity = json.dumps(
        {
            "source": source,
            "page": page,
            "chunk_index": chunk_counts[key],
            "start_index": chunk.metadata.get("start_index", 0),
            "content": chunk.page_content,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    chunk.metadata["chunk_id"] = hashlib.sha256(
        chunk_identity.encode("utf-8")
    ).hexdigest()[:24]

print(f"split dpcumentation into {len(all_splits)} chunks")

vectore_store.add_documents(documents=all_splits)
print(f"indexed {len(all_splits)} chunks")


