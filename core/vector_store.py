from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DIR = Path(__file__).resolve().parents[1] / "vector_db"
COLLECTION_NAME = "meeting_transcript"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})


def build_vector_store(transcript: str, meeting_id: str | None = None) -> Chroma:
    print("Building vector Store")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
    )
    chunks = splitter.split_text(transcript)
    if not chunks:
        raise ValueError("The transcript is empty.")

    docs = [
        Document(page_content=chunk, metadata={"chunk_index": i})
        for i, chunk in enumerate(chunks)
    ]

    return Chroma.from_documents(
        documents=docs,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME if meeting_id is None else f"meeting-{meeting_id}",
        persist_directory=str(CHROMA_DIR),
    )


def load_vector_store(meeting_id: str | None = None) -> Chroma:
    if not (CHROMA_DIR / "chroma.sqlite3").is_file():
        raise FileNotFoundError("No saved transcript index was found.")

    vector_store = Chroma(
        collection_name=COLLECTION_NAME if meeting_id is None else f"meeting-{meeting_id}",
        embedding_function=get_embeddings(),
        persist_directory=str(CHROMA_DIR),
        create_collection_if_not_exists=False,
    )
    if not vector_store.get(limit=1, include=[])["ids"]:
        raise ValueError("The saved transcript index is empty.")
    return vector_store


def get_retriever(vector_store: Chroma, k: int = 4):
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )


