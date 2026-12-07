import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import UUID, uuid4

from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, load_rag_chain
from core.summarizer import generate_title, summarize
from core.vector_store import CHROMA_DIR


MEETINGS_DIR = CHROMA_DIR / "meetings"


def run_pipeline(source: str, language: str = "english", *, on_step=None) -> dict:
    from utils.audio_processor import process_input
    from core.transcriber import transcribe_all

    def run_step(step, action):
        if on_step is not None:
            on_step(step, "active")
        result = action()
        if on_step is not None:
            on_step(step, "done")
        return result

    chunks = run_step("audio", lambda: process_input(source))
    transcript = run_step("transcript", lambda: transcribe_all(chunks, language))
    if not transcript.strip():
        raise ValueError("The transcript is empty.")

    title = run_step("title", lambda: generate_title(transcript))
    summary = run_step("summary", lambda: summarize(transcript))

    def extract_details():
        return {
            "action_items": extract_action_items(transcript),
            "key_decisions": extract_key_decisions(transcript),
            "open_questions": extract_questions(transcript),
        }

    meeting = {
        "title": title,
        "transcript": transcript,
        "summary": summary,
        **run_step("extract", extract_details),
    }
    meeting_id = uuid4().hex
    rag_chain = run_step("rag", lambda: build_rag_chain(transcript, meeting_id))
    _save_meeting(meeting_id, meeting)
    return {**meeting, "rag_chain": rag_chain}


def _save_meeting(meeting_id: str, meeting: dict) -> None:
    # Publish the meeting only after the index and metadata are ready.
    MEETINGS_DIR.mkdir(parents=True, exist_ok=True)
    temporary_file = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=MEETINGS_DIR, suffix=".tmp", delete=False
    )
    temporary_path = Path(temporary_file.name)
    try:
        with temporary_file:
            json.dump(meeting, temporary_file, ensure_ascii=False)
        temporary_path.replace(MEETINGS_DIR / f"{meeting_id}.json")
    finally:
        temporary_path.unlink(missing_ok=True)


def list_saved_meetings() -> dict[str, str]:
    paths = sorted(
        MEETINGS_DIR.glob("*.json"), key=lambda path: path.stat().st_mtime, reverse=True
    )
    return {
        path.stem: json.loads(path.read_text(encoding="utf-8"))["title"]
        for path in paths
    }


def load_meeting(meeting_id: str) -> dict:
    meeting_id = UUID(meeting_id).hex
    path = MEETINGS_DIR / f"{meeting_id}.json"
    meeting = json.loads(path.read_text(encoding="utf-8"))
    return {**meeting, "rag_chain": load_rag_chain(meeting_id)}
