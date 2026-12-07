from dotenv import load_dotenv
from core.meetings import list_saved_meetings, load_meeting, run_pipeline
from core.rag_engine import ask_question

load_dotenv()


def choose_meeting() -> dict:
    options = list(list_saved_meetings().items())
    if options:
        print("0. Analyse a new video")
        for number, (_, title) in enumerate(options, start=1):
            print(f"{number}. {title}")
        meeting_ids = {
            str(number): meeting_id
            for number, (meeting_id, _) in enumerate(options, start=1)
        }
        while True:
            choice = input(
                "Choose a meeting or press Enter to analyse a new video: "
            ).strip()
            if choice in ("", "0"):
                break
            if choice in meeting_ids:
                return load_meeting(meeting_ids[choice])
            print("Enter one of the listed numbers.")

    source = input("Enter YouTube URL or local file path: ").strip()
    language = input("Language (english/hinglish): ").strip() or "english"
    return run_pipeline(source, language)


if __name__ == "__main__":
    try:
        result = choose_meeting()
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from None

    print("\n" + "=" * 60)
    print(f"📌 Title: {result['title']}")
    print(f"\n📋 Summary:\n{result['summary']}")
    print(f"\n✅ Action Items:\n{result['action_items']}")
    print(f"\n🔑 Key Decisions:\n{result['key_decisions']}")
    print(f"\n❓ Open Questions:\n{result['open_questions']}")
    print("=" * 60)

    # Phase 2 — Chat with your meeting via RAG
    print("\n💬 Chat with your meeting (type 'exit' to quit)\n")
    rag_chain = result["rag_chain"]
    while True:
        question = input("You: ").strip()
        if question.lower() in ["exit", "quit", "q"]:
            print("👋 Goodbye!")
            break
        if not question:
            continue
        answer = ask_question(rag_chain, question)
        print(f"\n🤖 Assistant: {answer}\n")
