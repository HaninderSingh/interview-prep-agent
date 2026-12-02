import argparse
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from interview_prep_agent.graph import graph, make_initial_state
from interview_prep_agent.retriever import ingest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a mock interview from your own notes."
    )
    parser.add_argument(
        "--role", required=True, help="Role or subject, e.g. 'Product Owner'"
    )
    parser.add_argument(
        "--topic",
        required=True,
        help="Topic to focus on, e.g. 'hygiene and sanitation'",
    )
    parser.add_argument(
        "--notes", type=Path, help="Notes file to ingest before starting"
    )
    args = parser.parse_args()

    if args.notes:
        print(f"Ingested {ingest(args.notes)} chunks")

    state = make_initial_state("session-1", args.role, args.topic)

    config: RunnableConfig = {"configurable": {"thread_id": "session-1"}}

    result = graph.invoke(state, config)

    while "__interrupt__" in result:
        question = result["__interrupt__"][0].value["question"]
        print(f"\nQ: {question}")
        answer_text = read_multiline_answer()
        result = graph.invoke(Command(resume=answer_text), config)

    for i, answer in enumerate(result["answers"], start=1):
        print(f"\nQ{i} (difficulty {answer.question.difficulty})")
        print(f"Score: {answer.evaluation.score}")
        print(f"Feedback: {answer.evaluation.feedback}")

    print(f"\nStrong: {result['strong_topics']}")
    print(f"Weak: {result['weak_topics']}")

    for topic, items in (result["learning_plan"] or {}).items():
        print(f"\n{topic}:")
        for item in items:
            print(f"  - {item}")


def read_multiline_answer() -> str:
    print("(type END on its own line when done)")
    lines: list[str] = []
    while True:
        line = input()
        if line.strip() == "END":
            break
        lines.append(line)
    return "\n".join(lines)
