import argparse
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from interview_prep_agent.graph import graph, make_initial_state
from interview_prep_agent.jd import extract_job_spec
from interview_prep_agent.retriever import ingest, load_text


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run a mock interview from your own notes."
    )
    parser.add_argument("--role", help="Role or subject, e.g. 'Product Owner'")
    parser.add_argument(
        "--topic",
        help="Topic to focus on, e.g. 'hygiene and sanitation'",
    )
    parser.add_argument(
        "--notes", type=Path, help="Notes file to ingest before starting"
    )

    parser.add_argument("--jd", type=Path, help="Job description file")

    parser.add_argument("--debug", action="store_true", help="Print retrieved chunks")

    args = parser.parse_args()

    if args.notes:
        print(f"Ingested {ingest(args.notes)} chunks")

    if args.jd:
        spec = extract_job_spec(load_text(args.jd))
        role = spec.role
        topics = spec.topics
        print(f"Role: {role}")
        print(f"Topics: {spec.topics}")
    elif args.role and args.topic:
        role = args.role
        topics = [args.topic]
    else:
        parser.error("give either --jd, or both --role and --topic")

    state = make_initial_state("session-1", role, topics)

    config: RunnableConfig = {"configurable": {"thread_id": "session-1"}}

    result = graph.invoke(state, config)

    while "__interrupt__" in result:
        snapshot = graph.get_state(config).values

        print(
            f"\n[topic {snapshot['topic_index'] + 1}/{len(snapshot['topics'])}] "
            f"{snapshot['current_topic']} | difficulty {snapshot['current_difficulty']}"
        )

        if args.debug:
            print("\n--- retrieved ---")
            for chunk in snapshot["retrieved_context"]:
                print(chunk[:200])
                print("---")

        question = result["__interrupt__"][0].value["question"]
        print(f"\nQ: {question}")
        answer_text = read_multiline_answer()
        result = graph.invoke(Command(resume=answer_text), config)

    for i, answer in enumerate(result["answers"], start=1):
        print(f"\nQ{i} (difficulty {answer.question.difficulty})")
        print(f"Score: {answer.evaluation.score}")
        print(f"Feedback: {answer.evaluation.feedback}")
        if args.debug:
            print(f"Missed points: {answer.evaluation.missed_points}")
            print(f"Missed from notes: {answer.evaluation.missed_from_notes}")

    print(f"\nStrong: {result['strong_topics']}")
    print(f"Weak: {result['weak_topics']}")

    for plan_topic, items in (result["learning_plan"] or {}).items():
        print(f"\n{plan_topic}:")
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


if __name__ == "__main__":
    main()
