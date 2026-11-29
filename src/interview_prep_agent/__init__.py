from interview_prep_agent.models import Question


def main() -> None:

    q1 = Question(topic="RAG", text="What is RAG?", difficulty=3)

    print(f"Question: {q1}")
