from interview_prep_agent.graph import graph, make_initial_state


def main() -> None:
    state = make_initial_state("test-1")
    state["current_topic"] = "RAG"
    result = graph.invoke(state)
    print(f"question: {result['current_question'].text}")
