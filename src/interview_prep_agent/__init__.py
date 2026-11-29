from interview_prep_agent.graph import graph, make_initial_state


def main() -> None:
    state = make_initial_state("test-1")
    result = graph.invoke(state)
    print(f"Before: {state['current_index']}")
    print(f"After: {result['current_index']}")
