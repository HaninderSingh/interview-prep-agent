from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from interview_prep_agent.graph import graph, make_initial_state


def main() -> None:
    config: RunnableConfig = {"configurable": {"thread_id": "session-1"}}
    state = make_initial_state("session-1")
    result = graph.invoke(state, config)
    print(result["__interrupt__"][0].value["question"])
    answer = input()
    final = graph.invoke(Command(resume=answer), config)
    answer = final["answers"][-1]
    print(f"Score: {answer.evaluation.score}")
    print(f"Feedback: {answer.evaluation.feedback}")
    print(f"Missed: {answer.evaluation.missed_points}")
