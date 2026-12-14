"""LangGraph workflow connecting the agents."""
from langgraph.graph import END, START, StateGraph

from src.agents.alert_agent import alert_agent
from src.agents.forecast_agent import forecast_agent
from src.agents.report_agent import report_agent
from src.agents.state import AgentState


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("forecast", forecast_agent)
    graph.add_node("alert", alert_agent)
    graph.add_node("report", report_agent)
    graph.add_edge(START, "forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "report")
    graph.add_edge("report", END)
    return graph.compile()