"""LangGraph DAG that wires the agents into a pipeline.

Topology:
   ingest -> analyze -> score -> select -> compose -> render

`analyze` is a single LangGraph node that internally fans out shot detection,
transcription, and audio-energy analysis to a thread pool — they're independent
and dominate wall-clock, so parallelising them is the biggest pipeline win.
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from .agents import analyze, compose, ingest, render, score, select
from .state import GraphState


def build_graph():
    g = StateGraph(GraphState)

    g.add_node("ingest", ingest.run)
    g.add_node("analyze", analyze.run)
    g.add_node("score", score.run)
    g.add_node("select", select.run)
    g.add_node("compose", compose.run)
    g.add_node("render", render.run)

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "analyze")
    g.add_edge("analyze", "score")
    g.add_edge("score", "select")
    g.add_edge("select", "compose")
    g.add_edge("compose", "render")
    g.add_edge("render", END)

    return g.compile()


GRAPH = build_graph()
