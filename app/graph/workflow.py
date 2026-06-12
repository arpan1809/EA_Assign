from langgraph.graph import END, StateGraph, START
from app.graph.state import GraphState
from app.graph.nodes import analyze_query, retrieve, grade_documents, generate, transform_query
from app.graph.edges import decide_to_generate

def create_graph():
    workflow = StateGraph(GraphState)

    # Define the nodes
    workflow.add_node("analyze_query", analyze_query)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)

    # Build graph
    workflow.add_edge(START, "analyze_query")
    workflow.add_edge("analyze_query", "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
            "end": END,
        },
    )
    
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_edge("generate", END)

    # Compile
    app = workflow.compile()
    return app
