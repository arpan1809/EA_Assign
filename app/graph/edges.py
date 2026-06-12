from typing import Literal
from app.graph.state import GraphState

def decide_to_generate(state: GraphState) -> Literal["generate", "transform_query", "end"]:
    """
    Determines whether to generate an answer, or re-generate a query.
    """
    print("---ASSESSING GRADED DOCUMENTS---")
    filtered_documents = state["documents"]
    retry_count = state.get("retry_count", 0)
    
    if not filtered_documents:
        # All documents have been filtered check relevance
        # We will re-generate a new query
        print("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT TO QUESTION, TRANSFORMING QUERY---")
        if retry_count >= 2:
            print("---DECISION: RETRY LIMIT REACHED---")
            return "end"
        return "transform_query"
    else:
        # We have relevant documents, so generate answer
        print("---DECISION: GENERATE---")
        return "generate"
