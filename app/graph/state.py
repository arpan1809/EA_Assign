from typing import List, TypedDict
from langchain_core.documents import Document

class GraphState(TypedDict):
    """
    Represents the state of our graph.

    Attributes:
        question: question
        generation: LLM generation
        documents: list of documents
        retry_count: number of retries for document retrieval
        query_analysis: results of query analysis
    """
    question: str
    generation: str
    documents: List[Document]
    retry_count: int
    query_analysis: str
