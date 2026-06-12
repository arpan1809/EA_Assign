import os
from typing import Any, Dict
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.prompts import PromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from app.graph.state import GraphState
from app.services.vectorstore import get_retriever
from langchain_core.documents import Document

def get_llm(model="gemini-2.5-flash-lite"):
    return ChatGoogleGenerativeAI(model=model, temperature=0)

### Nodes

def analyze_query(state: GraphState) -> Dict[str, Any]:
    """
    Analyze the user question and rewrite it for better retrieval.
    """
    print("---ANALYZING QUERY---")
    question = state["question"]
    llm = get_llm()
    
    prompt = PromptTemplate(
        template="""You are an expert technical assistant. Your task is to analyze the user's question about technical documentation.
        Rewrite the question to be more descriptive and suitable for vector search retrieval. 
        Add relevant technical synonyms or context if necessary.
        
        Original Question: {question}
        
        Optimized Query:""",
        input_variables=["question"],
    )
    
    try:
        chain = prompt | llm | StrOutputParser()
        analysis = chain.invoke({"question": question}).strip()
        if analysis.lower().startswith("optimized query:"):
            analysis = analysis.split(":", 1)[1].strip()
    except Exception as e:
        print(f"---ANALYZE SKIPPED ({e})---")
        analysis = question

    return {"query_analysis": analysis}

def retrieve(state: GraphState) -> Dict[str, Any]:
    """
    Retrieve documents from vectorstore
    """
    print("---RETRIEVING---")
    question = state["question"]
    query = state.get("query_analysis", question)
    retriever = get_retriever()

    queries = [query] if query == question else [query, question]
    last_error = None
    for i, q in enumerate(queries):
        if i > 0:
            print("---RETRIEVE FALLBACK TO ORIGINAL QUESTION---")
        try:
            return {"documents": retriever.invoke(q)}
        except Exception as e:
            last_error = e
    raise last_error

def grade_documents(state: GraphState) -> Dict[str, Any]:
    """
    Determines whether the retrieved documents are relevant to the question.
    Uses a single batched LLM call to reduce API usage.
    """
    print("---CHECKING DOCUMENT RELEVANCE TO QUESTION---")
    question = state["question"]
    documents = state["documents"]
    if not documents:
        return {"documents": []}

    llm = get_llm()
    parser = JsonOutputParser()

    docs_text = "\n\n".join(
        f"Document {i}:\n{d.page_content[:600]}"
        for i, d in enumerate(documents)
    )

    prompt = PromptTemplate(
        template="""You are a grader assessing relevance of retrieved documents to a user question.
        Question: {question}

        Documents:
        {documents}

        Return JSON with key "relevant_indices" listing the 0-based document numbers that are relevant.
        Example: {{"relevant_indices": [0, 2]}}""",
        input_variables=["question", "documents"],
    )

    try:
        res = (prompt | llm | parser).invoke(
            {"question": question, "documents": docs_text}
        )
        indices = res.get("relevant_indices", [])
        filtered_docs = [documents[i] for i in indices if isinstance(i, int) and 0 <= i < len(documents)]
        if filtered_docs:
            print(f"---GRADE: {len(filtered_docs)} DOCUMENT(S) RELEVANT---")
            return {"documents": filtered_docs}
    except Exception:
        print("---GRADE: SKIPPED (using all retrieved documents)---")

    return {"documents": documents}

def generate(state: GraphState) -> Dict[str, Any]:
    """
    Generate answer
    """
    print("---GENERATING---")
    question = state["question"]
    documents = state["documents"]
    llm = get_llm()
    
    prompt = PromptTemplate(
        template="""You are an assistant for question-answering tasks. Use the following pieces of retrieved context to answer the question. 
        If you don't know the answer, just say that you don't know. 
        Use three sentences maximum and keep the answer concise.
        Include the source of the information (from metadata 'source') at the end.
        
        Question: {question} 
        Context: {context} 
        Answer:""",
        input_variables=["question", "context"],
    )
    
    def format_docs(docs):
        return "\n\n".join(f"Content: {doc.page_content}\nSource: {doc.metadata.get('source', 'unknown')}" for doc in docs)
    
    rag_chain = prompt | llm | StrOutputParser()
    generation = rag_chain.invoke({"context": format_docs(documents), "question": question})
    
    return {"generation": generation}

def transform_query(state: GraphState) -> Dict[str, Any]:
    """
    Transform the query to produce a better question.
    """
    print("---TRANSFORMING QUERY---")
    question = state["question"]
    retry_count = state.get("retry_count", 0)
    llm = get_llm()
    
    prompt = PromptTemplate(
        template="""You are a query re-writer that optimizes a query for retrieval. \n
        Look at the initial question and formulate an improved version that might yield better retrieval results. \n
        Initial question: {question} \n
        Improved question:""",
        input_variables=["question"],
    )
    
    chain = prompt | llm | StrOutputParser()
    better_question = chain.invoke({"question": question})
    
    return {"question": better_question, "retry_count": retry_count + 1}
