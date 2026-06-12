import os
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

def get_vectorstore():
    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
    persist_directory = "./chroma_db"
    
    vectorstore = Chroma(
        collection_name="rag-docs",
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )
    return vectorstore

def get_retriever():
    vectorstore = get_vectorstore()
    return vectorstore.as_retriever(search_kwargs={"k": 5})
