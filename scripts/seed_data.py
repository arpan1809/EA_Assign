import os
import sys
from dotenv import load_dotenv

# Add the project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.services.ingestion import ingest_from_urls

load_dotenv()

def seed():
    urls = [
        "https://fastapi.tiangolo.com/",
        "https://fastapi.tiangolo.com/features/",
        "https://fastapi.tiangolo.com/tutorial/"
    ]
    print(f"Starting ingestion of {len(urls)} URLs...")
    try:
        count = ingest_from_urls(urls)
        print(f"Successfully ingested {count} chunks.")
    except Exception as e:
        print(f"Error during ingestion: {e}")

if __name__ == "__main__":
    seed()
