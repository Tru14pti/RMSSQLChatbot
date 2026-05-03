"""
Upload few-shot SQL examples to Pinecone.
Run once, or whenever you add new examples to ingestion/upload_examples.py.

Usage:
    python run_ingestion.py
"""
import os
from dotenv import load_dotenv
load_dotenv()

from ingestion.upload_examples import upload_examples

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "sql2")

if __name__ == "__main__":
    upload_examples(INDEX_NAME)