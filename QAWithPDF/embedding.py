from llama_index.core import VectorStoreIndex
from llama_index.core import ServiceContext
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.gemini import GeminiEmbedding

from QAWithPDF.data_ingestion import load_data
from QAWithPDF.model_api import load_model

import sys
from exception import customexception
from logger import logging
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core import Settings
from llama_index.core.node_parser import SentenceSplitter

from llama_index.llms.ollama import Ollama

def download_gemini_embedding(model,document):
    """
    Downloads and initializes a Gemini Embedding model for vector embeddings.

    Returns:
    - VectorStoreIndex: An index of vector embeddings for efficient similarity queries.
    """
    try:
        logging.info("")

        huggingface_embed_model = HuggingFaceEmbedding(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            device="cpu"   # or "cuda" if you have a GPU
        )


        Settings.llm = model
        Settings.embed_model = huggingface_embed_model
        Settings.node_parser = SentenceSplitter(chunk_size=800, chunk_overlap=20)


        # gemini_embed_model = GeminiEmbedding(model_name="models/embedding-001")
        # service_context = ServiceContext.from_defaults(llm=model,embed_model=gemini_embed_model, chunk_size=800, chunk_overlap=20)
        
        logging.info("")
        index = VectorStoreIndex.from_documents(document,service_context=huggingface_embed_model)
        index.storage_context.persist()
        
        logging.info("")
        query_engine = index.as_query_engine(llm=model)
        return query_engine
    except Exception as e:
        raise customexception(e,sys)