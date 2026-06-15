from pinecone import Pinecone, PineconeException
from utils.result_formatter import format_result_async
from configuration import PINECONE_CONFIG
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import warnings
import asyncio
import logging
import os
import sys



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


warnings.filterwarnings("ignore")
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))



load_dotenv()


GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
embedding_model = GoogleGenerativeAIEmbeddings(
    model="models/text-embedding-004",
    google_api_key=GOOGLE_API_KEY,
)



pinecone_api_key = PINECONE_CONFIG['api_key']
pinecone_env = PINECONE_CONFIG['environment']
pinecone_index_name = PINECONE_CONFIG['index_name']

try:
    pinecone = Pinecone(api_key=pinecone_api_key, environment=pinecone_env)
    index = pinecone.Index(pinecone_index_name)  
    logging.info("Successfully connected to Pinecone index.")
except PineconeException as e:
    logging.error(f"Pinecone initialization failed: {e}")
    index = None  
except Exception as e:
    logging.error(f"An unexpected error occurred during Pinecone initialization: {e}")
    index = None



async def get_embeddings_async(query: str):
    """Asynchronously get embeddings."""
    try:
        return await asyncio.to_thread(embedding_model.embed_query, query)
    except Exception as e:
        logging.error(f"Error getting embeddings: {e}")
        return None



async def query_index_async(embedding, top_k: int):
    """Asynchronously query the Pinecone index."""
    try:
        if index is None:
            logging.error("Pinecone index not initialized. Cannot query.")
            return None

        return await asyncio.to_thread(index.query, vector=embedding, top_k=top_k, include_metadata=True)
    except PineconeException as e:
        logging.error(f"Pinecone query error: {e}")
        return None
    except Exception as e:
        logging.error(f"An unexpected error occurred during Pinecone query: {e}")
        return None



async def semantic_search_async(query, top_k=1, score_threshold=0.75):
    """Asynchronously performs semantic search."""
    if index is None:
        logging.error("Pinecone index not initialized. Cannot perform semantic search.")
        return []  
    
    embedding = await get_embeddings_async(query)
    if embedding is None:
        return []

    results = await query_index_async(embedding, top_k)
    if results is None or not results.matches:
        logging.warning("No results returned from Pinecone or an error occurred during the query.")
        return []


    logging.info(f"Semantic Search Query: '{query}'")
    logging.info(f"Top {top_k} results fetched from Pinecone.")

    articles = []
    for idx, match in enumerate(results.matches):
        if match.score is None: 
             logging.warning(f"Match {idx+1}: Score = None | Title = {match.metadata.get('title', 'Untitled')}")
             continue 

        logging.info(f"Match {idx+1}: Score = {round(match.score, 4)} | Title = {match.metadata.get('title', 'Untitled')}")

        if match.score >= score_threshold:
            meta = match.metadata
            article = (
                f"**{meta.get('title', 'Untitled')}** by {meta.get('author', 'Unknown')} on {meta.get('publication_date', 'Unknown')}\n"
                f"Similarity Score: {round(match.score, 3)}\n"
                f"URL: {meta.get('url', 'N/A')}\n\n"
                f"{meta.get('full_text', '')}")
            articles.append(article)
        else:
            logging.info(f"Match {idx+1} skipped due to low similarity score (< {score_threshold}).")

    return articles



async def run_semantic_query_async(query):
    """Asynchronously runs a semantic query and formats the result."""
    raw = await semantic_search_async(query)  
    if not raw:
        logging.warning("No relevant articles found. All matches below similarity threshold.")
        return await format_result_async(query, "No relevant articles found (similarity score too low).", source="pinecone")
    return await format_result_async(query, "\n\n".join(raw), source="pinecone")  