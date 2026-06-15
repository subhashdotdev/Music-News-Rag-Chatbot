import os
from dotenv import load_dotenv


load_dotenv()

"""Configuration settings for the application."""

NEO4J_CONFIG = {
    'uri': os.getenv('NEO4J_URI'),
    'username': os.getenv('NEO4J_USERNAME'),
    'password': os.getenv('NEO4J_PASSWORD'),
    'database': os.getenv('NEO4J_DATABASE')
}


PINECONE_CONFIG = {
    'api_key': os.getenv('PINECONE_API_KEY'),
    'environment': os.getenv('PINECONE_ENV'),
    'index_name': os.getenv('PINECONE_INDEX_NAME', 'news-data-index')
}


GOOGLE_CONFIG = {
    'api_key': os.getenv('GOOGLE_API_KEY')
}
