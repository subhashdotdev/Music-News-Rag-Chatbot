import logging
from tqdm import tqdm
from pinecone import Pinecone, ServerlessSpec
from langchain_google_genai import GoogleGenerativeAIEmbeddings

logger = logging.getLogger(__name__)


class PineconeUploader:
    def __init__(self, api_key, index_name="news-data-index", dimension=768, metric="cosine"):
        self.pc = Pinecone(api_key=api_key)
        self.index_name = index_name
        self.embedding_model = GoogleGenerativeAIEmbeddings(model="models/text-embedding-004")
        self.index = self._initialize_index(dimension, metric)


    def _initialize_index(self, dimension, metric):
        try:
            if self.index_name not in [i.name for i in self.pc.list_indexes()]:
                self.pc.create_index(
                    name=self.index_name,
                    dimension=dimension,
                    metric=metric,
                    spec=ServerlessSpec(cloud="aws", region="us-east-1")
                )
                logger.info(f"Created Pinecone index: {self.index_name}")
            else:
                logger.info(f"Pinecone index already exists: {self.index_name}")
            return self.pc.Index(self.index_name)
        except Exception as e:
            logger.critical(f"Pinecone index initialization error: {e}")
            return None


    def chunk_text(self, text, max_chars=1000):
        return [text[i:i + max_chars] for i in range(0, len(text), max_chars)]


    def embed_and_upsert(self, articles, batch_size=100):
        if self.index is None:
            logger.warning("Skipping Pinecone upload due to index error.")
            return

        vectors = []
        for article in tqdm(articles, desc="Embedding & Chunking"):
            description = article.get("description", "").strip()
            if not description:
                continue

            chunks = self.chunk_text(description)
            for idx, chunk in enumerate(chunks):
                content = (
                    f"Title: {article.get('title', '')}\n"
                    f"Author: {article.get('author', '')}\n"
                    f"Date: {article.get('publication_date', '')}\n"
                    f"Chunk {idx + 1}/{len(chunks)}\n\n{chunk}"
                )
                embedding = self.embedding_model.embed_query(content)

                doc_id = f"{article.get('source_url', '')}#chunk-{idx+1}"
                metadata = {
                    "title": article.get("title", ""),
                    "author": article.get("author", ""),
                    "publication_date": article.get("publication_date", ""),
                    "url": article.get("source_url", ""),
                    "chunk_index": idx + 1,
                    "chunk_text": chunk
                }
                vectors.append({"id": doc_id, "values": embedding, "metadata": metadata})

        for i in tqdm(range(0, len(vectors), batch_size), desc="Upserting to Pinecone"):
            batch = vectors[i:i + batch_size]
            self.index.upsert(vectors=batch)

        logger.info(f"Upserted {len(vectors)} vectors to Pinecone.")
