import os
import sys
import logging
from pathlib import Path
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from daily_news_pipeline.data_uploder.loader import load_json_data, filter_published_articles
from daily_news_pipeline.data_uploder.neo4j_uploader import upload_to_neo4j
from daily_news_pipeline.data_uploder.pinecone_uploader import PineconeUploader


load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_JSON = BASE_DIR / "news_scrapers" / "news_articles_data" / "news_articles_scrap_data.json"


def main():
    articles = load_json_data(INPUT_JSON)
    filtered_articles = filter_published_articles(articles)

    if not filtered_articles:
        logger.warning("No articles published on the previous day to process.")
        return

    logger.info(f"Processing {len(filtered_articles)} articles published on the previous day.")
    upload_to_neo4j(filtered_articles)

    pinecone_uploader = PineconeUploader(api_key=PINECONE_API_KEY)
    pinecone_uploader.embed_and_upsert(filtered_articles)

    logger.info("All tasks completed successfully.")

if __name__ == "__main__":
    main()
