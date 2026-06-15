import os
import json
import logging
from datetime import datetime, timedelta
from dotenv import load_dotenv
from daily_news_pipeline.data_uploder.articles_uploder import upload_to_neo4j, PineconeUploader
from daily_news_pipeline import (
    hiphopdx_scraper,
    okayplayer_scraper,
    rapradar_scraper,
    hotnew_hiphop,
    hiphop_1987_scraper,
    hiphophero_scraper,
    rap_up_scraper,
    all_hiphop_scraper
)



logger = logging.getLogger(__name__)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.normpath(os.path.join(
    BASE_DIR,
    "..",
    "daily_news_pipeline",
    "news_scrapers",
    "news_articles_data",
    "news_articles_scrap_data.json"
))


load_dotenv()
pinecone_api_key = os.getenv("PINECONE_API_KEY")


def run_full_pipeline():
    try:
        logger.info("Starting daily scraping and upload pipeline")

        hiphopdx_scraper()
        okayplayer_scraper()
        rapradar_scraper()
        hotnew_hiphop()
        hiphop_1987_scraper()
        hiphophero_scraper()
        rap_up_scraper()
        all_hiphop_scraper()

        logger.info("All scrapers completed successfully.")

        if not os.path.exists(OUTPUT_FILE):
            logger.error(f"Data file not found: {OUTPUT_FILE}")
            return {"status": "error", "message": "Data file not found."}

        with open(OUTPUT_FILE, "r", encoding="utf-8") as f:
            all_articles = json.load(f)

        logger.info(f"Loaded {len(all_articles)} total articles from {OUTPUT_FILE}")

        previous_day_str = (datetime.today() - timedelta(days=1)).strftime("%d-%m-%Y")
        previous_day_articles = [
        article for article in all_articles
        if isinstance(article.get("publication_date"), str) and article["publication_date"].strip() == previous_day_str
        ]


        if not previous_day_articles:
            logger.warning("No articles found for the previous day.")
            return {"status": "no articles", "count": 0}

        logger.info(f"Found {len(previous_day_articles)} articles for {previous_day_str}")

        upload_to_neo4j(previous_day_articles)
        logger.info("Uploaded articles to Neo4j successfully.")

        pinecone_uploader = PineconeUploader(api_key=pinecone_api_key)
        pinecone_uploader.embed_and_upsert(previous_day_articles)
        logger.info("Embedded and upserted articles to Pinecone successfully.")

        return {"status": "success", "count": len(previous_day_articles)}

    except Exception as e:
        logger.exception("Pipeline execution failed")
        return {"status": "error", "message": str(e)}
