import json
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def load_json_data(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            articles = json.load(f)
        logger.info(f"Loaded {len(articles)} articles from {file_path}")
        return articles
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        return []
    except json.JSONDecodeError as e:
        logger.error(f"Error decoding JSON from {file_path}: {e}")
        return []
    except Exception as e:
        logger.error(f"Unexpected error while loading JSON from {file_path}: {e}")
        return []


def filter_published_articles(articles):
    published_str = (datetime.today() - timedelta(days=1)).strftime("%d-%m-%Y")
    published_articles = [
        article for article in articles
        if article.get("publication_date", "").strip() == published_str
    ]
    
    logger.info(f"Filtered {len(published_articles)} articles published on the previous day ({published_str}).")
    return published_articles
