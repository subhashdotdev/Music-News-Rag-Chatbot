import logging
from datetime import datetime
from neo4j import GraphDatabase
from configuration import NEO4J_CONFIG

logger = logging.getLogger(__name__)


def parse_date(date_str):
    try:
        return datetime.strptime(date_str.strip(), "%d-%m-%Y").date().isoformat()
    except Exception as e:
        logger.warning(f"Failed to parse date '{date_str}': {e}")
        return "1970-01-01"


def insert_article(tx, article):
    try:
        tx.run("""
            MERGE (a:Article {title: $title})
            SET a.description = $description,
                a.publication_date = date($publication_date),
                a.full_text = $full_text

            MERGE (au:Author {name: $author})
            MERGE (u:URL {url: $source_url})

            MERGE (au)-[:WROTE]->(a)
            MERGE (a)-[:HAS_URL]->(u)
        """, {
            "title": article.get("title", "Untitled"),
            "description": article.get("description", ""),
            "publication_date": parse_date(article.get("publication_date", "")),
            "author": article.get("author", "Unknown"),
            "source_url": article.get("source_url", ""),
            "full_text": article.get("description", "")
        })
    except Exception as e:
        logger.error(f"[Neo4j] Failed to insert article {article.get('title', 'Untitled')}: {e}")


def upload_to_neo4j(articles):
    driver = None
    try:
        driver = GraphDatabase.driver(
            NEO4J_CONFIG["uri"],
            auth=(NEO4J_CONFIG["username"], NEO4J_CONFIG["password"])
        )
        with driver.session() as session:
            for article in articles:
                session.execute_write(insert_article, article)
    except Exception as e:
        logger.critical(f"[Neo4j] Connection error: {e}")
    finally:
        if driver:
            driver.close()
        logger.info("Neo4j connection closed.")
