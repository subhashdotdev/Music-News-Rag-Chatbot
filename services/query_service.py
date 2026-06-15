from llm.prompts import (
    classification_prompt,
    greeting_prompt,
    music_query_related_cypher_prompt,
    date_query_related_cypher_prompt,
   qa_prompt_date,qa_prompt_music
)
from llm.setup_llm import llm
from data.graph_db import graph
from data.pinecone_index import run_semantic_query_async
from langchain_community.chains.graph_qa.cypher import GraphCypherQAChain
from langchain.chains import LLMChain
from services.memory_service import memory_manager
from typing import Optional
import re
import os
import json
import logging
import asyncio



# logging.basicConfig(level=logging.INFO)

# Make sure logging is configured at the start of your app
logging.basicConfig(
    level=logging.DEBUG,  # Use DEBUG to see everything
    format="%(asctime)s [%(levelname)s] %(message)s",
)


def _extract_quoted_title(text: str) -> Optional[str]:
    if not text:
        return None
    m = re.search(r"\"([^\"]+)\"|“([^”]+)”|‘([^’]+)’|'([^']+)'", text)
    if m:
        for g in m.groups():
            if g:
                return g.strip()
    m2 = re.search(r"titled\s+(.+)$", text, re.IGNORECASE)
    if m2:
        return m2.group(1).strip().strip("\"“”'")
    return None




def _tokenize_title_for_match(title_fragment: str) -> tuple[list[str], int]:
    raw_tokens = re.findall(r"[A-Za-z0-9]+", title_fragment or "")
    stopwords = {
        "the","a","an","and","or","of","to","in","on","at","with","for","by",
    }
    tokens = [
        t.lower()
        for t in raw_tokens
        if len(t) >= 3 and not t.isdigit() and t.lower() not in stopwords
    ]
    min_hits = max(2, min(5, (len(tokens) // 2) if len(tokens) > 0 else 2))
    return tokens, min_hits




def resolve_articles_by_title(title_fragment: str) -> list:
    if not title_fragment:
        return []
    try:
        fulltext_query = (
            "CALL db.index.fulltext.queryNodes('articleTitles', $q) YIELD node, score "
            "WITH node AS a, score "
            "OPTIONAL MATCH (au:Author)-[:WROTE]->(a) "
            "OPTIONAL MATCH (a)-[:HAS_URL]->(u:URL) "
            "RETURN a.title AS title, coalesce(au.name, 'Unknown') AS author, "
            "a.publication_date AS publication_date, u.url AS source_url, score "
            "ORDER BY score DESC, a.publication_date DESC LIMIT 10"
        )
        rows = graph.query(fulltext_query, params={"q": title_fragment})
        if rows:
            # ✅ try exact title match first######################################
            exact = [r for r in rows if r["title"].strip().lower() == title_fragment.strip().lower()]
            if exact:
                return exact
            return rows
    except Exception:
        pass
    tokens, min_hits = _tokenize_title_for_match(title_fragment)
    try:
        fuzzy_query = (
            "MATCH (a:Article) "
            "OPTIONAL MATCH (au:Author)-[:WROTE]->(a) "
            "OPTIONAL MATCH (a)-[:HAS_URL]->(u:URL) "
            "WITH a, au, u, toLower(a.title) AS atitle "
            "WITH a, au, u, atitle, size([t IN $tokens WHERE atitle CONTAINS t]) AS hits "
            "WHERE hits >= $min_hits "
            "RETURN a.title AS title, coalesce(au.name, 'Unknown') AS author, "
            "a.publication_date AS publication_date, u.url AS source_url, hits "
            "ORDER BY hits DESC, a.publication_date DESC LIMIT 10"
        )
        rows = graph.query(fuzzy_query, params={"tokens": tokens, "min_hits": min_hits})
        return rows or []
    except Exception:
        return []





def classify_query(query: str, session_id: Optional[str] = None) -> str:
    """Classify query with conversation context."""
    chat_history = ""
    if session_id:
        chat_history = memory_manager.get_chat_history(session_id)

    chat_history_context = (
        f"Conversation History:\n{chat_history}\n"
        if chat_history
        else "No previous conversation history."
    )

    print(
        f"Classifying: '{query}' | Session: {session_id or 'New'} | History: {'Yes' if chat_history else 'No'}"
    )

    classification_result = (
        LLMChain(llm=llm, prompt=classification_prompt)
        .run(query=query, chat_history_context=chat_history_context)
        .strip()
        .upper()
    )

    print(f"Category: {classification_result}")

    return classification_result




def handle_greeting(query: str, session_id: Optional[str] = None) -> str:
    """Handle greeting with conversation context."""
    chat_history = ""
    if session_id:
        chat_history = memory_manager.get_chat_history(session_id)

    chat_history_context = (
        f"Conversation History:\n{chat_history}\n"
        if chat_history
        else "No previous conversation history."
    )

    return (
        LLMChain(llm=llm, prompt=greeting_prompt)
        .run(query=query, chat_history_context=chat_history_context)
        .strip()
    )




async def run_rag_music_query_stream(query: str, session_id: Optional[str] = None):
    """
    Asynchronously runs a RAG query and yields response chunks.
    This function is an async generator.
    """
    try:
        category = classify_query(query, session_id)

        if category == "GREETING":
            greeting_response = handle_greeting(query, session_id)
            yield greeting_response
            return

        chat_history = ""
        if session_id:
            chat_history = memory_manager.get_chat_history(session_id)
        chat_history_context = (
            f"Conversation History:\n{chat_history}\n"
            if chat_history
            else "No previous conversation history."
        )
        modified_qa_prompt = qa_prompt_music.partial(
            chat_history_context=chat_history_context
        )
        modified_cypher_prompt = music_query_related_cypher_prompt.partial(
            conversation_context="No prior conversation influencing query. Current query only."
        )

        try:
            if re.search(r"\bwho\s+wrote\b", query, re.IGNORECASE):
                title_fragment = _extract_quoted_title(query)
                if title_fragment:
                    rows = resolve_articles_by_title(title_fragment)
                    if rows:
                        context_str = str(rows)
                        final_prompt = modified_qa_prompt.format(
                            question=query, context=context_str
                        )
                        async for chunk in llm.astream(final_prompt):
                            yield chunk.content
                        return
        except Exception as e:
            logging.error(f"Deterministic title-author resolution failed: {e}")

        cypher_gen_chain = LLMChain(llm=llm, prompt=modified_cypher_prompt)
        cypher_query = cypher_gen_chain.run(
            question=query,
            schema=graph.schema,
            conversation_context="No prior conversation influencing query. Current query only.",
        )
        clean_query = cypher_query.strip()
        if clean_query.startswith("```cypher"):
            clean_query = (
                clean_query.replace("```cypher", "").replace("```", "").strip()
            )

        try:
            graph_result = graph.query(clean_query)
            if graph_result:

                def estimate_tokens(text: str) -> int:
                    if not text:
                        return 0
                    return max(1, len(text) // 4)

                context_window_tokens = int(
                    os.getenv("LLM_CONTEXT_WINDOW_TOKENS", "24000")
                )
                output_tokens = int(os.getenv("LLM_OUTPUT_TOKENS", "2048"))
                safety_tokens = int(os.getenv("LLM_SAFETY_MARGIN_TOKENS", "1000"))

                available_context_tokens = max(
                    1024, context_window_tokens - output_tokens - safety_tokens
                )

                pages = []
                current_page = []
                current_tokens = 0

                for row in graph_result:
                    row_str = json.dumps(row, default=str)
                    row_tokens = estimate_tokens(row_str)
                    if (
                        current_page
                        and current_tokens + row_tokens > available_context_tokens
                    ):
                        pages.append(current_page)
                        current_page = []
                        current_tokens = 0
                    current_page.append(row)
                    current_tokens += row_tokens

                if current_page:
                    pages.append(current_page)

                total_pages = len(pages)
                if total_pages == 0:
                    yield "Data Not Available"
                    return

                start_page_index = 1
                if session_id:
                    try:
                        start_page_index = max(
                            1, memory_manager.get_pagination_offset(session_id) + 1
                        )
                    except Exception:
                        start_page_index = 1

                page_index = start_page_index
                page_rows = pages[page_index - 1]
                page_context_str = json.dumps(page_rows, default=str)
                final_prompt = modified_qa_prompt.format(
                    question=query, context=page_context_str
                )
                try:
                    async for chunk in llm.astream(final_prompt):
                        yield chunk.content
                except Exception:
                    if session_id:
                        memory_manager.set_pagination_offset(session_id, page_index)
                    yield {
                        "event": "stop",
                        "reason": "length",
                        "message": "Output truncated due to token limit.",
                    }
                    return
                if session_id:
                    memory_manager.set_pagination_offset(session_id, page_index)
                    if page_index >= total_pages:
                        memory_manager.reset_pagination_offset(session_id)
                if page_index >= total_pages:
                    yield {"event": "stop", "reason": "natural"}
                else:
                    yield {"event": "stop", "reason": "length"}
                return
            else:
                raw_context = "Data Not Available"
        except Exception as e:
            print(f"Cypher Query Error: {e}")
            raw_context = "Data Not Available"

        if (
            raw_context == "Data Not Available"
            or not raw_context
            or raw_context == []
            or raw_context == ""
            or "I am sorry, but I do not have" in str(raw_context)
            or "I don't have" in str(raw_context)
            or "unable to answer" in str(raw_context)
            or "unable to provide" in str(raw_context)
            or "data is not available" in str(raw_context)
        ):
            semantic_result = await run_semantic_query_async(query)
            if semantic_result:
                yield semantic_result
            else:
                yield "I could not find relevant information in the music database."
            return

        if not graph_result:
            yield "I could not find relevant information in the music database."
            return

    except Exception as e:
        logging.error(f"RAG streaming query execution failed: {e}")
        yield "I encountered an error while processing your request."




async def run_rag_date_query_stream(
    query: str, session_id: Optional[str] = None
):  
    """
    Asynchronously runs a RAG query and yields response chunks.
    This function is an async generator.
    """
    try:
        logging.info(f"Received query: {query}")
        category = classify_query(query, session_id)
        if category == "GREETING":
            greeting_response = handle_greeting(query, session_id)
            yield greeting_response
            return

        chat_history = ""
        if session_id:
            chat_history = memory_manager.get_chat_history(session_id)
        chat_history_context = (
            f"Conversation History:\n{chat_history}\n"
            if chat_history
            else "No previous conversation history."
        )
        modified_qa_prompt = qa_prompt_date.partial(
            chat_history_context=chat_history_context
        )
        modified_cypher_prompt = date_query_related_cypher_prompt.partial(
            conversation_context="No prior conversation influencing query. Current query only."
        )

        try:
            if re.search(
                r"\b(when\s+was|publication\s+date|published\??)\b",
                query,
                re.IGNORECASE,
            ):
                title_fragment = _extract_quoted_title(query)
                if title_fragment:
                    rows = resolve_articles_by_title(title_fragment)
                    if rows:
                        # ✅ pick the best (first) match ######################################
                        best = rows[0]
                        context_str = str(
                                   {
                                    "title": best.get("title"),
                                    "publication_date": best.get("publication_date"),
                                    "source_url": best.get("source_url"),
                                   }
                        )
                        final_prompt = modified_qa_prompt.format(
                            question=query, context=context_str
                        )
                        async for chunk in llm.astream(final_prompt):
                            yield chunk.content
                        return
        except Exception as e:
            logging.error(
                f"Deterministic title-publication date resolution failed: {e}"
            )

        cypher_gen_chain = LLMChain(llm=llm, prompt=modified_cypher_prompt)
        cypher_query = cypher_gen_chain.run(
            question=query,
            schema=graph.schema,
            conversation_context="No prior conversation influencing query. Current query only.",
        )
        clean_query = cypher_query.strip()
        if clean_query.startswith("```cypher"):
            clean_query = (
                clean_query.replace("```cypher", "").replace("```", "").strip()
            )  
        logging.info(f"Generated Cypher query:\n{clean_query}")
        try:
            graph_result = graph.query(clean_query) 
            logging.debug(f"Neo4j raw result: {graph_result}") 
            if graph_result:
                
                def estimate_tokens(text: str) -> int:
                    if not text:
                        return 0
                    return max(1, len(text) // 4)

                context_window_tokens = int(
                    os.getenv("LLM_CONTEXT_WINDOW_TOKENS", "24000")
                )
                output_tokens = int(os.getenv("LLM_OUTPUT_TOKENS", "2048"))
                safety_tokens = int(os.getenv("LLM_SAFETY_MARGIN_TOKENS", "1000"))

                available_context_tokens = max(
                    1024, context_window_tokens - output_tokens - safety_tokens
                )

                pages = []
                current_page = []
                current_tokens = 0

                for row in graph_result:
                    row_str = json.dumps(row, default=str)
                    row_tokens = estimate_tokens(row_str)
                    if (
                        current_page
                        and current_tokens + row_tokens > available_context_tokens
                    ):
                        pages.append(current_page)
                        current_page = []
                        current_tokens = 0
                    current_page.append(row)
                    current_tokens += row_tokens

                if current_page:
                    pages.append(current_page)

                total_pages = len(pages)
                if total_pages == 0:
                    yield "Data Not Available"
                    return

                start_page_index = 1
                if session_id:
                    try:
                        start_page_index = max(
                            1, memory_manager.get_pagination_offset(session_id) + 1
                        )
                    except Exception:
                        start_page_index = 1

                page_index = start_page_index
                if page_index > len(pages):
                    yield {"event": "stop", "reason": "natural"}
                    return
                page_rows = pages[page_index - 1]
                page_context_str = json.dumps(page_rows, default=str)
                redacted_context = page_context_str.replace(
                    "Hot Boy Turk", "[REDACTED]"
                )  
                final_prompt = modified_qa_prompt.format(
                    question=query, context=redacted_context
                )
                try:
                    async for chunk in llm.astream(final_prompt):
                        yield chunk.content
                except Exception:
                    if session_id:
                        memory_manager.set_pagination_offset(
                            session_id, page_index - 1
                        ) 
                    yield {
                        "event": "stop",
                        "reason": "length",
                        "message": "Output truncated due to token limit.",
                    }
                    return
                if session_id:
                    memory_manager.set_pagination_offset(session_id, page_index)
                    if page_index >= total_pages:
                        memory_manager.reset_pagination_offset(session_id)
                if page_index >= total_pages:
                    yield {"event": "stop", "reason": "natural"}
                else:
                    yield {"event": "stop", "reason": "length"}
                return
            else:
                raw_context = "Data Not Available"
        except Exception as e:
            print(f"Cypher Query Error: {e}")
            raw_context = "Data Not Available"

        if (
            raw_context == "Data Not Available"
            or not raw_context
            or raw_context == []
            or raw_context == ""
            or "I am sorry, but I do not have" in str(raw_context)
            or "I don't have" in str(raw_context)
            or "unable to answer" in str(raw_context)
            or "unable to provide" in str(raw_context)
            or "data is not available" in str(raw_context)
        ):
            semantic_result = await run_semantic_query_async(query)
            if semantic_result:
                yield semantic_result
            else:
                yield "I could not find relevant information in the music database."
            return

        if not graph_result:
            yield "I could not find relevant information in the music database."
            return

    except Exception as e:
        logging.error(f"RAG streaming query execution failed: {e}")
        yield "I encountered an error while processing your request."








def _is_continue(text: str) -> bool:
    t = (text or "").strip().lower()
    return t in {
        "continue",
        "next",
        "more",
        "show more",
        "continue please",
        "keep going",
    }





async def run_rag_pipeline_stream(
    query: str, session_id: Optional[str] = None
): 
    """Run RAG pipeline with conversation memory, using an async generator for streaming."""
    print(f"\n Query: '{query}'")

    if session_id is None:
        session_id, _ = memory_manager.get_or_create_session()
        print(f"New session: {session_id}")
    else:
        session_id, _ = memory_manager.get_or_create_session(session_id)
        print(f"Existing session: {session_id}")

    effective_query = query
    last_q = memory_manager.get_last_query(session_id) if session_id else ""
    if _is_continue(query):
        if last_q:
            effective_query = last_q
        
    if session_id and not _is_continue(query):
        if not last_q or last_q.strip() != query.strip():
            memory_manager.reset_pagination_offset(session_id)
            memory_manager.set_last_query(session_id, effective_query)

    category = classify_query(effective_query, session_id)  

    print(f"Routing to: {category}")
    if category == "GREETING":
        yield handle_greeting(effective_query, session_id)  
        return
    elif category == "MUSIC_RELATED":
        async for chunk in run_rag_music_query_stream(effective_query, session_id):  
            yield chunk  
        return
    elif category == "DATE_RELATED":
        async for chunk in run_rag_date_query_stream(effective_query, session_id):  
            yield chunk  
        return
    elif category == "PLEASE ENTER A VALID QUERY SO I CAN GIVE YOU AN ANSWER.":
        yield "Please enter a valid query so I can give you an answer."
        return

    else:
        yield "Sorry, I can only answer music-related questions."

    if not _is_continue(query):
        if session_id:
            memory_manager.set_last_query(session_id, query)
            memory_manager.reset_pagination_offset(session_id)
    print(f"Saved query to memory | Session: {session_id}")

