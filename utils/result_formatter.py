# from langchain.chains import LLMChain
# from llm.prompts import formatter_prompt
# from llm.setup_llm import llm
# import warnings
# import logging
# import asyncio
# import sys
# import json
# import re
# import os



# warnings.filterwarnings("ignore")

# logger = logging.getLogger(__name__)
# logger.setLevel(logging.INFO)



# formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s')
# stream_handler = logging.StreamHandler(sys.stdout)
# stream_handler.setFormatter(formatter)
# logger.addHandler(stream_handler)



# if llm:
#     formatter_chain = LLMChain(llm=llm, prompt=formatter_prompt)
#     logger.info("Formatter chain initialized successfully.")
# else:
#     formatter_chain = None
#     logger.warning("LLM not initialized, formatter chain will not be functional.")



# def _remove_duplicate_content(content: str) -> str:
#     try:
#         data = json.loads(content)
#         if isinstance(data, list):
#             unique_items = []
#             seen = set()
#             for item in data:
#                 item_str = json.dumps(item, sort_keys=True)
#                 if item_str not in seen:
#                     unique_items.append(item)
#                     seen.add(item_str)
#             return json.dumps(unique_items, indent=2)
#     except (json.JSONDecodeError, TypeError):
#         lines = content.split('\n')
#         unique_lines = []
#         seen = set()
#         for line in lines:
#             stripped = line.strip()
#             if stripped and stripped not in seen:
#                 unique_lines.append(line)
#                 seen.add(stripped)
#         return '\n'.join(unique_lines)
    
#     return content



# def _sanitize_katex_conflicts(text: str) -> str:
#     """
#     Remove or neutralize symbols/patterns that can trigger KaTeX errors.
#     """
#     text = text.replace("$$", "")
#     text = text.replace("$", "")

#     text = re.sub(r'\\\((.*?)\\\)', r'\1', text)   # \( ... \)
#     text = re.sub(r'\\\[(.*?)\\\]', r'\1', text)   # \[ ... \]
#     text = re.sub(r'\\begin\{.*?\}.*?\\end\{.*?\}', '', text, flags=re.DOTALL)

   
#     text = text.replace("^", "")
#     text = text.replace("_", "")
#     text = text.replace("{", "")
#     text = text.replace("}", "")
#     text = text.replace("\\", "")

   
#     text = text.replace("~", "")
#     text = text.replace("&", "and")  
#     text = text.replace("%", "")
#     text = text.replace("#", "")

#     return text



# def _clean_formatted_response(response: str) -> str:
#     lines = response.split('\n')
#     cleaned_lines = []
#     prev_line = None

#     for line in lines:
#         if line != prev_line or line.strip() == '':
#             cleaned_lines.append(line)
#         prev_line = line

#     response_text = '\n'.join(cleaned_lines)
#     response_text = re.sub(r'(\d+\. .+?)\n\1', r'\1', response_text)

#     url_pattern = r'https?://[^\s]+'
#     urls_seen = set()

#     def replace_url(match):
#         url = match.group(0)
#         if url in urls_seen:
#             return ''
#         urls_seen.add(url)
#         return url

#     response_text = re.sub(url_pattern, replace_url, response_text)
#     response_text = re.sub(r'\n{3,}', '\n\n', response_text)
#     response_text = _sanitize_katex_conflicts(response_text)
#     return response_text.strip()



# async def format_result_async(question: str, raw_result: str, source: str) -> str:
#     if not formatter_chain:
#         logger.error("Cannot format result because the formatter chain is not initialized.")
#         return f"Apologies, I cannot format the result as the LLM is not set up. Raw result:\n{raw_result.strip()}"

#     try:
#         cleaned_raw_result = _remove_duplicate_content(raw_result)
#         response = await asyncio.to_thread(formatter_chain.invoke,
#                 {
#                     "question": question.strip(),
#                     "raw_result": cleaned_raw_result.strip(),
#                     "source": source.strip()
#                 }
#         )
#         formatted_text = response.get("text", "").strip()
#         formatted_text = _clean_formatted_response(formatted_text)
#         formatted_text = _sanitize_katex_conflicts(formatted_text)

#         logger.info(f"[Formatter] Successfully formatted result for source: {source}")
#         return formatted_text
    
#     except Exception as e:
#         logger.error(f"[Formatter Error] Error during formatting: {e}")
#         return f"{raw_result.strip()}  \n\n(Note: Please try rephrasing or asking a different question.)"


'''

from llm.prompts import formatter_prompt_date, formatter_prompt_music
from langchain.chains import LLMChain
from llm.setup_llm import llm
import warnings
import logging
import asyncio
import html
import sys
import json
import re
import os
import re


warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)



formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s')
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)


# Create formatter chains for each category
if llm:
    formatter_chain_date = LLMChain(llm=llm, prompt=formatter_prompt_date)
    formatter_chain_music = LLMChain(llm=llm, prompt=formatter_prompt_music)
    logger.info("Formatter chains initialized successfully.")
else:
    formatter_chain_date = formatter_chain_music = None
    logger.warning("LLM not initialized, formatter chains will not be functional.")


# --- Utility cleaning functions (keep same as yours) ---
def _remove_duplicate_content(content: str) -> str:
    try:
        data = json.loads(content)
        if isinstance(data, list):
            unique_items, seen = [], set()
            for item in data:
                item_str = json.dumps(item, sort_keys=True)
                if item_str not in seen:
                    unique_items.append(item)
                    seen.add(item_str)
            return json.dumps(unique_items, indent=2)
    except (json.JSONDecodeError, TypeError):
        lines = content.split('\n')
        unique_lines, seen = [], set()
        for line in lines:
            stripped = line.strip()
            if stripped and stripped not in seen:
                unique_lines.append(line)
                seen.add(stripped)
        return '\n'.join(unique_lines)
    return content


def _sanitize_katex_conflicts(text: str) -> str:
    """
    Remove or neutralize symbols/patterns that can trigger KaTeX errors.
    """
    text = text.replace("```", "")   # remove code fences
    text = text.replace("markdown", "")
    text = text.replace("$$", "")
    text = text.replace("$", "")

    text = re.sub(r'\\\((.*?)\\\)', r'\1', text)   # \( ... \)
    text = re.sub(r'\\\[(.*?)\\\]', r'\1', text)   # \[ ... \]
    text = re.sub(r'\\begin\{.*?\}.*?\\end\{.*?\}', '', text, flags=re.DOTALL)

   
    text = text.replace("^", "")
    text = text.replace("_", "")
    text = text.replace("{", "")
    text = text.replace("}", "")
    text = text.replace("\\", "")

    text = text.replace("\\", "")
    text = text.replace("\\", "")
    text = text.replace("\\", "")
    text = text.replace("\\", "")

   
    text = text.replace("~", "")
    text = text.replace("&", "and")  
    text = text.replace("%", "")
    text = text.replace("#", "")

    return text

# def _decode_unicode_escapes(text: str) -> str:
#     """Convert unicode escapes like \\u2018 into actual characters (‘)."""
#     try:
#         return text.encode("utf-8").decode("unicode_escape")
#     except Exception:
#         return text



def _decode_unicode_escapes(text: str) -> str:
    """
    Convert Unicode escapes (e.g., \\u2018) and mojibake (e.g., u00e2u0080u0099) into actual characters.
    """
    # Step 1: Handle standard Unicode escapes (e.g., \u2018)
    try:
        text = text.encode().decode("unicode_escape")
    except UnicodeDecodeError as e:
        logger.warning(f"Failed to decode standard Unicode escapes: {e}")

    # Step 2: Handle mojibake sequences (e.g., u00e2u0080u0099 or u00e2 u0080 u0099)
    def fix_mojibake(match):
        # Extract hex digits from the sequence (ignoring spaces)
        hex_sequence = re.sub(r'\s+', '', match.group(0))  # Remove spaces
        parts = re.findall(r'u00([0-9a-fA-F]{2})', hex_sequence)
        if not parts:
            logger.warning(f"Invalid mojibake sequence: {match.group(0)}")
            return match.group(0)  # Return unchanged if invalid

        # Convert hex parts to bytes and attempt UTF-8 decoding
        try:
            byte_sequence = bytes(int(h, 16) for h in parts)
            decoded = byte_sequence.decode("utf-8")
            logger.debug(f"Decoded mojibake {match.group(0)} to {decoded}")
            return decoded
        except (ValueError, UnicodeDecodeError) as e:
            logger.warning(f"Failed to decode mojibake {match.group(0)}: {e}")
            return match.group(0)  # Return unchanged if decoding fails

    # Match sequences like u00e2u0080u0099 or u00e2 u0080 u0099
    mojibake_pattern = r'(?:u00[0-9a-fA-F]{2}\s*){2,}'
    text = re.sub(mojibake_pattern, fix_mojibake, text)

    return text



def _clean_formatted_response(response: str) -> str:
    lines = response.split('\n')
    cleaned_lines = []
    prev_line = None
    for line in lines:
        if line != prev_line or line.strip() == '':
            cleaned_lines.append(line)
        prev_line = line
    response_text = '\n'.join(cleaned_lines)
    response_text = re.sub(r'(\d+\. .+?)\n\1', r'\1', response_text)
    url_pattern = r'https?://[^\s]+'
    urls_seen = set()

    def replace_url(match):
        url = match.group(0)
        if url in urls_seen:
            return ''
        urls_seen.add(url)
        return url

    response_text = re.sub(url_pattern, replace_url, response_text)
    response_text = re.sub(r'\n{3,}', '\n\n', response_text)
    response_text = _sanitize_katex_conflicts(response_text)
    response_text = _decode_unicode_escapes(response_text)   # ✅ fix here

    return response_text.strip()


# --- Main formatter function ---
async def format_result_async(question: str, raw_result: str, source: str, category: str = None) -> str:
    """
    Dynamically formats result based on category.
    category = "DATE_RELATED" | "MUSIC_RELATED" | None
    """

    if not (formatter_chain_date and formatter_chain_music):
        logger.error("Formatter chains not initialized.")
        return f"LLM not available. Raw result:\n{raw_result.strip()}"

    try:
        cleaned_raw_result = _remove_duplicate_content(raw_result)

        # Select the correct formatter chain
        if category == "DATE_RELATED":
            chain = formatter_chain_date
        elif category == "MUSIC_RELATED":
            chain = formatter_chain_music
        else:
            # fallback → use music chain for dynamic/general formatting
            chain = formatter_chain_music  

        response = await asyncio.to_thread(
            chain.invoke,
            {
                "question": question.strip(),
                "raw_result": cleaned_raw_result.strip(),
                "source": source.strip()
            }
        )

        formatted_text = response.get("text", "").strip()
        formatted_text = _clean_formatted_response(formatted_text)
        formatted_text = _sanitize_katex_conflicts(formatted_text)

        logger.info(f"[Formatter] Successfully formatted result for category={category}, source={source}")
        return formatted_text

    except Exception as e:
        logger.error(f"[Formatter Error] {e}")
        return f"{raw_result.strip()}  \n\n(Note: Please try rephrasing or asking a different question.)"

''' 




from llm.prompts import formatter_prompt_date, formatter_prompt_music
from langchain.chains import LLMChain
from llm.setup_llm import llm
import warnings
import logging
import asyncio
import html
import sys
import json
import re
import os

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s')
stream_handler = logging.StreamHandler(sys.stdout)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)

# Create formatter chains for each category
if llm:
    formatter_chain_date = LLMChain(llm=llm, prompt=formatter_prompt_date)
    formatter_chain_music = LLMChain(llm=llm, prompt=formatter_prompt_music)
    logger.info("Formatter chains initialized successfully.")
else:
    formatter_chain_date = formatter_chain_music = None
    logger.warning("LLM not initialized, formatter chains will not be functional.")

# --- Utility cleaning functions ---
def _remove_duplicate_content(content: str) -> str:
    try:
        data = json.loads(content)
        if isinstance(data, list):
            unique_items, seen = [], set()
            for item in data:
                item_str = json.dumps(item, sort_keys=True)
                if item_str not in seen:
                    unique_items.append(item)
                    seen.add(item_str)
            return json.dumps(unique_items, indent=2)
    except (json.JSONDecodeError, TypeError):
        lines = content.split('\n')
        unique_lines, seen = [], set()
        for line in lines:
            stripped = line.strip()
            if stripped and stripped not in seen:
                unique_lines.append(line)
                seen.add(stripped)
        return '\n'.join(unique_lines)
    return content

def _sanitize_katex_conflicts(text: str) -> str:
    """
    Remove or neutralize symbols/patterns that can trigger KaTeX errors.
    """
    # Remove code fences and keywords
    text = text.replace("```", "").replace("markdown", "")

    # Remove LaTeX delimiters
    text = text.replace("$$", "").replace("$", "")
    text = re.sub(r'\\$$ (.*?)\\ $$', r'\1', text)  # $$  ...  $$
    text = re.sub(r'\\$$ (.*?)\\ $$', r'\1', text)  # $$  ...  $$
    text = re.sub(r'\\begin\{.*?\}.*?\\end\{.*?\}', '', text, flags=re.DOTALL)

    # Remove problematic characters (consolidated)
    replacements = {
        '^': '',
        '_': '',
        '{': '',
        '}': '',
        '\\': '',
        '~': '',
        '%': '',
        '#': '',
        '&': 'and'
    }
    for old, new in replacements.items():
        text = text.replace(old, new)

    return text

def _decode_unicode_escapes(text: str) -> str:
    """
    Convert Unicode escapes (e.g., \\u2019, u2019) and mojibake (e.g., u00e2u0080u0099) into actual characters.
    """
    # Step 1: Handle literal \uXXXX sequences (e.g., \u2019 or u2019 as text)
    def replace_unicode(match):
        try:
            hex_code = match.group(1)
            return chr(int(hex_code, 16))
        except ValueError:
            logger.warning(f"Invalid Unicode sequence: {match.group(0)}")
            return match.group(0)

    # Match \uXXXX or uXXXX (case-insensitive, 4 hex digits)
    text = re.sub(r'(?:\\)?u([0-9a-fA-F]{4})', replace_unicode, text)

    # Step 2: Handle standard Unicode escapes (e.g., \\u2019 from encoded strings)
    try:
        # Encode to ASCII bytes (fails if non-ASCII present, which is good to skip)
        ascii_bytes = text.encode('ascii', errors='strict')
        text = ascii_bytes.decode('unicode_escape')
        logger.debug("Successfully decoded standard Unicode escapes.")
    except Exception as e:
        logger.debug(f"Skipped standard Unicode escape decoding: {e} (likely non-ASCII content)")

    # Step 3: Handle mojibake sequences (e.g., u00e2u0080u0099 or u00e2 u0080 u0099 -> ’)
    def fix_mojibake(match):
        # Extract hex digits from the sequence (ignoring spaces)
        hex_sequence = re.sub(r'\s+', '', match.group(0))  # Remove spaces
        parts = re.findall(r'u00([0-9a-fA-F]{2})', hex_sequence)
        if not parts or len(parts) < 2:
            logger.warning(f"Invalid or too short mojibake sequence: {match.group(0)}")
            return match.group(0)  # Return unchanged if invalid

        # Convert hex parts to bytes and attempt UTF-8 decoding
        try:
            byte_sequence = bytes(int(h, 16) for h in parts)
            decoded = byte_sequence.decode("utf-8")
            logger.debug(f"Decoded mojibake '{match.group(0)}' to '{decoded}'")
            return decoded
        except (ValueError, UnicodeDecodeError) as e:
            logger.warning(f"Failed to decode mojibake '{match.group(0)}': {e}")
            return match.group(0)  # Return unchanged if decoding fails

    # Match sequences like u00e2u0080u0099 or u00e2 u0080 u0099 (2+ repetitions for multi-byte chars)
    mojibake_pattern = r'(?:u00[0-9a-fA-F]{2}\s*){2,}'
    text = re.sub(mojibake_pattern, fix_mojibake, text, flags=re.IGNORECASE)

    return text


def _clean_formatted_response(response: str) -> str:
    lines = response.split('\n')
    cleaned_lines = []
    prev_line = None
    for line in lines:
        if line != prev_line or line.strip() == '':
            cleaned_lines.append(line)
        prev_line = line
    response_text = '\n'.join(cleaned_lines)
    response_text = re.sub(r'(\d+\. .+?)\n\1', r'\1', response_text)
    url_pattern = r'https?://[^\s]+'
    urls_seen = set()

    def replace_url(match):
        url = match.group(0)
        if url in urls_seen:
            return ''
        urls_seen.add(url)
        return url

    response_text = re.sub(url_pattern, replace_url, response_text)
    response_text = re.sub(r'\n{3,}', '\n\n', response_text)
    response_text = _sanitize_katex_conflicts(response_text)
    response_text = _decode_unicode_escapes(response_text)  # Final pass for any lingering issues

    return response_text.strip()

# --- Main formatter function ---
async def format_result_async(question: str, raw_result: str, source: str, category: str = None) -> str:
    """
    Dynamically formats result based on category.
    category = "DATE_RELATED" | "MUSIC_RELATED" | None
    """

    if not (formatter_chain_date and formatter_chain_music):
        logger.error("Formatter chains not initialized.")
        return f"LLM not available. Raw result:\n{raw_result.strip()}"

    try:
        cleaned_raw_result = _remove_duplicate_content(raw_result)
        cleaned_raw_result = _decode_unicode_escapes(cleaned_raw_result)  # ✅ Decode here to clean input before LLM

        # Select the correct formatter chain
        if category == "DATE_RELATED":
            chain = formatter_chain_date
        elif category == "MUSIC_RELATED":
            chain = formatter_chain_music
        else:
            # fallback → use music chain for dynamic/general formatting
            chain = formatter_chain_music  

        response = await asyncio.to_thread(
            chain.invoke,
            {
                "question": question.strip(),
                "raw_result": cleaned_raw_result.strip(),
                "source": source.strip()
            }
        )

        formatted_text = response.get("text", "").strip()
        formatted_text = _clean_formatted_response(formatted_text)
        formatted_text = _sanitize_katex_conflicts(formatted_text)

        logger.info(f"[Formatter] Successfully formatted result for category={category}, source={source}")
        return formatted_text

    except Exception as e:
        logger.error(f"[Formatter Error] {e}")
        return f"{raw_result.strip()}  \n\n(Note: Please try rephrasing or asking a different question.)"