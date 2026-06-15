import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()


def get_llm():
    google_api_key = os.getenv("GOOGLE_API_KEY")
    # print(google_api_key)
    if not google_api_key:
        raise ValueError("Missing GOOGLE_API_KEY.")
    
    return ChatGoogleGenerativeAI(
        model="gemini-2.0-flash-lite",
        temperature=0.0,
        google_api_key=google_api_key
    )

llm = get_llm()
