
from langchain.memory import ConversationBufferWindowMemory
from typing import Dict, Optional
import uuid


class ConversationMemoryManager:
    def __init__(self, window_size: int = 7):
        self.window_size = window_size
        self.sessions: Dict[str, ConversationBufferWindowMemory] = {}
        self.pagination_offsets: Dict[str, int] = {}
        self.last_queries: Dict[str, str] = {}

    def get_or_create_session(self, session_id: Optional[str] = None) -> tuple[str, ConversationBufferWindowMemory]:
        if session_id is None:
            session_id = str(uuid.uuid4())

        if session_id not in self.sessions:
            self.sessions[session_id] = ConversationBufferWindowMemory(
                k=self.window_size,
                memory_key="chat_history",
                return_messages=True
            )

        return session_id, self.sessions[session_id]

    def add_exchange(self, session_id: str, human_input: str, ai_response: str):
        if session_id in self.sessions:
            memory = self.sessions[session_id]
            memory.save_context(
                {"input": human_input},
                {"output": ai_response}
            )

    def get_chat_history(self, session_id: str) -> str:
        if session_id not in self.sessions:
            return ""

        memory = self.sessions[session_id]
        chat_history = memory.load_memory_variables({})

        if not chat_history.get("chat_history"):
            return ""

        formatted_history = []
        for message in chat_history["chat_history"]:
            if hasattr(message, 'type'):
                if message.type == "human":
                    formatted_history.append(f"Human: {message.content}")
                elif message.type == "ai":
                    formatted_history.append(f"Assistant: {message.content}")

        return "\n".join(formatted_history)

    def clear_session(self, session_id: str):
        if session_id in self.sessions:
            self.sessions[session_id].clear()

    def delete_session(self, session_id: str):
        if session_id in self.sessions:
            del self.sessions[session_id]
            if session_id in self.pagination_offsets:
                del self.pagination_offsets[session_id]
            if session_id in self.last_queries:
                del self.last_queries[session_id]

    def get_pagination_offset(self, session_id: str) -> int:
        return self.pagination_offsets.get(session_id, 0)

    def set_pagination_offset(self, session_id: str, offset: int):
        self.pagination_offsets[session_id] = max(0, int(offset))

    def reset_pagination_offset(self, session_id: str):
        self.pagination_offsets[session_id] = 0

    def set_last_query(self, session_id: str, query: str):
        self.last_queries[session_id] = query

    def get_last_query(self, session_id: str) -> str:
        return self.last_queries.get(session_id, "")

memory_manager = ConversationMemoryManager()