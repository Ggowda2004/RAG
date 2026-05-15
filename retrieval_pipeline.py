# =========================
# 4_history_aware_generation.py
# =========================

import os
import re

from dotenv import load_dotenv

from langchain_chroma import Chroma

from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    AIMessage,
)

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_ollama import ChatOllama

from rag_config import CHROMA_METADATA, EMBED_MODEL, PERSIST_DIRECTORY

from state import candidate_list

load_dotenv()

MAX_HISTORY = 6

# session_id -> list of HumanMessage | AIMessage
chat_sessions: dict[str, list] = {}

_vectorstore = None
_model = None


def _persist_has_data(persist_directory: str) -> bool:
    if not os.path.isdir(persist_directory):
        return False
    return any(os.scandir(persist_directory))


def get_vectorstore():
    global _vectorstore
    if _vectorstore is not None:
        return _vectorstore
    if not _persist_has_data(PERSIST_DIRECTORY):
        return None
    embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    _vectorstore = Chroma(
        persist_directory=PERSIST_DIRECTORY,
        embedding_function=embedding_model,
        collection_metadata=CHROMA_METADATA,
    )
    return _vectorstore


def get_model():
    global _model
    if _model is None:
        model_name = os.getenv("OLLAMA_MODEL", "llama3.2")
        _model = ChatOllama(model=model_name, temperature=0)
    return _model


def reset_vectorstore_cache():
    """Call after full re-ingestion that replaces the DB directory."""
    global _vectorstore
    _vectorstore = None


def extract_candidate(question: str):
    question = question.lower()
    for candidate in candidate_list():
        pattern = rf"\b{re.escape(candidate)}\b"
        if re.search(pattern, question):
            return candidate
    return None


def _session_history(session_id: str) -> list:
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []
    return chat_sessions[session_id]


def ask_question(user_question: str, session_id: str = "default"):
    db = get_vectorstore()
    if db is None:
        return (
            "No resume index found yet. Upload at least one PDF resume first, "
            "then ask again."
        )

    model = get_model()
    chat_history = _session_history(session_id)

    if chat_history:
        rewrite_messages = [
            SystemMessage(
                content="""
Rewrite the user's latest question into a clear standalone search query.

DO NOT answer the question.

ONLY rewrite the query.
"""
            )
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]
        rewritten_question = model.invoke(rewrite_messages).content.strip()
    else:
        rewritten_question = user_question

    candidate = extract_candidate(rewritten_question)

    if candidate:
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 5,
                "fetch_k": 15,
                "filter": {"candidate": candidate},
            },
        )
    else:
        retriever = db.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 5,
                "fetch_k": 15,
            },
        )

    docs = retriever.invoke(rewritten_question)

    context = "\n\n".join(
        [
            f"""
Candidate:
{doc.metadata.get('candidate', 'unknown')}

Content:
{doc.page_content}
"""
            for doc in docs
        ]
    )

    final_prompt = f"""
You are an AI resume assistant.

Answer ONLY using the provided context.

If the answer is not present in the context,
say:
"I could not find that information in the document."

Context:
{context}

Question:
{user_question}
"""

    messages = (
        [
            SystemMessage(
                content="""
You are a helpful AI resume assistant.

Only answer from the provided context.
"""
            )
        ]
        + chat_history
        + [HumanMessage(content=final_prompt)]
    )

    result = model.invoke(messages)
    answer = result.content

    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))
    chat_sessions[session_id] = chat_history[-MAX_HISTORY:]

    return answer


def start_chat():
    session_id = "cli"
    while True:
        question = input("\nQuestion: ")
        if question.lower() == "quit":
            break
        answer = ask_question(question, session_id=session_id)
        print(f"\nAnswer:\n{answer}")


if __name__ == "__main__":
    start_chat()
