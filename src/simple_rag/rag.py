from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

SUPPORTED_EXTENSIONS = {".md", ".txt"}

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You answer questions using only the provided context.
If the answer is not supported by the context, say "I don't know based on the provided documents."
Keep the answer concise and factual.

Context:
{context}

Question: {question}
"""
)


@dataclass(slots=True)
class RAGResult:
    answer: str
    documents: list[Document]


class SimpleRAG:
    """Minimal RAG pipeline over local text files."""

    def __init__(self, data_dir: Path) -> None:
        load_dotenv()
        self.data_dir = data_dir
        self.documents = load_documents(data_dir)
        self.chunks = split_documents(self.documents)

        require_env("OPENAI_API_KEY")

        embeddings = OpenAIEmbeddings(
            model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
        )
        self.vector_store = InMemoryVectorStore(embedding=embeddings)
        self.vector_store.add_documents(self.chunks)

        top_k = int(os.getenv("TOP_K", "4"))
        self.retriever = self.vector_store.as_retriever(search_kwargs={"k": top_k})

        llm = ChatOpenAI(
            model=os.getenv("CHAT_MODEL", "gpt-4.1-mini"),
            temperature=0,
        )
        self.answer_chain = ANSWER_PROMPT | llm | StrOutputParser()

    @property
    def source_count(self) -> int:
        return len(self.documents)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    def ask(self, question: str) -> RAGResult:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")

        retrieved_docs = list(self.retriever.invoke(question))
        context = format_documents(retrieved_docs)
        answer = self.answer_chain.invoke(
            {
                "context": context,
                "question": question,
            }
        )
        return RAGResult(answer=answer, documents=retrieved_docs)


def require_env(name: str) -> None:
    if not os.getenv(name):
        raise RuntimeError(
            f"{name} is not set. Copy .env.example to .env and add your credentials."
        )


def load_documents(data_dir: Path) -> list[Document]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory does not exist: {data_dir}")

    documents: list[Document] = []
    for path in sorted(data_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        text = path.read_text(encoding="utf-8").strip()
        if not text:
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={"source": str(path.relative_to(data_dir.parent))},
            )
        )

    if not documents:
        raise ValueError(
            f"No supported documents found in {data_dir}. Add .md or .txt files."
        )

    return documents


def split_documents(documents: Sequence[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
    )
    return list(splitter.split_documents(list(documents)))


def format_documents(documents: Sequence[Document]) -> str:
    formatted_chunks: list[str] = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", f"document-{index}")
        formatted_chunks.append(f"[Source: {source}]\n{document.page_content}")
    return "\n\n".join(formatted_chunks)


def unique_sources(documents: Sequence[Document]) -> list[str]:
    seen: set[str] = set()
    sources: list[str] = []
    for document in documents:
        source = str(document.metadata.get("source", "unknown"))
        if source not in seen:
            seen.add(source)
            sources.append(source)
    return sources
