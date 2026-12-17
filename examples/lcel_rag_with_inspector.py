"""Example: Integrate RAGInspector inside an LCEL RAG pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rag_inspector.config import InspectorConfig
from rag_inspector.inspector import RAGInspector
from rag_inspector.models.document import NormalizedChunk
from rag_inspector.reporting import format_console_report, to_diagnostic_report

try:
    from langchain_core.documents import Document as LangChainDocument
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.runnables import RunnableLambda, RunnablePassthrough
except ImportError:  # pragma: no cover - standalone fallback without langchain_core
    LangChainDocument = None  # type: ignore[assignment,misc]
    StrOutputParser = None  # type: ignore[assignment,misc]
    ChatPromptTemplate = None  # type: ignore[assignment,misc]
    RunnableLambda = None  # type: ignore[assignment,misc]
    RunnablePassthrough = None  # type: ignore[assignment,misc]


@dataclass
class _FallbackDoc:
    """Fallback document when langchain_core is not installed."""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _make_doc(content: str, metadata: dict[str, Any]) -> Any:
    """Create a LangChain Document if available, else a fallback doc."""
    if LangChainDocument is not None:
        return LangChainDocument(page_content=content, metadata=metadata)
    return _FallbackDoc(page_content=content, metadata=metadata)


def _fake_retriever(question: str) -> list[Any]:
    """Mock retriever step returning sample documents."""
    _ = question
    return [
        _make_doc(
            "RAG combines document retrieval with LLM generation to ground answers in source text.",
            {"source": "rag_overview.md"},
        ),
        _make_doc(
            "Always validate chunk metadata and deduplicate near-identical chunks before prompting.",
            {"source": "rag_best_practices.md"},
        ),
    ]


def _inspect_retrieved_docs(payload: dict[str, Any]) -> dict[str, Any]:
    """Run RAGInspector on retrieved docs and attach context + diagnostic report."""
    question: str = payload["question"]
    docs: list[Any] = payload["docs"]

    chunks = [
        NormalizedChunk(
            index=i,
            page_content=doc.page_content,
            metadata=dict(getattr(doc, "metadata", {}) or {}),
        )
        for i, doc in enumerate(docs)
    ]

    inspector = RAGInspector(InspectorConfig(required_metadata=["source"]))
    raw_result = inspector.inspect(chunks)
    report = to_diagnostic_report(raw_result, query=question)

    formatted_context = "\n\n".join(
        f"[{i}] {chunk.page_content}" for i, chunk in enumerate(chunks)
    )
    return {
        "question": question,
        "context": formatted_context,
        "report": report,
    }


def _mock_llm_answer(prompt_inputs: dict[str, str]) -> str:
    """Simulated LLM step; swap with ChatOpenAI / ChatAnthropic / etc. in production."""
    question = prompt_inputs["question"]
    context = prompt_inputs["context"]
    return (
        f"Answer for '{question}' based on {len(context.splitlines())} context line(s)."
    )


def run_with_lcel(question: str) -> tuple[str, Any]:
    """Execute the LCEL chain if langchain_core is installed, otherwise run direct steps."""
    if (
        RunnableLambda is not None
        and RunnablePassthrough is not None
        and StrOutputParser is not None
    ):
        retrieval_branch = RunnablePassthrough.assign(
            docs=RunnableLambda(lambda x: _fake_retriever(x["question"]))
        ) | RunnableLambda(_inspect_retrieved_docs)

        answer_branch: Any = (
            RunnableLambda(
                lambda data: {
                    "question": data["question"],
                    "context": data["context"],
                }
            )
            | RunnableLambda(_mock_llm_answer)
            | StrOutputParser()
        )

        # Combine both branches without losing the diagnostic report
        def _invoke_chain(inputs: dict[str, str]) -> tuple[str, Any]:
            inspected = retrieval_branch.invoke(inputs)
            answer = answer_branch.invoke(inspected)
            return answer, inspected["report"]

        return _invoke_chain({"question": question})

    inspected = _inspect_retrieved_docs(
        {"question": question, "docs": _fake_retriever(question)}
    )
    answer = _mock_llm_answer(
        {"question": inspected["question"], "context": inspected["context"]}
    )
    return answer, inspected["report"]


def main() -> None:
    """Run the LCEL + RAGInspector example."""
    question = "Why inspect retrieved chunks before generation?"
    answer, report = run_with_lcel(question)

    print(format_console_report(report))
    print("\n--- Generated Answer ---")
    print(answer)


if __name__ == "__main__":
    main()
