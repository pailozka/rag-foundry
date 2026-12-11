"""Optional RAGAS continuous metrics evaluation guarded behind the [ragas] extra."""

from __future__ import annotations

from typing import Any

from rag_foundry_core.config import Settings

from rag_foundry_eval.runner import EvalRecord


def run_ragas(records: list[EvalRecord], settings: Settings) -> Any:
    """Evaluate records using RAGAS metrics if the optional ``[ragas]`` extra is installed."""
    try:
        from langchain_openai import ChatOpenAI, OpenAIEmbeddings
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            Faithfulness,
            LLMContextPrecisionWithoutReference,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except ImportError as exc:
        raise RuntimeError(
            "RAGAS evaluation requires the optional extra: "
            "pip install 'rag-foundry-eval[ragas]'"
        ) from exc

    samples: list[dict[str, Any]] = []
    for rec in records:
        sample: dict[str, Any] = {
            "user_input": rec.query,
            "retrieved_contexts": rec.contexts,
            "response": rec.answer,
        }
        if rec.reference:
            sample["reference"] = rec.reference
        samples.append(sample)

    dataset = EvaluationDataset.from_list(samples)
    llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            timeout=settings.llm_timeout_seconds,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
        )
    )

    metrics = [Faithfulness(), ResponseRelevancy(), LLMContextPrecisionWithoutReference()]
    if any(r.reference for r in records):
        metrics.append(LLMContextRecall())

    return evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)
