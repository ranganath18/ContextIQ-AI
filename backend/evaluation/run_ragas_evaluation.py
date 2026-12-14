
import argparse
import asyncio
import hashlib
import json
import math
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    Faithfulness,
)

from app.config import GROQ_API_KEY, GROQ_MODEL, EMBEDDING_MODEL_NAME

from app.services.retrieval_service import (
    DEFAULT_TOP_K,
    DEFAULT_SIMILARITY_THRESHOLD,
    retrieve_relevant_chunks,
)

from app.services.rag_response_service import (
    RAG_SYSTEM_PROMPT,
    generate_rag_response,
)

from evaluation.ragas_adapters import (
    GroqRagasLLM,
    SentenceTransformerRagasEmbedding,
)


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "evaluation_dataset.json"
RESULTS_DIR = BASE_DIR / "results"

METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
)


def is_daily_token_quota_error(exc):
    message = str(exc).lower()

    return (
        "tokens per day" in message
        or (
            "tpd" in message
            and ("rate limit" in message or "quota" in message)
        )
    )


def is_valid_score(score):
    return (
        isinstance(score, (int, float))
        and not isinstance(score, bool)
        and math.isfinite(score)
        and 0 <= score <= 1
    )


def load_dataset():
    with DATASET_PATH.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset.get("cases"), list):
        raise ValueError("Dataset must contain a cases list.")

    required_fields = {
        "id",
        "type",
        "question",
        "reference_answer",
        "expected_evidence",
    }

    seen_ids = set()

    for case in dataset["cases"]:
        missing = required_fields - case.keys()

        if missing:
            raise ValueError(
                f"{case.get('id', 'Unknown case')}: "
                f"missing fields {sorted(missing)}"
            )

        if case["id"] in seen_ids:
            raise ValueError(f"Duplicate case ID: {case['id']}")

        seen_ids.add(case["id"])

        if not isinstance(case["question"], str) or not case["question"].strip():
            raise ValueError(f"{case['id']}: question is empty or invalid.")

        if (
            not isinstance(case["reference_answer"], str)
            or not case["reference_answer"].strip()
        ):
            raise ValueError(
                f"{case['id']}: reference answer is empty or invalid."
            )

        if not isinstance(case["expected_evidence"], list):
            raise ValueError(
                f"{case['id']}: expected_evidence must be a list."
            )

    return dataset


def build_metrics():
    llm = GroqRagasLLM(
        api_key=GROQ_API_KEY,
        model=GROQ_MODEL,
    )

    embeddings = SentenceTransformerRagasEmbedding(
        model_name=EMBEDDING_MODEL_NAME,
    )

    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(
            llm=llm,
            embeddings=embeddings,
        ),
        "context_precision": ContextPrecision(llm=llm),
    }


def build_config(dataset):
    prompt_hash = hashlib.sha256(
        RAG_SYSTEM_PROMPT.encode("utf-8")
    ).hexdigest()

    return {
        "dataset_version": dataset["dataset_version"],
        "prompt_sha256": prompt_hash,
        "groq_model": GROQ_MODEL,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "chunk_size": 800,
        "chunk_overlap": 120,
        "top_k": DEFAULT_TOP_K,
        "similarity_threshold": DEFAULT_SIMILARITY_THRESHOLD,
        "package_versions": {
            "ragas": version("ragas"),
            "groq": version("groq"),
            "sentence-transformers": version("sentence-transformers"),
            "instructor": version("instructor"),
        },
    }


async def evaluate_case(case, metrics):
    question = case["question"]

    result = {
        "case_id": case["id"],
        "case_type": case["type"],
        "question": question,
        "reference_answer": case["reference_answer"],
        "expected_evidence": case["expected_evidence"],
        "answer": None,
        "retrieval_status": None,
        "retrieved_contexts": [],
        "retrieved_sources": [],
        "scores": {},
        "errors": {},
        "not_applicable": {},
        "quota_exhausted": False,
    }

    try:
        retrieval_result = retrieve_relevant_chunks(
            question=question,
            top_k=DEFAULT_TOP_K,
            similarity_threshold=DEFAULT_SIMILARITY_THRESHOLD,
        )

        result["retrieval_status"] = retrieval_result.get("status")

        chunks = retrieval_result.get("results", [])
        contexts = [chunk["text"] for chunk in chunks]

        result["retrieved_contexts"] = contexts

        result["retrieved_sources"] = [
            {
                "filename": chunk.get("filename"),
                "document_id": chunk.get("document_id"),
                "chunk_id": chunk.get("chunk_id"),
                "chunk_index": chunk.get("chunk_index"),
                "page_number": chunk.get("page_number"),
                "score": chunk.get("score"),
            }
            for chunk in chunks
        ]

        rag_result = generate_rag_response(
            question=question,
            retrieval_result=retrieval_result,
        )

        answer = rag_result["answer"]

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("RAG pipeline returned an empty answer.")

        result["answer"] = answer

    except Exception as exc:
        result["errors"]["rag_pipeline"] = str(exc)
        result["quota_exhausted"] = is_daily_token_quota_error(exc)
        return result

    metric_inputs = {
        "faithfulness": {
            "user_input": question,
            "response": answer,
            "retrieved_contexts": contexts,
        },
        "answer_relevancy": {
            "user_input": question,
            "response": answer,
        },
        "context_precision": {
            "user_input": question,
            "reference": case["reference_answer"],
            "retrieved_contexts": contexts,
        },
    }

    for metric_name, metric in metrics.items():

        if not contexts and metric_name in (
            "faithfulness",
            "context_precision",
        ):
            result["scores"][metric_name] = None

            result["not_applicable"][metric_name] = (
                "No retrieved contexts available for evaluation."
            )

            continue

        for attempt in range(3):
            try:
                score = await metric.ascore(
                    **metric_inputs[metric_name]
                )

                numeric_score = float(score)

                result["scores"][metric_name] = (
                    numeric_score
                    if math.isfinite(numeric_score)
                    else None
                )

                if result["scores"][metric_name] is None:
                    result["errors"][metric_name] = (
                        "Metric returned a non-finite score."
                    )

                break

            except Exception as exc:

                if is_daily_token_quota_error(exc):
                    result["scores"][metric_name] = None
                    result["errors"][metric_name] = str(exc)
                    result["quota_exhausted"] = True

                    print(
                        f"  {metric_name}: Groq daily token quota "
                        "exhausted. Stopping metric evaluation."
                    )

                    break

                is_rate_limit = (
                    getattr(exc, "status_code", None) == 429
                    or "rate_limit_exceeded" in str(exc).lower()
                    or "error code: 429" in str(exc).lower()
                )

                if is_rate_limit and attempt < 2:
                    delay = 4 * (2 ** attempt)

                    print(
                        f"  {metric_name}: rate limited. "
                        f"Retrying in {delay} seconds "
                        f"(attempt {attempt + 2}/3)."
                    )

                    await asyncio.sleep(delay)
                    continue

                result["scores"][metric_name] = None
                result["errors"][metric_name] = str(exc)

                break

        if result["quota_exhausted"]:
            break

    return result


async def evaluate_saved_metric(case, result, metric_name, metric):
    """Evaluate one missing metric using previously saved case data."""

    metric_inputs = {
        "faithfulness": {
            "user_input": case["question"],
            "response": result["answer"],
            "retrieved_contexts": result["retrieved_contexts"],
        },
        "answer_relevancy": {
            "user_input": case["question"],
            "response": result["answer"],
        },
        "context_precision": {
            "user_input": case["question"],
            "reference": case["reference_answer"],
            "retrieved_contexts": result["retrieved_contexts"],
        },
    }

    if metric_name not in metric_inputs:
        raise ValueError(f"Unsupported metric: {metric_name}")

    for attempt in range(3):
        try:
            score = await metric.ascore(**metric_inputs[metric_name])
            numeric_score = float(score)

            result["scores"][metric_name] = (
                numeric_score if math.isfinite(numeric_score) else None
            )

            if result["scores"][metric_name] is not None:
                result.get("errors", {}).pop(metric_name, None)
            else:
                result.setdefault("errors", {})[metric_name] = (
                    "Metric returned a non-finite score."
                )

            result["quota_exhausted"] = False

            print(f"  {metric_name}: {result['scores'][metric_name]}")

            return result

        except Exception as exc:
            if is_daily_token_quota_error(exc):
                result["scores"][metric_name] = None
                result.setdefault("errors", {})[metric_name] = str(exc)
                result["quota_exhausted"] = True

                print(f"  {metric_name}: Groq daily token quota exhausted.")

                return result

            is_rate_limit = (
                getattr(exc, "status_code", None) == 429
                or "rate_limit_exceeded" in str(exc).lower()
                or "error code: 429" in str(exc).lower()
            )

            if is_rate_limit and attempt < 2:
                delay = 4 * (2 ** attempt)

                print(
                    f"  {metric_name}: rate limited. "
                    f"Retrying in {delay}s."
                )

                await asyncio.sleep(delay)
                continue

            result["scores"][metric_name] = None
            result.setdefault("errors", {})[metric_name] = str(exc)

            return result

    return result


def validate_saved_results(previous_output, cases, current_config):
    """Validate saved results before any evaluation API calls."""

    if not isinstance(previous_output, dict):
        raise ValueError("Saved evaluation file must contain a JSON object.")

    if previous_output.get("config") != current_config:
        raise ValueError(
            "Saved evaluation configuration does not match "
            "the current configuration."
        )

    if previous_output.get("requested_cases") != len(cases):
        raise ValueError(
            "Saved evaluation case count does not match "
            "the current dataset selection."
        )

    saved_records = previous_output.get("results")

    if not isinstance(saved_records, list):
        raise ValueError("Saved evaluation results must be a list.")

    if previous_output.get("total_cases") != len(saved_records):
        raise ValueError(
            "Saved total_cases does not match the number of result records."
        )

    previous_results = {}

    allowed_metrics = set(METRIC_NAMES)
    allowed_case_ids = {case["id"] for case in cases}

    for saved_result in saved_records:

        if not isinstance(saved_result, dict):
            raise ValueError("Invalid saved evaluation record.")

        case_id = saved_result.get("case_id")

        if not isinstance(case_id, str) or not case_id:
            raise ValueError(
                "Saved evaluation record has an invalid case ID."
            )

        if case_id in previous_results:
            raise ValueError(f"Duplicate saved case ID: {case_id}")

        if case_id not in allowed_case_ids:
            raise ValueError(f"Unknown saved case ID: {case_id}")

        source_case = next(
            case for case in cases if case["id"] == case_id
        )

        if (
            saved_result.get("question") != source_case["question"]
            or saved_result.get("reference_answer")
            != source_case["reference_answer"]
            or saved_result.get("case_type") != source_case["type"]
            or saved_result.get("expected_evidence")
            != source_case["expected_evidence"]
        ):
            raise ValueError(
                f"Saved case data does not match dataset: {case_id}"
            )

        answer = saved_result.get("answer")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(
                f"Missing or invalid saved answer: {case_id}"
            )

        contexts = saved_result.get("retrieved_contexts")

        if (
            not isinstance(contexts, list)
            or not all(isinstance(context, str) for context in contexts)
        ):
            raise ValueError(
                f"Invalid retrieved contexts for saved case: {case_id}"
            )

        if not isinstance(saved_result.get("retrieved_sources"), list):
            raise ValueError(
                f"Invalid retrieved sources for saved case: {case_id}"
            )

        scores = saved_result.get("scores")

        if not isinstance(scores, dict):
            raise ValueError(
                f"Invalid scores dictionary: {case_id}"
            )

        if not set(scores).issubset(allowed_metrics):
            raise ValueError(
                f"Unknown metric found in scores: {case_id}"
            )

        for metric_name, score in scores.items():
            if score is not None and not is_valid_score(score):
                raise ValueError(
                    f"Invalid {metric_name} score for {case_id}"
                )

        for field in ("errors", "not_applicable"):
            if not isinstance(saved_result.get(field), dict):
                raise ValueError(
                    f"Invalid {field} field for saved case: {case_id}"
                )

        if not set(saved_result["not_applicable"]).issubset(allowed_metrics):
            raise ValueError(
                f"Unknown not_applicable metric for {case_id}"
            )

        if not isinstance(saved_result.get("quota_exhausted"), bool):
            raise ValueError(
                f"Invalid quota_exhausted field for saved case: {case_id}"
            )

        previous_results[case_id] = saved_result

    return previous_results


def calculate_aggregates(results):
    aggregates = {}

    for name in METRIC_NAMES:
        values = [
            result["scores"].get(name)
            for result in results
            if is_valid_score(result["scores"].get(name))
        ]

        aggregates[name] = {
            "mean": sum(values) / len(values) if values else None,
            "successful_cases": len(values),
            "total_cases": len(results),
        }

    return aggregates


async def main(limit=None, resume=None):

    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY is not configured.")

    dataset = load_dataset()
    cases = dataset["cases"]
    current_config = build_config(dataset)

    if resume and limit is not None:
        raise ValueError("--resume cannot be combined with --limit.")

    if limit is not None:
        if limit < 1:
            raise ValueError("--limit must be at least 1.")

        cases = cases[:limit]

    previous_results = {}

    if resume:
        resume_path = Path(resume)

        if not resume_path.is_file():
            raise FileNotFoundError(
                f"Resume result file not found: {resume_path}"
            )

        with resume_path.open("r", encoding="utf-8") as file:
            previous_output = json.load(file)

        previous_results = validate_saved_results(
            previous_output,
            cases,
            current_config,
        )

        print(
            f"Loaded {len(previous_results)} previously saved cases."
        )

    requested_cases = len(cases)

    print(f"Dataset version: {dataset['dataset_version']}")
    print(f"Cases to evaluate: {requested_cases}")

    metrics = build_metrics()

    results = []
    quota_exhausted = False

    for index, case in enumerate(cases, start=1):

        case_id = case["id"]

        print(
            f"[{index}/{requested_cases}] Processing {case_id}"
        )

        if case_id in previous_results:

            case_result = previous_results[case_id]

            print("  Reusing saved answer and retrieval results.")

            case_result.setdefault("scores", {})
            case_result.setdefault("errors", {})
            case_result.setdefault("not_applicable", {})

            missing_metrics = [
                name
                for name in metrics
                if case_result["scores"].get(name) is None
                and name not in case_result["not_applicable"]
            ]

            if missing_metrics:

                case_result["quota_exhausted"] = False

                for metric_name in missing_metrics:

                    print(
                        f"  Retrying missing metric: {metric_name}"
                    )

                    case_result = await evaluate_saved_metric(
                        case,
                        case_result,
                        metric_name,
                        metrics[metric_name],
                    )

                    if case_result["quota_exhausted"]:
                        break

        else:

            print("  Running new case evaluation.")

            case_result = await evaluate_case(case, metrics)

        results.append(case_result)

        print(f"  Scores: {case_result['scores']}")

        if case_result["errors"]:
            print(f"  Errors: {case_result['errors']}")

        if case_result["not_applicable"]:
            print(
                f"  Not applicable: "
                f"{case_result['not_applicable']}"
            )

        if case_result["quota_exhausted"]:

            quota_exhausted = True

            print(
                "\nGroq daily token quota exhausted. "
                "Stopping further cases."
            )

            break

    all_cases_processed = (
        len(results) == requested_cases
        and [result["case_id"] for result in results]
        == [case["id"] for case in cases]
    )

    all_metrics_complete = all(
        is_valid_score(result.get("scores", {}).get(name))
        or name in result.get("not_applicable", {})
        for result in results
        for name in METRIC_NAMES
    )

    if quota_exhausted:
        evaluation_status = "stopped_daily_token_quota"

    elif all_cases_processed and all_metrics_complete:
        evaluation_status = "completed"

    else:
        evaluation_status = "incomplete"

    output = {
        "project": dataset.get("project"),
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_status": evaluation_status,
        "quota_exhausted": quota_exhausted,
        "requested_cases": requested_cases,
        "total_cases": len(results),
        "config": current_config,
        "aggregates": calculate_aggregates(results),
        "results": results,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    output_path = (
        RESULTS_DIR / f"ragas_evaluation_{timestamp}.json"
    )

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("\nEvaluation saved.")
    print(f"Status: {evaluation_status}")
    print(
        f"Cases evaluated: {len(results)}/{requested_cases}"
    )
    print(f"Results saved: {output_path}")
    print(f"Aggregate scores: {output['aggregates']}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run ContextIQ AI RAG evaluation."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N dataset cases.",
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from a previous evaluation JSON result file.",
    )

    args = parser.parse_args()

    asyncio.run(
        main(
            limit=args.limit,
            resume=args.resume,
        )
    )
