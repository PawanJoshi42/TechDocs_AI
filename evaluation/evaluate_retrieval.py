import json
from pathlib import Path
from app.retrieval.retriever import retrieve_relevant_chunks
from app.retrieval.vector_store import get_qdrant_client

DATASET_PATH = Path("evaluation/dataset.json")

def load_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

def normalize(text: str) -> str:
    for dash in ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014"]:
        text = text.replace(dash, "-")
    return text.lower()

def check_evidence(retrieved_chunks, expected_evidence):
    """
    Check whether expected evidence appears in retrieved chunks.
    """

    retrieved_text = normalize(" ".join(
    chunk["text"] for chunk in retrieved_chunks
    ))

    matched_evidence = [
        evidence
        for evidence in expected_evidence
        if normalize(evidence) in retrieved_text
    ]

    missing_evidence = [
        evidence
        for evidence in expected_evidence
        if normalize(evidence) not in retrieved_text
    ]

    if not expected_evidence:
        coverage = None
    else:
        coverage = len(matched_evidence) / len(expected_evidence)

    return {
        "matched_evidence": matched_evidence,
        "missing_evidence": missing_evidence,
        "evidence_coverage": (
            round(coverage, 4) if coverage is not None else None
        )
    }


def evaluate_retrieval():
    dataset = load_dataset()
    results = []

    print("\n========== RETRIEVAL EVALUATION ==========")

    for index, item in enumerate(dataset, start=1):
        question = item["question"]
        document_id = item["document_id"]
        expected_evidence = item["expected_evidence"]

        retrieved_chunks = retrieve_relevant_chunks(
            query=question,
            top_k=5,
            retrieval_limit=20,
            document_id=document_id
        )

        top_chunk = retrieved_chunks[0] if retrieved_chunks else None

        top_1_evidence = check_evidence(
        retrieved_chunks[:1],
        expected_evidence

        )

        top_2_evidence = check_evidence(
            retrieved_chunks[:2],
            expected_evidence
        )

        top_3_evidence = check_evidence(
            retrieved_chunks[:3],
            expected_evidence
        )

        evidence_result = {
            "top_1_coverage": top_1_evidence["evidence_coverage"],
            "top_2_coverage": top_2_evidence["evidence_coverage"],
            "top_3_coverage": top_3_evidence["evidence_coverage"]
        }

        result = {
            "question": question,
            "expected_answerable": item["answerable"],
            "retrieved_chunks": len(retrieved_chunks),
            "top_vector_score": (
                round(top_chunk["score"], 4)
                if top_chunk else None
            ),
            "top_rerank_score": (
                round(top_chunk["rerank_score"], 4)
                if top_chunk else None
            ),
            **evidence_result
        }

        results.append(result)

        print(f"\n--- Question {index} ---")
        print(f"Question: {question}")
        print(f"Expected answerable: {item['answerable']}")
        print(f"Retrieved chunks: {len(retrieved_chunks)}")
        print(f"Top-1 coverage: {evidence_result['top_1_coverage']}")
        print(f"Top-2 coverage: {evidence_result['top_2_coverage']}")
        print(f"Top-3 coverage: {evidence_result['top_3_coverage']}")

    return results


if __name__ == "__main__":
    try:
        evaluation_results = evaluate_retrieval()

        output_path = Path("evaluation/results/retrieval_results.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(evaluation_results, file, indent=4)

        print("\n========== EVALUATION COMPLETE ==========")
        print(f"Results saved to: {output_path}")

    finally:
        client = get_qdrant_client()
        client.close()
        get_qdrant_client.cache_clear()
