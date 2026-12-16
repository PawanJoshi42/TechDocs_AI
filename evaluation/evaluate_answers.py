from app.services.chat_service import answer_question
from app.retrieval.vector_store import get_qdrant_client
from evaluation.evaluate_retrieval import load_dataset, check_evidence


def evaluate():
    for number, item in enumerate(load_dataset(), start=1):
        result = answer_question(
            query=item["question"],
            document_id=item["document_id"],
        )
        answer = result["answer"]

        print(f"\n--- Question {number} ---")
        print(f"Question: {item['question']}")
        print(f"Should be answerable: {item['answerable']}")
        print(f"Answer: {answer}")

        if item["answerable"]:
            found = check_evidence(
                [{"text": answer}], item["expected_evidence"]
            )["matched_evidence"]
            total = len(item["expected_evidence"])
            print(f"Evidence in answer: {len(found)}/{total} -> {found}")


if __name__ == "__main__":
    try:
        evaluate()
    finally:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()