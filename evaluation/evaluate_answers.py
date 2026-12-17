from app.services.chat_service import answer_question
from app.retrieval.vector_store import get_qdrant_client
from evaluation.evaluate_retrieval import load_dataset, normalize


def check_answer(answer, item):
    groups = item.get("answer_keywords") or [
        [evidence] for evidence in item["expected_evidence"]
    ]
    text = normalize(answer)

    matched = [
        group for group in groups
        if any(normalize(option) in text for option in group)
    ]
    return len(matched), len(groups)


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
        print(f"Sources returned: {len(result['sources'])}")

        if item["answerable"]:
            matched, total = check_answer(answer, item)
            print(f"Answer check: {matched}/{total}")


if __name__ == "__main__":
    try:
        evaluate()
    finally:
        get_qdrant_client().close()
        get_qdrant_client.cache_clear()