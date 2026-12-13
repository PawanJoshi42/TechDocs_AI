import json
from pathlib import Path

DATASET_PATH = Path("evaluation/dataset.json")

def load_evaluation_dataset():
    with open(DATASET_PATH, "r", encoding="utf-8") as file:
        dataset = json.load(file)

    return dataset


if __name__ == "__main__":
    dataset = load_evaluation_dataset()

    print("\n--- Evaluation Dataset ---")
    print(f"Total questions: {len(dataset)}")

    answerable = sum(
        1 for item in dataset if item["answerable"]
    )

    unanswerable = len(dataset) - answerable

    print(f"Answerable questions: {answerable}")
    print(f"Unanswerable questions: {unanswerable}")

    print("\nDataset loaded successfully.")
