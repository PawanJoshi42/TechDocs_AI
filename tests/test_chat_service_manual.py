from app.services.chat_service import answer_question

query = "What technical skills are mentioned in Demo_CV.pdf?"


print("\n--- Asking TechDocs AI ---")
print("Question:", query)

try:
    result = answer_question(query)

    print("\n--- Generated Answer ---")
    print(result["answer"])

    print("\n--- Sources ---")

    for source in result["sources"]:
        print(
            f'{source["filename"]} '
            f'(Page {source["page_number"]})'
        )

except Exception as error:
    print("\nRAG Pipeline Error:", error)
    raise
