import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/api/v1"
ALL_DOCUMENTS = "All documents"

st.set_page_config(page_title="TechDocs AI", page_icon="📄")
st.title("📄 TechDocs AI")

# Session state survives reruns; normal variables do not.
if "messages" not in st.session_state:
    st.session_state.messages = []


def upload_pdf(file):
    response = requests.post(
        f"{API_URL}/documents/upload",
        files={"file": (file.name, file.getvalue(), "application/pdf")},
        timeout=300,
    )
    response.raise_for_status()
    return response.json()["document"]


def fetch_documents():
    response = requests.get(f"{API_URL}/documents", timeout=30)
    response.raise_for_status()
    return response.json()["documents"]

def delete_document(document_id):
    response = requests.delete(f"{API_URL}/documents/{document_id}", timeout=30)
    response.raise_for_status()

def ask_question(question, document_id):
    payload = {"question": question}
    if document_id:
        payload["document_id"] = document_id

    response = requests.post(f"{API_URL}/chat", json=payload, timeout=120)
    response.raise_for_status()
    return response.json()


def show_sources(sources):
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            st.markdown(f"**{source['filename']}**, page {source['page_number']}")
            st.caption(source["preview"] + "...")


# ---------- Sidebar: upload and choose a document ----------
with st.sidebar:
    st.header("Documents")

    pdf = st.file_uploader("Upload a PDF", type=["pdf"])

    if pdf and st.button("Process PDF"):
        with st.spinner("Reading and indexing the PDF..."):
            try:
                document = upload_pdf(pdf)
                if document.get("already_exists"):
                    st.info("This PDF is already stored. Nothing was added.")
                else:
                    st.success(f"Stored {document['total_chunks']} chunks.")
            except requests.RequestException as error:
                st.error(f"Upload failed: {error}")

    try:
        stored = fetch_documents()
    except requests.RequestException as error:
        stored = []
        st.error(f"Could not load documents: {error}")

    # Label -> document_id. The short id keeps duplicate names apart.
    options = {
        f"{doc['filename']} ({doc['document_id'][:6]})": doc["document_id"]
        for doc in stored
    }

    choice = st.selectbox("Ask about", [ALL_DOCUMENTS] + list(options))
    selected_id = options.get(choice)  # None = all documents

    if selected_id:
        confirm = st.checkbox("Confirm delete")
        if st.button("Delete document", disabled=not confirm):
            try:
                delete_document(selected_id)
                st.rerun()
            except requests.RequestException as error:
                st.error(f"Delete failed: {error}")

    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------- Chat history ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        show_sources(message.get("sources", []))

# ---------- New question ----------
if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = ask_question(question, selected_id)
                answer, sources = result["answer"], result["sources"]
            except requests.RequestException as error:
                answer, sources = f"Could not reach the API: {error}", []

        st.write(answer)
        show_sources(sources)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )