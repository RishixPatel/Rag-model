
import streamlit as st
import faiss
import io
import uuid
from datetime import datetime, timezone

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from transformers import pipeline

from database.mongodb import files_collection


# loading of embedding model and llm for response
@st.cache_resource(show_spinner=False)
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner=False)
def load_llm():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-small"
    )


# storing the chunks in the chunks list
def chunk_text(text, chunk_size=800, overlap=80):
    chunks = []
    start = 0

    # iterating the whole file and divide the file into chunks of size 800
    while start < len(text):
        chunk = text[start:start + chunk_size].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# opening the pdf and storing page number along with chunks
def process_pdf(pdf_bytes, filename):
    pdf = PdfReader(io.BytesIO(pdf_bytes))
    all_chunks = []
    full_text_pages = []

    for page_number, page in enumerate(pdf.pages, start=1):
        page_text = page.extract_text() or ""

        full_text_pages.append(page_text)

        for chunk in chunk_text(page_text):
            all_chunks.append({
                "page": page_number,
                "text": chunk
            })

    if not all_chunks:
        return [], None

    # storing extracted PDF information in MongoDB
    resume_document = {
        "resume_id": str(uuid.uuid4()),
        "filename": filename,
        "full_text": "\n".join(full_text_pages),
        "chunks": all_chunks,
        "uploaded_at": datetime.now(timezone.utc)
    }

    files_collection.insert_one(resume_document)

    # loading the embedding model and storing vectors in faiss
    model = load_embedding_model()

    texts = [chunk["text"] for chunk in all_chunks]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype("float32"))

    return all_chunks, index


# vectorizing the question and retrieving top 3 chunks
def answer_question(question, all_chunks, index):
    model = load_embedding_model()

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    k = min(3, index.ntotal)

    scores, indices = index.search(
        question_embedding.astype("float32"), k
    )

    retrieved_chunks = []

    for score, i in zip(scores[0], indices[0]):
        if i >= 0 and score >= 0.30:
            retrieved_chunks.append(all_chunks[i])

    if not retrieved_chunks:
        return (
            "This information is not mentioned in the uploaded file.",
            []
        )

    context = "\n\n".join(
        chunk["text"] for chunk in retrieved_chunks
    )

    # prompt for llm
    prompt = f"""
    You are a Resume Question Answering Assistant.

    Answer the question using ONLY the context below.

    Rules:
    1. Use only information explicitly mentioned in the context.
    2. Do not invent skills, projects, education or experience.
    3. Do not use external knowledge.
    4. Do not make assumptions.
    5. If the answer is unavailable, respond exactly:
    This information is not mentioned in the uploaded file.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    llm = load_llm()

    response = llm(
        prompt,
        max_new_tokens=150,
        do_sample=False
    )

    answer = response[0]["generated_text"].strip()

    return answer, retrieved_chunks


# frontend part which user will see
st.title("PDF Question Answering Platform")

uploaded_file = st.file_uploader(
    "Upload a PDF",
    type=["pdf"]
)


if "chunks" not in st.session_state:
    st.session_state.chunks = None
    st.session_state.index = None


if uploaded_file:

    pdf_bytes = uploaded_file.getvalue()

    if st.button("Process PDF"):

        try:
            chunks, index = process_pdf(
                pdf_bytes,
                uploaded_file.name
            )

            if index is None:
                st.error("No readable text found in PDF.")

            else:
                st.session_state.chunks = chunks
                st.session_state.index = index

                st.success("PDF processed successfully!")

                st.write("Total chunks:", len(chunks))

        except Exception as e:
            st.error(f"PDF processing failed: {e}")


    if st.session_state.index is not None:

        question = st.text_input("Ask a question about your PDF")

        if st.button("Get Answer") and question.strip():

            answer, sources = answer_question(
                question,
                st.session_state.chunks,
                st.session_state.index
            )

            st.subheader("Answer")
            st.write(answer)

            pages = sorted(set(c["page"] for c in sources))

            st.subheader("Source Pages")

            st.write(
                ", ".join(map(str, pages))
                if pages else "No relevant sources found."
            )
