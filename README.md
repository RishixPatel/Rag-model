# PDF Question Answering System (RAG)

A simple PDF-based Question Answering application built using Retrieval-Augmented Generation (RAG). Upload a PDF and ask questions about its content using natural language.

# chatGPT link

https://chatgpt.com/share/6b0d20e7-b83c-83ee-9f6a-53012b23dad5

## Features

- Upload and process PDF documents.
- Extract text and divide it into smaller chunks.
- Generate text embeddings using Sentence Transformers.
- Store and retrieve relevant chunks using FAISS.
- Generate answers using Google's FLAN-T5 model.
- Display source page numbers for retrieved information.
- Answer questions based only on the uploaded document.

## Tech Stack

- **Python** – Core programming language
- **Streamlit** – User interface
- **PyPDF** – PDF text extraction
- **Sentence Transformers** – Text embeddings
- **FAISS** – Vector similarity search
- **Hugging Face Transformers** – Language model
- **FLAN-T5 Small** – Answer generation
- **PyTorch** – Deep learning framework

## Project Structure

```text
qa/
│
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/RishixPatel/Rag-model.git
cd Rag-model
```

2. Create a virtual environment:

```bash
python -m venv venv
```

3. Activate the environment:

Windows:
```bash
venv\Scripts\activate
```

4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Run the application:

```bash
streamlit run app.py
```

## How It Works

1. Upload a PDF document.
2. Extract and split its text into chunks.
3. Convert chunks into embeddings.
4. Store embeddings in a FAISS index.
5. Convert the user's question into an embedding.
6. Retrieve the three most relevant chunks.
7. Pass the retrieved context and question to FLAN-T5.
8. Display the generated answer and source pages.

## Model Information

- Embedding Model: `all-MiniLM-L6-v2`
- Language Model: `google/flan-t5-small`

## Screenshots

available in the screenshot folder
