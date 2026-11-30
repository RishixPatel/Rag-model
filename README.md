# PDF Question Answering System (RAG)

A PDF-based Question Answering application built using **Retrieval-Augmented Generation (RAG)**. Upload a PDF document and ask questions about its content using natural language. The application retrieves relevant information using vector similarity search and generates context-based answers using FLAN-T5.

## ChatGPT Project Discussion

https://chatgpt.com/share/6b0d20e7-b83c-83ee-9f6a-53012b23dad5

## Features

- Upload and process PDF documents.
- Extract text and divide it into smaller chunks.
- Generate text embeddings using Sentence Transformers.
- Store extracted PDF content and chunks in MongoDB.
- Generate and search vector embeddings using FAISS.
- Retrieve the top 3 most relevant text chunks.
- Generate answers using Google's FLAN-T5 Small model.
- Display source page numbers for retrieved information.
- Generate answers based only on the uploaded document.
- Provide a fallback response when relevant information is unavailable.

## Tech Stack

- **Python** – Core programming language
- **Streamlit** – User interface
- **PyPDF** – PDF text extraction
- **Sentence Transformers** – Text embeddings
- **FAISS** – Vector similarity search
- **MongoDB** – Document and chunk storage
- **PyMongo** – MongoDB connectivity
- **Hugging Face Transformers** – Language model integration
- **FLAN-T5 Small** – Answer generation
- **PyTorch** – Deep learning framework

## Project Structure

```text
qa/
│
├── app.py
├── requirements.txt
├── .gitignore
├── .env
│
└── database/
    ├── __init__.py
    └── mongodb.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/RishixPatel/Rag-model.git
cd Rag-model
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate the environment:

**Windows:**
```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MongoDB

Make sure MongoDB Server is installed and running locally.

Create a `.env` file in the project root directory:

```env
MONGODB_URI=mongodb://localhost:27017/
MONGODB_DATABASE=resume_rag
```

The application uses the `files` collection inside the `resume_rag` database to store uploaded PDF information.

**Note:** Do not upload your `.env` file or database credentials to GitHub.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local URL provided by Streamlit in your browser.

## How It Works

1. **PDF Upload:** The user uploads a PDF document through the Streamlit interface.
2. **Text Extraction:** PyPDF extracts text from each page while preserving page numbers.
3. **Text Chunking:** Extracted text is divided into chunks of 800 characters with an overlap of 80 characters.
4. **MongoDB Storage:** The filename, complete extracted text, chunks, resume ID and upload timestamp are stored in MongoDB.
5. **Embedding Generation:** Sentence Transformers converts each text chunk into a numerical vector using `all-MiniLM-L6-v2`.
6. **FAISS Indexing:** The generated embeddings are normalized and stored in a FAISS `IndexFlatIP` index.
7. **Question Processing:** The user's question is converted into an embedding using the same embedding model.
8. **Similarity Search:** FAISS retrieves the three most relevant chunks based on vector similarity.
9. **Answer Generation:** Retrieved context and the user's question are passed to FLAN-T5 Small.
10. **Response Display:** The generated answer and corresponding source page numbers are displayed in Streamlit.

## Database Structure

**Database:** `resume_rag`

**Collection:** `files`

Each uploaded PDF is stored with the following fields:

| Field | Description |
|---|---|
| `resume_id` | Unique identifier for the uploaded document |
| `filename` | Original PDF filename |
| `full_text` | Complete extracted PDF text |
| `chunks` | Extracted text chunks with page numbers |
| `uploaded_at` | Document upload timestamp |

## Model Information

| Component | Model |
|---|---|
| Embedding Model | `all-MiniLM-L6-v2` |
| Language Model | `google/flan-t5-small` |
| Vector Index | FAISS `IndexFlatIP` |

