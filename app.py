
import hashlib
import streamlit as st

from ingestion.pdf_loader import extract_pdf_text_from_bytes
from ingestion.chunker import chunk_pages

from embeddings.embedder import Embedder
from retrieval.vector_store import VectorStore
from generation.llm_client import GeminiClient

from config import (
    APP_NAME,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title=APP_NAME,
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# LOAD SHARED MODELS
# --------------------------------------------------

@st.cache_resource
def load_embedder():
    """Load the embedding model once per Streamlit server."""
    return Embedder()


@st.cache_resource
def load_gemini():
    """Initialize Gemini once per Streamlit server."""
    return GeminiClient()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

def initialize_session():
    defaults = {
        "active_document_id": None,
        "document_name": None,
        "vector_store": None,
        "chat_history": [],
        "document_pages": 0,
        "document_chunks": 0,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session()


def reset_document_context():
    """Remove all data belonging to the previous document."""

    st.session_state.active_document_id = None
    st.session_state.document_name = None
    st.session_state.vector_store = None
    st.session_state.chat_history = []
    st.session_state.document_pages = 0
    st.session_state.document_chunks = 0


# --------------------------------------------------
# DOCUMENT INDEXING - FR-10
# --------------------------------------------------

def index_document(pdf_bytes, file_name):

    # Extract PDF text
    pages = extract_pdf_text_from_bytes(pdf_bytes)

    if not pages:
        raise ValueError("The PDF contains no readable pages.")

    # Reject image-only or otherwise textless PDFs
    if not any(page["text"].strip() for page in pages):
        raise ValueError(
            "No readable text found. OCR support is not implemented."
        )

    # Create overlapping chunks
    chunks = chunk_pages(
        pages,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    if not chunks:
        raise ValueError("No text chunks could be generated.")

    # Generate document embeddings
    embedder = load_embedder()
    embeddings = embedder.embed_chunks(chunks)

    # Create a completely new vector store
    new_vector_store = VectorStore(
        embedding_dimension=embedder.embedding_dimension
    )

    new_vector_store.add_embeddings(
        embeddings=embeddings,
        chunks=chunks
    )

    # Return the newly created document context
    return {
        "vector_store": new_vector_store,
        "pages": len(pages),
        "chunks": len(chunks),
        "name": file_name,
    }


# --------------------------------------------------
# QUESTION ANSWERING
# --------------------------------------------------

def answer_question(question):

    embedder = load_embedder()

    vector_store = st.session_state.vector_store

    # Embed the question
    query_embedding = embedder.embed_query(question)

    # Retrieve relevant chunks from active PDF only
    retrieved_chunks = vector_store.search(
        query_embedding=query_embedding,
        top_k=5
    )

    if not retrieved_chunks:
        return "No relevant information was found.", []

    # Generate answer using existing Gemini implementation
    gemini = load_gemini()

    answer = gemini.generate_answer(
        question=question,
        retrieved_chunks=retrieved_chunks
    )

    # Collect unique source pages
    source_pages = []

    for chunk in retrieved_chunks:
        page = chunk.get("page_number")

        if page is not None and page not in source_pages:
            source_pages.append(page)

    return answer, source_pages


# --------------------------------------------------
# USER INTERFACE - FR-11
# --------------------------------------------------

st.title("📄 RAG PDF Chatbot")

st.caption(
    "Upload a PDF, ask questions, and receive "
    "answers grounded in its content."
)

st.divider()

# Sidebar: PDF upload
with st.sidebar:

    st.header("Document")

    uploaded_file = st.file_uploader(
        "Upload your PDF",
        type=["pdf"],
        accept_multiple_files=False,
        help="Drag and drop a PDF here or browse your files."
    )

    if uploaded_file is not None:

        pdf_bytes = uploaded_file.getvalue()

        # Identify the actual file contents, not just its name
        document_id = hashlib.sha256(pdf_bytes).hexdigest()

        # Process only when the uploaded document changes
        if document_id != st.session_state.active_document_id:

            # Immediately remove the previous document context
            reset_document_context()

            try:
                with st.spinner(
                    "Processing and indexing your PDF..."
                ):

                    result = index_document(
                        pdf_bytes,
                        uploaded_file.name
                    )

                    # Commit the new document context
                    st.session_state.vector_store = (
                        result["vector_store"]
                    )

                    st.session_state.document_name = (
                        result["name"]
                    )

                    st.session_state.document_pages = (
                        result["pages"]
                    )

                    st.session_state.document_chunks = (
                        result["chunks"]
                    )

                    st.session_state.active_document_id = (
                        document_id
                    )

                st.success("PDF indexed successfully!")

            except Exception as error:

                reset_document_context()

                st.error(
                    f"Document processing failed: {error}"
                )

    # Display active document information
    if st.session_state.active_document_id:

        st.divider()

        st.subheader("Active document")

        st.write(
            f"**{st.session_state.document_name}**"
        )

        st.caption(
            f"Pages: {st.session_state.document_pages}"
        )

        st.caption(
            f"Chunks: {st.session_state.document_chunks}"
        )

        st.success("Ready for questions")

    else:

        st.info("Upload a PDF to get started.")


# --------------------------------------------------
# MAIN CHAT INTERFACE
# --------------------------------------------------

if st.session_state.active_document_id is None:

    st.info(
        "Please upload a PDF using the sidebar "
        "before asking questions."
    )

else:

    st.subheader(
        f"Chat with {st.session_state.document_name}"
    )

    # Display previous messages in this document's context
    for message in st.session_state.chat_history:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if message.get("sources"):

                st.caption(
                    "Source pages: "
                    + ", ".join(
                        str(page)
                        for page in message["sources"]
                    )
                )

    # User question input
    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        # Display user message
        st.session_state.chat_history.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        # Generate and display answer
        with st.chat_message("assistant"):

            try:

                with st.spinner("Finding relevant information..."):

                    answer, source_pages = answer_question(
                        question
                    )

                st.markdown(answer)

                if source_pages:

                    st.caption(
                        "Source pages: "
                        + ", ".join(
                            str(page)
                            for page in source_pages
                        )
                    )

                # Save assistant response
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": source_pages
                })

            except Exception as error:

                error_message = (
                    f"Unable to generate an answer: {error}"
                )

                st.error(error_message)

                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
