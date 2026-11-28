import glob
import os
import fitz  # PyMuPDF
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

PAPERS_DIR = "./papers"
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def load_pdfs_with_metadata(papers_dir: str) -> list[Document]:
    pdf_paths = sorted(glob.glob(os.path.join(papers_dir, "*.pdf")))
    if not pdf_paths:
        raise FileNotFoundError(
            f"No PDF files found in '{papers_dir}'. Run download_papers.py first."
        )

    raw_docs = []
    for path in pdf_paths:
        paper_id = os.path.splitext(os.path.basename(path))[0]
        doc = fitz.open(path)
        meta_title = (doc.metadata.get("title") or "").strip() or paper_id

        for page_idx, page in enumerate(doc):
            text = page.get_text("text").strip()
            if not text:
                continue
            raw_docs.append(
                Document(
                    page_content=text,
                    metadata={
                        "paper_id": paper_id,
                        "title": meta_title,
                        "page": page_idx + 1,
                        "source": os.path.basename(path),
                    },
                )
            )
        doc.close()
        print(f"[Loaded] {paper_id} ({len(raw_docs)} cumulative pages)")
    return raw_docs


def build_vector_store():
    raw_docs = load_pdfs_with_metadata(PAPERS_DIR)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1800,
        chunk_overlap=250,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    print(f"[Chunked] {len(raw_docs)} pages -> {len(chunks)} chunks")

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
        collection_name="research_papers",
    )
    print(f"[Indexed] Stored {vectorstore._collection.count()} chunks in '{CHROMA_DIR}'")


if __name__ == "__main__":
    build_vector_store()
