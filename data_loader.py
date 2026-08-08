from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader


def load_all_documents(folder_path: str) -> List[Any]:

    data_path = Path(folder_path)

    if not data_path.exists():
        print(f"[ERROR] Path does not exist: {data_path}")
        return []

    print(f"[INFO] Loading documents from {data_path.resolve()}")

    documents = []

    pdf_files = list(data_path.glob("**/*.pdf"))
    print(f"[INFO] Found {len(pdf_files)} PDF files")

    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()
            documents.extend(docs)
        except Exception as e:
            print(f"[ERROR] Failed to load {pdf_file}: {e}")
    print(len(documents))
    return documents
