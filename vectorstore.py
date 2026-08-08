
import faiss
import pickle
import os
import numpy as np
from sentence_transformers import SentenceTransformer
from src.embedding_pipeline import EmbeddingPipeline


class FaissVectorStore:

    def __init__(self, persist_dir="faiss_store", model_name="all-MiniLM-L6-v2"):

        self.persist_dir = persist_dir
        self.model = SentenceTransformer(model_name)

        os.makedirs(persist_dir, exist_ok=True)

        self.index = None
        self.metadata = []

    def build_from_documents(self, documents):

        pipeline = EmbeddingPipeline()

        chunks = pipeline.chunk_documents(documents)
        embeddings = pipeline.embed_chunks(chunks)

        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatL2(dim)
        self.index.add(embeddings)

        self.metadata = [
        {
            "text": c.page_content,
            "source": c.metadata.get("source"),
            "page": c.metadata.get("page")
        }
        for c in chunks
        ]

        self.save()

        print("[INFO] FAISS index built")

    def save(self):

        faiss.write_index(self.index, f"{self.persist_dir}/faiss.index")

        with open(f"{self.persist_dir}/metadata.pkl", "wb") as f:
            pickle.dump(self.metadata, f)

    def load(self):

        self.index = faiss.read_index(f"{self.persist_dir}/faiss.index")

        with open(f"{self.persist_dir}/metadata.pkl", "rb") as f:
            self.metadata = pickle.load(f)

        print("[INFO] FAISS index loaded")

    def query(self, query, top_k=5):

        q_emb = self.model.encode([query])

        distances, indices = self.index.search(np.array(q_emb), top_k)

        results = []

        for idx in indices[0]:
            results.append({
                "metadata": self.metadata[idx]
            })
        return results