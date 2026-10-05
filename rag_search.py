import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from src.vectorstore import FaissVectorStore
from src.data_loader import load_all_documents


class RAGSearch:

    def __init__(self):

        load_dotenv()

        self.vectorstore = FaissVectorStore()

        if not os.path.exists("faiss_store/faiss.index"):
            docs = load_all_documents("data/data")
            self.vectorstore.build_from_documents(docs)
        else:
            self.vectorstore.load()

        api_key = os.getenv("GROQ_API_KEY")

        self.llm = ChatGroq(
            groq_api_key=api_key,
            model_name="openai/gpt-oss-120b"
        )

        print("[INFO] Groq model initialized")

    def search_and_summarize(self, query, top_k=5):

        results = self.vectorstore.query(query, top_k)

        context = "\n\n".join(
            r["metadata"]["text"] for r in results
        )

       # print("\n[DEBUG] Retrieved Context:\n")
        #print(context[:500])

        prompt = f"""
    You are a question answering assistant.

    Use ONLY the information provided in the context below.
    If the answer is not in the context, use your database

    Context:
    {context}

    Question:
    {query}

    Answer:
    """

        response = self.llm.invoke(prompt)

        return response.content
