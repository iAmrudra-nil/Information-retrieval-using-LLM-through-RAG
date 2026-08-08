from src.rag_search import RAGSearch

rag = RAGSearch()
query = "Mention  the  name of the auditorium available outside CEMK campus?"

result = rag.search_and_summarize(query)
print("Question:\n")
print(query)
print("\nAnswer:\n")
print(result)