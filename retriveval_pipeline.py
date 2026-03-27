from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

load_dotenv()

persistent_directory = "chroma_db"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")

db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_name="rag_docs",                     
    collection_metadata={"hnsw:space": "cosine"}
)
print(f"Loaded vector store from {db}")
query = "What was NVIDIA's first graphics accelerator called?"
retriver = db.as_retriever(search_kwargs={"k": 5})
docs = retriver.invoke(query)
print(f"Query: {query}")
print(f"Retrieved {len(docs)} documents:")
print("--context--")
combined_input = f"""Based on the following documents, please answer the question: {query}
   Documents:
   {chr(10).join([f"- {doc.page_content}" for doc in docs])}

   Please provide a clear, concise, and accurate answer based on the retrieved documents. If the documents do not contain enough information to answer the question, please indicate that as well.
"""

model = ChatOpenAI(model="gpt-4")

messages = [
    SystemMessage(content="You are a helpful assistant that answers questions based on the provided documents."),
    HumanMessage(content=combined_input)
]

result = model.invoke(messages)
print(f"\n--generated answer--")
print(result.content)