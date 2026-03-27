from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_chroma import Chroma

load_dotenv()

#connect to vector store
persistent_directory = "chroma_db"
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
db = Chroma(
    persist_directory=persistent_directory,
    embedding_function=embedding_model,
    collection_name="rag_docs",                     
    collection_metadata={"hnsw:space": "cosine"}
)

"""
cosine similarity is the reason why we'are able to fetch the matching chunks for a user query
from the vecotor database. consine similarity measures the angle between vectors
the cosine similarity score ranges from 0 to 1, where: o being least similar and 1 being most similar

firmula = (A.B) / (||A|| * ||B||)
A . B is the dot product of the two vectors, which measures the magnitude of their alignment.
||A|| and ||B|| are the magnitudes (lengths) of the individual vectors, which normalize the dot product to account for differences in vector length.

"""


"""
CharacterTextSplitter = Basic cunking strategy that splits text based on a specified character count. 
It takes in a chunk size and an optional chunk overlap, 
and divides the input text into chunks accordingly. 
This is a simple and effective way to break down large documents into smaller, 
more manageable pieces for processing, such as embedding or retrieval.


"""

model = ChatOpenAI(model="gpt-4")

chat_history = []
def ask_question(user_question):
     # Step 1: Make the question clear using conversation history
    if chat_history:
        messages = [
            SystemMessage(content="Given the chat history, rewrite the new question to be standalone and searchable. just return the rewrite question"),
        ] + chat_history + [
            HumanMessage(content=f"New question: {user_question}")
        ]
        print(f"messages, {messages}")
        result = model.invoke(messages)
        search_question = result.content.strip()
    else:
        search_question = user_question
    
# Step 2: Find relevant documents
    retriver = db.as_retriever(search_kwargs={"k": 5})
    docs = retriver.invoke(search_question)

    print(f"Retrieved {len(docs)} documents:")
    print("--context--")

    combined_input = f"""Based on the following documents, please answer the question: {search_question}
      Documents:
       {chr(10).join([f"- {doc.page_content}" for doc in docs])}

   Please provide a clear, concise, and accurate answer based on the retrieved documents. If the documents do not contain enough information to answer the question, please indicate that as well.
   """

    messages = [
        SystemMessage(content="You are a helpful assistant that answers questions based on the provided documents."),
        HumanMessage(content=combined_input)
    ]

    result = model.invoke(messages)
    answer = result.content

    chat_history.append(HumanMessage(content=user_question))
    chat_history.append(AIMessage(content=answer))

    print(f"Answer: {answer}")
    return answer

# Simple chat loop
def start_chat():
    print("Ask me questions! Type 'quit' to exit.")
    
    while True:
        question = input("\nYour question: ")
        
        if question.lower() == 'quit':
            print("Goodbye!")
            break
            
        ask_question(question)

if __name__ == "__main__":
    start_chat()
     
   
