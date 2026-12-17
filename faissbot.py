################################# New File ################################# 


import os
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# STEP 1: Load the saved FAISS index (same embedding model as build_faiss.py)
embeddings = OllamaEmbeddings(model="nomic-embed-text")
base_dir = os.path.dirname(os.path.abspath(__file__))
db = FAISS.load_local(os.path.join(base_dir, "faiss_db"), embeddings,
                      allow_dangerous_deserialization=True)
retriever = db.as_retriever(search_kwargs={"k": 4})
print("Chunks in database:", db.index.ntotal)

# STEP 2: The LLM and the prompt
llm = ChatOllama(model="llama3.2", temperature=0)

prompt = ChatPromptTemplate.from_template("""
You are an insurance knowledge assistant for India.
Answer ONLY using the context below. Base your answer on insurance fundamentals,
term life, health, two-wheeler, private car, home, travel, and personal accident insurance.
Explain that this is general educational information and that policy terms, insurer rules,
waiting periods, exclusions, premiums, and claim requirements can vary.
If the answer is not supported by the context, say "I don't know".

Context:
{context}

Question: {question}
""")

chain = prompt | llm | StrOutputParser()

# STEP 3: Chat loop
print("\nIndia insurance assistant ready! Type 'exit' to stop.\n")

while True:
    question = input("You: ")
    if question.lower() in ["exit", "quit", "bye"]:
        print("Bot: Goodbye!")
        break

    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    answer = chain.invoke({"context": context, "question": question})
    print("Bot:", answer)

    print("Sources:", ", ".join(f"{d.metadata['source']} (page {d.metadata['page']})" for d in docs))
    print()
    