import os
import uuid

from flask import Flask, jsonify, render_template, request
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama, OllamaEmbeddings

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_DIR = os.path.join(BASE_DIR, "faiss_db")

app = Flask(__name__)

_embeddings = None
_db = None
_retriever = None
_chain = None

conversations = {}
MAX_HISTORY_TURNS = 10


def get_chat_chain():
    global _embeddings, _db, _retriever, _chain

    if _chain is None:
        if not os.path.isdir(FAISS_DIR):
            raise RuntimeError("The FAISS index is missing. Run faissdb.py first.")

        _embeddings = OllamaEmbeddings(model="nomic-embed-text")
        _db = FAISS.load_local(
            FAISS_DIR,
            _embeddings,
            allow_dangerous_deserialization=True,
        )
        _retriever = _db.as_retriever(search_kwargs={"k": 4})

        llm = ChatOllama(model="llama3.2", temperature=0)
        prompt = ChatPromptTemplate.from_template("""
You are an insurance knowledge assistant for India.
Answer ONLY using the context below. Base your answer on insurance fundamentals,
term life, health, two-wheeler, private car, home, travel, and personal accident insurance.
Explain that this is general educational information and that policy terms, insurer rules,
waiting periods, exclusions, premiums, and claim requirements can vary.
If the answer is not supported by the context, say "I don't know".
Keep the answer clear, concise, and easy to scan.
Use the previous conversation only to understand follow-up questions and maintain context.
Do not invent an answer that is not supported by the context or previous conversation.

Previous conversation:
{history}

PDF context:
{context}

Question: {question}
""")
        _chain = prompt | llm | StrOutputParser()

    return _retriever, _chain


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "faiss_index_ready": os.path.isdir(FAISS_DIR),
    })


@app.post("/api/chat")
def chat():
    data = request.get_json(silent=True) or {}
    message = str(data.get("message", "")).strip()
    conversation_id = str(data.get("conversation_id", "")).strip()

    if not message:
        return jsonify({"error": "Please enter a question."}), 400

    if len(message) > 1000:
        return jsonify({"error": "Please keep your question under 1000 characters."}), 400

    try:
        retriever, chain = get_chat_chain()

        if not conversation_id:
            conversation_id = str(uuid.uuid4())

        if conversation_id not in conversations:
            conversations[conversation_id] = []

        history = conversations[conversation_id]
        history_text = "\n".join(
            f"Question: {turn['question']}\nAnswer: {turn['answer']}"
            for turn in history[-MAX_HISTORY_TURNS:]
        )

        documents = retriever.invoke(message)
        context = "\n\n".join(document.page_content for document in documents)
        answer = chain.invoke({
            "history": history_text or "No previous conversation.",
            "context": context,
            "question": message,
        })

        sources = []
        seen = set()
        for document in documents:
            source = document.metadata.get("source", "Insurance knowledge base")
            page = document.metadata.get("page")
            key = (source, page)
            if key not in seen:
                seen.add(key)
                sources.append({"source": source, "page": page})

        history.append({
            "question": message,
            "answer": answer,
            "sources": sources,
        })
        if len(history) > MAX_HISTORY_TURNS:
            del history[:-MAX_HISTORY_TURNS]

        return jsonify({
            "conversation_id": conversation_id,
            "answer": answer,
            "sources": sources,
        })
    except Exception as exc:
        app.logger.exception("Chat request failed")
        return jsonify({"error": f"Unable to answer right now: {exc}"}), 503


@app.get("/api/history/<conversation_id>")
def history(conversation_id):
    return jsonify({"turns": conversations.get(conversation_id, [])})


@app.post("/api/chat/clear")
def clear_history():
    data = request.get_json(silent=True) or {}
    conversation_id = str(data.get("conversation_id", "")).strip()
    if conversation_id:
        conversations.pop(conversation_id, None)
    return jsonify({"status": "cleared"})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
