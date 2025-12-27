from flask import Flask, render_template, request, redirect, url_for

from google import genai
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import os
import time

# -------------------
# Suppress Hugging Face symlink warning
# -------------------
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# -------------------
# Configure Gemini API
# -------------------
client = genai.Client(api_key="AIzaSyD7m1NnNJWm9KV2KlU_cX1WNxPEMyqefFg")  # Replace with your actual API key
MODEL_NAME = "models/gemini-2.5-flash-lite"

# -------------------
# Example documents for RAG
# -------------------
documents = [
    "My name is Toheed Rehman. I am a civil engineer and software developer.",
    "I am working on a Gemini RAG Chatbot project.",
    "I like to learn about AI, Python, Flask, and web development.",
    "I have a daughter named Amina.",
    "I need reminders about meetings, tasks, and project deadlines.",
    "I want the assistant to provide suggestions for programming problems and study material.",
    "I am preparing for civil engineering commission exams.",
    "I often ask about AI, machine learning, and civil engineering topics.",
    "I use FAISS for vector search in my projects.",
    "I want the assistant to remember important personal notes and references."
]

# -------------------
# Embeddings and FAISS index
# -------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")
doc_embeddings = embedder.encode(documents)
dimension = doc_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(doc_embeddings))

# -------------------
# RAG retrieval
# -------------------
def retrieve_context(question, k=2):
    question_embedding = embedder.encode([question])
    distances, indices = index.search(np.array(question_embedding), k)
    retrieved_docs = [documents[i] for i in indices[0]]
    return "\n".join(retrieved_docs)

# -------------------
# Request tracker
# -------------------
request_log = []

MAX_REQUESTS_PER_MINUTE = 5   # Change based on your RPM limit
MAX_REQUESTS_PER_DAY = 20     # Change based on your RPD limit

def can_send_request():
    global request_log
    now = time.time()

    # Clean old requests from the last minute
    request_log = [t for t in request_log if now - t < 60]  # last 60 seconds

    # Check minute limit
    if len(request_log) >= MAX_REQUESTS_PER_MINUTE:
        return False, "You exceeded requests per minute limit. Wait a moment."

    # Count requests today
    start_of_day = now - (now % 86400)
    requests_today = [t for t in request_log if t >= start_of_day]
    if len(requests_today) >= MAX_REQUESTS_PER_DAY:
        return False, "You exceeded your daily request limit."

    return True, ""

# -------------------
# Ask Gemini
# -------------------
def ask_gemini(question):
    allowed, message = can_send_request()
    if not allowed:
        return f"Error: {message}"

    context = retrieve_context(question)
    prompt = f"""
You are my personal assistant. Answer all questions naturally and concisely, like a human. 
Do NOT start your answer with "Based on the context you provided" or any formal phrases. 
Use the information in the context to help answer if needed.


Context:
{context}

Question:
{question}
"""
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt  # Must be a string
        )
        # Track request
        request_log.append(time.time())
        # Access text from the new SDK
        return response.text
    except Exception as e:
        return f"Error: {e}"

# -------------------
# Flask app
# -------------------
app = Flask(__name__)
chat_history = []

@app.route("/", methods=["GET", "POST"])
def home():
    global chat_history
    if request.method == "POST":
        user_message = request.form.get("question")
        if user_message:
            ai_response = ask_gemini(user_message)
            chat_history.append({"user": user_message, "ai": ai_response})
        # Redirect after POST to avoid form resubmission
        return redirect(url_for("home"))
    
    return render_template("index.html", chat_history=chat_history)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)
