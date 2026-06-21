import os
import re
import json
import urllib.request
import urllib.error
from dataclasses import dataclass, field

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# 1. DOCUMENT LOADING & CHUNKING
# ---------------------------------------------------------------------------
def load_and_chunk_corpus(path, chunk_size=500, overlap=80):
    """
    Loads a plain-text corpus and splits it into overlapping chunks.
    Splits on the corpus's own [Document N: ...] section markers first (since
    our sample corpus is already organized that way), then further splits any
    long section into ~chunk_size character windows with overlap, which is the
    standard recursive/character-window chunking strategy used in RAG.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    sections = re.split(r"\n(?=\[Document \d+:)", text.strip())
    chunks = []
    for section in sections:
        section = section.strip()
        if not section:
            continue
        if len(section) <= chunk_size:
            chunks.append(section)
        else:
            start = 0
            while start < len(section):
                end = start + chunk_size
                chunks.append(section[start:end])
                start = end - overlap
    return chunks

# 2. VECTOR STORE (TF-IDF based, no external downloads required)

class VectorStore:
    """
    Minimal vectorized document store.

    Swap-in note: to use real dense embeddings instead of TF-IDF, replace
    `fit`/`query` with calls to e.g. `sentence-transformers` or an embeddings
    API, and replace cosine_similarity over TF-IDF vectors with cosine
    similarity over the dense embedding matrix -- the rest of the RAG
    pipeline (chunking, retrieval, prompt assembly, memory) stays identical.
    """

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_vectors = None
        self.documents = []

    def fit(self, documents):
        self.documents = documents
        self.doc_vectors = self.vectorizer.fit_transform(documents)

    def query(self, text, top_k=3, min_score=0.05):
        query_vec = self.vectorizer.transform([text])
        scores = cosine_similarity(query_vec, self.doc_vectors).flatten()
        ranked_idx = np.argsort(scores)[::-1][:top_k]
        results = [
            (self.documents[i], float(scores[i]))
            for i in ranked_idx
            if scores[i] >= min_score
        ]
        return results


# ---------------------------------------------------------------------------
# 3. CONVERSATION MEMORY
# ---------------------------------------------------------------------------
@dataclass
class ConversationMemory:
    """Sliding-window memory: keeps the last `window` user/assistant turns."""
    window: int = 5
    turns: list = field(default_factory=list)  # list of (role, content)

    def add(self, role, content):
        self.turns.append((role, content))
        max_len = self.window * 2  # user+assistant per turn
        if len(self.turns) > max_len:
            self.turns = self.turns[-max_len:]

    def as_text(self):
        return "\n".join(f"{role.upper()}: {content}" for role, content in self.turns)

    def clear(self):
        self.turns = []


# ---------------------------------------------------------------------------
# 4. LLM CALL (Anthropic API, with extractive offline fallback)
# ---------------------------------------------------------------------------
def call_anthropic(system_prompt, user_prompt, model="claude-sonnet-4-6", max_tokens=600):
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return None  # signals caller to use the offline fallback

    payload = json.dumps({
        "model": model,
        "max_tokens": max_tokens,
        "system": system_prompt,
        "messages": [{"role": "user", "content": user_prompt}],
    }).encode("utf-8")

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return "".join(block.get("text", "") for block in data.get("content", []))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
        print(f"[WARN] Anthropic API call failed ({e}); using offline fallback.")
        return None


def extractive_fallback_answer(question, retrieved):
    """
    Lightweight offline fallback used when no ANTHROPIC_API_KEY is configured.
    Returns the most relevant retrieved passage(s) directly, framed as an
    answer, so the RAG pipeline is still fully demonstrable without API access.
    """
    if not retrieved:
        return ("I couldn't find anything relevant to that in the knowledge "
                 "base. Could you rephrase, or ask about something covered in "
                 "the internship task documents?")
    best_chunk, score = retrieved[0]
    snippet = best_chunk.strip().replace("\n", " ")
    return (f"(offline/extractive mode — no LLM API key configured)\n\n"
            f"Based on the most relevant passage I found (similarity={score:.2f}):\n"
            f"\"{snippet}\"")


# ---------------------------------------------------------------------------
# 5. RAG CHATBOT
# ---------------------------------------------------------------------------
class RAGChatbot:
    def __init__(self, corpus_path, memory_window=5, top_k=3):
        self.chunks = load_and_chunk_corpus(corpus_path)
        self.store = VectorStore()
        self.store.fit(self.chunks)
        self.memory = ConversationMemory(window=memory_window)
        self.top_k = top_k

    def _build_prompt(self, question, retrieved):
        context_block = "\n\n".join(
            f"[Passage {i+1} | relevance={score:.2f}]\n{chunk}"
            for i, (chunk, score) in enumerate(retrieved)
        ) or "No relevant passages were found in the knowledge base."

        system_prompt = (
            "You are a helpful, context-aware assistant for DevelopersHub "
            "Corporation's internship program. Answer the user's question "
            "using ONLY the retrieved context passages and the conversation "
            "history below. If the answer isn't in the context, say you "
            "don't have that information rather than guessing."
        )
        user_prompt = (
            f"Conversation so far:\n{self.memory.as_text() or '(no prior turns)'}\n\n"
            f"Retrieved context:\n{context_block}\n\n"
            f"Current question: {question}"
        )
        return system_prompt, user_prompt

    def ask(self, question):
        retrieved = self.store.query(question, top_k=self.top_k)
        system_prompt, user_prompt = self._build_prompt(question, retrieved)

        answer = call_anthropic(system_prompt, user_prompt)
        if answer is None:
            answer = extractive_fallback_answer(question, retrieved)

        self.memory.add("user", question)
        self.memory.add("assistant", answer)
        return answer, retrieved


# ---------------------------------------------------------------------------
# 6. CLI DEMO (so the pipeline can be exercised without Streamlit)
# ---------------------------------------------------------------------------
def demo():
    bot = RAGChatbot(corpus_path=os.path.join(os.path.dirname(__file__), "data", "knowledge_base.txt"))

    demo_questions = [
        "How many tasks do interns need to complete?",
        "What dataset should I use for the housing price task?",
        "And what's the chatbot task in that list about?",  # tests memory: "that list"
        "What tools should be used for deployment?",
    ]

    print("=" * 70)
    print("RAG CHATBOT DEMO")
    print("=" * 70)
    for q in demo_questions:
        answer, retrieved = bot.ask(q)
        print(f"\nUSER: {q}")
        print(f"RETRIEVED (top match score={retrieved[0][1]:.2f} if any): "
              f"{len(retrieved)} passage(s)")
        print(f"BOT: {answer}")
    print("\n" + "=" * 70)
    print(f"Final memory window size: {len(bot.memory.turns)} messages")


if __name__ == "__main__":
    demo()
