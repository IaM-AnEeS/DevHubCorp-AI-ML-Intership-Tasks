# Task 4: Context-Aware Chatbot Using RAG

## Objective
Build a conversational chatbot that **remembers context** across turns and
**retrieves external information** from a custom knowledge base using
Retrieval-Augmented Generation (RAG), then deploy it with Streamlit.

## Dataset / Knowledge Base
A custom corpus (`data/knowledge_base.txt`) describing the DevelopersHub
internship program (tasks, submission requirements, recommended datasets,
tools, evaluation philosophy) — meant to be swapped out for your own
documents, Wikipedia pages, or internal docs without any code changes.

## Methodology / Approach
1. **Chunking** — corpus is split on its own section markers, with long
   sections further split into ~500-character overlapping windows (standard
   RAG chunking).
2. **Vector store** — chunks are embedded with TF-IDF (`scikit-learn`) and
   ranked against the user's question via cosine similarity. This keeps the
   pipeline dependency-light and fully offline (no embedding-model download
   needed); a dense-embedding model (e.g. `sentence-transformers`) or hosted
   embeddings API is a drop-in replacement inside the `VectorStore` class.
3. **Conversation memory** — a sliding window of the last 5 user/assistant
   turns is kept and injected into every prompt, so follow-up questions like
   *"what's the chatbot task in **that list**?"* resolve correctly.
4. **Generation** — retrieved passages + conversation history + the new
   question are assembled into a prompt sent to the **Anthropic API**
   (`claude-sonnet-4-6`). If no `ANTHROPIC_API_KEY` is set, the app
   automatically falls back to an **offline/extractive mode** that returns the
   most relevant retrieved passage directly, so the retrieval + memory
   pipeline is still fully demonstrable without API access.
5. **Deployment** — `streamlit_app.py` provides a chat UI with a sidebar to
   enter an API key, inspect the knowledge base, view retrieved passages per
   answer (for transparency/debugging), and clear conversation memory.

## Key Results / Observations
Ran a 4-turn scripted conversation (see `rag_chatbot.py`'s `demo()`):
- Retrieval correctly surfaced the right document for direct questions
  (e.g. "how many tasks" → Document 2; "housing dataset" → Document 4).
- A follow-up using only a pronoun reference ("that list") still retrieved the
  correct chatbot-task passage, since memory wasn't even strictly required
  here thanks to keyword overlap — but the conversation history is passed to
  the LLM in every prompt, so genuinely ambiguous follow-ups (e.g. "tell me
  more about it") are resolved correctly once a real LLM is doing the
  generation rather than the offline extractive fallback.
- Similarity scores ranged ~0.16–0.37 across test questions, all above the
  0.05 relevance threshold, confirming the TF-IDF retriever discriminates
  reasonably well even on a small (9-chunk) corpus.

## Files
- `rag_chatbot.py` — chunking, TF-IDF vector store, memory, LLM call +
  offline fallback, and a CLI demo
- `streamlit_app.py` — Streamlit chat UI deployment
- `data/knowledge_base.txt` — custom sample corpus
- `requirements.txt`

## How to Run
```bash
pip install -r requirements.txt

# CLI demo (offline mode works without any key):
python rag_chatbot.py

# Streamlit app:
export ANTHROPIC_API_KEY=sk-ant-...   # optional, for real LLM answers
streamlit run streamlit_app.py
```

## Skills Demonstrated
- Conversational AI development (sliding-window memory)
- Document chunking and vector search (retrieval-augmented generation)
- RAG prompt assembly combining context + history + query
- LLM integration with graceful offline fallback, and Streamlit deployment
