"""
Task 4: Streamlit deployment for the context-aware RAG chatbot.

Run with:
    streamlit run streamlit_app.py

Optional: export ANTHROPIC_API_KEY=sk-ant-... before launching to enable real
LLM generation. Without it, the app runs in offline/extractive mode so the
retrieval + memory pipeline can still be demoed.
"""

import os
import streamlit as st
from rag_chatbot import RAGChatbot

st.set_page_config(page_title="Context-Aware RAG Chatbot", page_icon="🤖")
st.title("🤖 Context-Aware Chatbot (RAG)")
st.caption(
    "Ask questions about the DevelopersHub internship program. "
    "The bot retrieves relevant passages from a custom knowledge base and "
    "remembers earlier turns in the conversation."
)

CORPUS_PATH = os.path.join(os.path.dirname(__file__), "data", "knowledge_base.txt")

if "bot" not in st.session_state:
    st.session_state.bot = RAGChatbot(corpus_path=CORPUS_PATH, memory_window=5, top_k=3)
if "chat_log" not in st.session_state:
    st.session_state.chat_log = []  # list of (role, content) for display

with st.sidebar:
    st.subheader("Settings")
    api_key_input = st.text_input(
        "Anthropic API key (optional)", type="password",
        help="If left blank, the bot answers in offline/extractive mode using "
             "the most relevant retrieved passage instead of an LLM-generated answer.",
    )
    if api_key_input:
        os.environ["ANTHROPIC_API_KEY"] = api_key_input

    mode = "LLM-generated (Anthropic)" if os.environ.get("ANTHROPIC_API_KEY") else "Offline / extractive"
    st.markdown(f"**Generation mode:** {mode}")

    if st.button("🗑️ Clear conversation memory"):
        st.session_state.bot.memory.clear()
        st.session_state.chat_log = []
        st.rerun()

    st.divider()
    st.markdown("**Knowledge base preview**")
    with open(CORPUS_PATH) as f:
        st.text_area("Custom corpus", f.read(), height=200)

# --- render chat history ---
for role, content in st.session_state.chat_log:
    with st.chat_message(role):
        st.markdown(content)

# --- chat input ---
question = st.chat_input("Ask something about the internship program...")
if question:
    st.session_state.chat_log.append(("user", question))
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving context and generating an answer..."):
            answer, retrieved = st.session_state.bot.ask(question)
        st.markdown(answer)
        with st.expander("🔍 Retrieved context passages"):
            if retrieved:
                for i, (chunk, score) in enumerate(retrieved, 1):
                    st.markdown(f"**Passage {i}** (relevance score: `{score:.2f}`)")
                    st.text(chunk.strip())
            else:
                st.write("No passages above the similarity threshold were found.")

    st.session_state.chat_log.append(("assistant", answer))
