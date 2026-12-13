"""Streamlit demo:  streamlit run app.py   (set QRAG_TOY=1 for the offline demo)"""
import os

import streamlit as st

from qasper_rag.config import Config
from qasper_rag.system import load_system

st.set_page_config(page_title="Qasper Agentic RAG", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading index and models...")
def get_system():
    splits = [s for s in os.environ.get("QRAG_SPLITS", "train,dev,test").split(",") if s]
    return load_system(Config(), splits)


S = get_system()
st.title("📄 Ask a research paper")
st.caption(f"Agentic RAG over Qasper - {len(S.papers)} papers, {len(S.chunks)} chunks - LLM: `{S.llm.id}`")

with st.sidebar:
    mode = st.radio("Pipeline", ["agentic", "hybrid_rerank", "naive"], help="agentic = grade + query rewrite loop")
    st.markdown("**agentic**: hybrid search + reranker + grader/rewriter loop\n\n**hybrid_rerank**: no loop\n\n**naive**: dense only")

query = st.text_input("Search paper title", "")
options = {f"{t}  ({pid})": pid for pid, t in S.papers.items() if query.lower() in t.lower()}
if not options:
    st.warning("No paper matches.")
    st.stop()
paper_id = options[st.selectbox("Paper", list(options)[:300])]
question = st.text_input("Your question", placeholder="What dataset do they use?")

if st.button("Ask", type="primary") and question:
    with st.spinner("Retrieving and reasoning..."):
        res = S.pipelines[mode].run(question, paper_id)
    (st.success if res.answerable else st.warning)(res.answer)
    st.caption(f"{res.llm_calls} LLM calls - {res.latency_ms:.0f} ms")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Citations")
        for i in res.citations or res.contexts[:2]:
            c = S.chunks[i]
            with st.expander(f"{c.section or 'n/a'}"):
                st.write(c.text)
    with c2:
        st.subheader("Agent trace")
        for t in res.trace:
            if t["step"] == "retrieve":
                st.markdown(f"🔎 **retrieve** `{t['query']}`")
            elif t["step"] == "grade":
                st.markdown(f"🧪 **grade** sufficient = `{t['sufficient']}`" + (f" - missing: {t['missing']}" if t["missing"] else ""))
            elif t["step"] == "rewrite":
                st.markdown(f"✏️ **rewrite** → `{t['query']}`")
            else:
                st.markdown(f"💬 **generate** answerable = `{t['answerable']}`")
