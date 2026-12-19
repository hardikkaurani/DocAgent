import os

import httpx
import streamlit as st

BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")

st.set_page_config(page_title="DocAgent", page_icon="📄", layout="wide")
st.title("📄 DocAgent")
st.caption("RAG + tool-using agent over your own documents")

if "doc_ids" not in st.session_state:
    st.session_state.doc_ids = {}  # filename -> doc_id
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Documents")
    uploaded = st.file_uploader(
        "Upload a PDF, image, or text file",
        type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp", "txt", "md"],
    )
    if uploaded and st.button("Ingest"):
        with st.spinner("Ingesting (chunking + embedding + OCR if needed)..."):
            resp = httpx.post(
                f"{BACKEND_URL}/ingest",
                files={"file": (uploaded.name, uploaded.getvalue())},
                timeout=120,
            )
        if resp.status_code == 200:
            body = resp.json()
            st.session_state.doc_ids[uploaded.name] = body["doc_id"]
            st.success(
                f"Ingested {body['num_pages']} page(s), {body['num_chunks']} chunk(s). "
                f"OCR pages: {body['ocr_pages'] or 'none'}"
            )
        else:
            st.error(f"Ingest failed: {resp.text}")

    st.divider()
    if st.session_state.doc_ids:
        st.write("Ingested documents:")
        for name, doc_id in st.session_state.doc_ids.items():
            st.text(f"- {name} ({doc_id[:8]}...)")
    else:
        st.info("No documents ingested yet.")

    st.divider()
    mode = st.radio("Mode", ["Simple RAG (/query)", "Agent (/agent/chat, tools)"])
    scope = st.selectbox("Scope", ["All documents"] + list(st.session_state.doc_ids.keys()))

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander(f"{len(msg['citations'])} citation(s)"):
                for c in msg["citations"]:
                    st.markdown(f"**{c['filename']}** (page {c['page']}, score {c['score']:.3f})")
                    st.caption(c["text"])
        if msg.get("tool_calls"):
            with st.expander(f"{len(msg['tool_calls'])} tool call(s)"):
                for t in msg["tool_calls"]:
                    st.markdown(f"`{t['tool']}` ({t['latency_ms']:.0f} ms)")
                    st.json(t["input"])
                    st.text(t["output"][:500])

question = st.chat_input("Ask something about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    doc_id = None if scope == "All documents" else st.session_state.doc_ids.get(scope)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if mode.startswith("Simple"):
                    resp = httpx.post(
                        f"{BACKEND_URL}/query",
                        json={"question": question, "doc_id": doc_id},
                        timeout=120,
                    )
                else:
                    resp = httpx.post(
                        f"{BACKEND_URL}/agent/chat",
                        json={"message": question, "doc_id": doc_id},
                        timeout=120,
                    )
                resp.raise_for_status()
                body = resp.json()
            except (httpx.HTTPError, ValueError) as exc:
                st.error(f"Request failed: {exc}")
                body = None

        if body:
            st.markdown(body["answer"])
            citations = body.get("citations", [])
            tool_calls = body.get("tool_calls", [])
            if citations:
                with st.expander(f"{len(citations)} citation(s)"):
                    for c in citations:
                        st.markdown(
                            f"**{c['filename']}** (page {c['page']}, score {c['score']:.3f})"
                        )
                        st.caption(c["text"])
            if tool_calls:
                with st.expander(f"{len(tool_calls)} tool call(s)"):
                    for t in tool_calls:
                        st.markdown(f"`{t['tool']}` ({t['latency_ms']:.0f} ms)")
                        st.json(t["input"])
                        st.text(t["output"][:500])

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": body["answer"],
                    "citations": citations,
                    "tool_calls": tool_calls,
                }
            )
