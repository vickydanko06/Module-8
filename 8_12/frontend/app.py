
"""
Frontend: Streamlit RAG UI
=========================
Provides a user interface for asking questions,
indexing documents, displaying citations,
and monitoring backend health.
"""

import streamlit as st
import requests
import os


# ── Configuration ──────────────────────────────────────────

BACKEND_URL = os.environ.get(
    "BACKEND_URL",
    "http://localhost:8000"
)


# ── Page configuration ─────────────────────────────────────

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🔍",
    layout="centered"
)


# ── Sidebar ────────────────────────────────────────────────

with st.sidebar:

    st.header("Controls")

    # Backend health check
    try:
        response = requests.get(
            f"{BACKEND_URL}/health",
            timeout=5
        )

        response.raise_for_status()
        health = response.json()

        st.success("Backend: connected ✓")

        st.write(
            f"ChromaDB: {health.get('chromadb', 'unknown')}"
        )

        st.write(
            f"Ollama: {health.get('ollama', 'unknown')}"
        )

        st.metric(
            "Indexed Chunks",
            health.get("document_count", 0)
        )

        if health.get("status") == "degraded":
            st.warning("Some backend services are unavailable.")

    except requests.exceptions.RequestException:
        st.error("Backend: unreachable ✗")
        st.caption("Make sure the FastAPI backend is running.")

    st.divider()

    # Re-index documents
    if st.button("Re-index Documents"):

        try:
            with st.spinner("Indexing documents..."):

                response = requests.post(
                    f"{BACKEND_URL}/ingest",
                    timeout=300
                )

                response.raise_for_status()
                data = response.json()

                st.success(
                    f"Successfully indexed "
                    f"{data['chunks_ingested']} chunks."
                )

        except requests.exceptions.RequestException as error:
            st.error(f"Unable to index documents: {error}")


# ── Main area ──────────────────────────────────────────────

st.title("🔍 RAG Assistant")

st.caption(
    "Ask questions grounded in your documents."
)

question = st.text_input(
    "Your question",
    placeholder="Enter a question about your documents..."
)


# ── Question submission ────────────────────────────────────

if st.button("Ask", type="primary"):

    if not question.strip():

        st.warning("Please enter a question.")

    else:

        try:
            with st.spinner("Generating answer..."):

                response = requests.post(
                    f"{BACKEND_URL}/ask",
                    json={"question": question.strip()},
                    timeout=180
                )

                response.raise_for_status()
                data = response.json()

            # Confidence badge
            confidence = data.get("confidence", "low").lower()

            colours = {
                "high": "green",
                "medium": "orange",
                "low": "red"
            }

            colour = colours.get(confidence, "gray")

            st.markdown(
                f":{colour}[Confidence: {confidence.title()}]"
            )

            # Answer display
            st.subheader("Answer")

            answer = data.get("answer", "")

            if answer and answer.strip():
                st.write(answer)
            else:
                st.warning("No answer returned.")

            # Source citations
            sources = data.get("sources", [])

            st.subheader("Sources")

            if sources:

                source_names = sorted({
                    source["source"]
                    for source in sources
                })

                for source_name in source_names:
                    st.markdown(f"- {source_name}")

                with st.expander("View retrieved document chunks"):

                    for index, source in enumerate(sources, start=1):

                        st.markdown(
                            f"**Source {index}: {source['source']}**"
                        )

                        st.write(source.get("text", ""))

                        st.caption(
                            f"Distance: {source['distance']:.4f}"
                        )

                        st.divider()

            else:
                st.info("No sources returned.")

        except requests.exceptions.ConnectionError:

            st.error(
                "Backend is unreachable. "
                "Make sure Docker Compose and the backend are running."
            )

        except requests.exceptions.Timeout:

            st.error(
                "The request timed out. Please try again."
            )

        except requests.exceptions.RequestException as error:

            st.error(f"Unable to retrieve an answer: {error}")

