
"""
Module 8 Project — Containerized RAG Assistant
Frontend: Streamlit Chat UI

Provides an interactive chat interface, conversation history,
source citations, confidence indicators, and service monitoring.
"""

import os
import requests
import streamlit as st


BACKEND_URL = os.environ.get(
    "BACKEND_URL",
    "http://localhost:8000"
).rstrip("/")

CONFIDENCE_COLOURS = {
    "high": "green",
    "medium": "orange",
    "low": "red"
}


# ── Page configuration ────────────────────────────────────

st.set_page_config(
    page_title="RAG Assistant",
    page_icon="🔍",
    layout="centered"
)


# ── Session state ─────────────────────────────────────────

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# ── Helper functions ──────────────────────────────────────

def display_message(message):
    """Render a chat message, confidence, and source citations."""

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if "confidence" in message:
            confidence = message["confidence"]

            colour = CONFIDENCE_COLOURS.get(
                confidence,
                "gray"
            )

            st.markdown(
                f":{colour}[Retrieval confidence: **{confidence.title()}**]"
            )

        sources = message.get("sources", [])

        if sources:
            with st.expander(f"View sources ({len(sources)})"):

                for index, source in enumerate(sources, start=1):
                    st.markdown(
                        f"**Source {index}: {source['source']}**"
                    )

                    st.caption(
                        f"Cosine distance: {source['distance']:.4f}"
                    )

                    st.write(source["text"])
                    st.divider()


def get_error_detail(response):
    """Extract a readable error message from an API response."""

    try:
        return response.json().get("detail", response.text)

    except ValueError:
        return response.text


# ── Sidebar ───────────────────────────────────────────────

with st.sidebar:

    st.title("🔍 RAG Assistant")

    st.write(
        "Ask questions and receive answers grounded "
        "in the indexed document collection."
    )

    st.divider()

    st.subheader("System Health")

    try:
        response = requests.get(
            f"{BACKEND_URL}/health",
            timeout=10
        )

        response.raise_for_status()
        health = response.json()

        st.success("Backend: connected")

        if health["status"] == "ok":
            st.success("System: operational")
        else:
            st.warning("System: degraded")

        st.caption(f"ChromaDB: {health['chromadb']}")
        st.caption(f"Ollama: {health['ollama']}")

        st.metric(
            "Indexed Chunks",
            health["document_count"]
        )

    except requests.exceptions.RequestException:
        st.error("Backend: unreachable")
        st.caption(BACKEND_URL)

    st.divider()

    st.subheader("Document Management")

    if st.button("Re-index Documents", use_container_width=True):

        with st.spinner("Indexing documents..."):

            try:
                response = requests.post(
                    f"{BACKEND_URL}/ingest",
                    timeout=120
                )

                response.raise_for_status()
                result = response.json()

                st.success(
                    f"{result['chunks_ingested']} chunks ingested."
                )

            except requests.exceptions.HTTPError as exc:
                st.error(
                    f"Indexing failed: {get_error_detail(exc.response)}"
                )

            except requests.exceptions.RequestException as exc:
                st.error(f"Indexing failed: {exc}")

    st.divider()

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()


# ── Main content ──────────────────────────────────────────

st.title("RAG Assistant")

st.caption(
    "Ask questions grounded in your documents."
)


# ── Chat history ──────────────────────────────────────────

for message in st.session_state.chat_history:
    display_message(message)


# ── Chat input ────────────────────────────────────────────

question = st.chat_input("Ask a question...")

if question and question.strip():

    user_message = {
        "role": "user",
        "content": question.strip()
    }

    st.session_state.chat_history.append(user_message)

    display_message(user_message)

    with st.spinner("Searching documents and generating answer..."):

        try:
            response = requests.post(
                f"{BACKEND_URL}/ask",
                json={"question": question.strip()},
                timeout=180
            )

            response.raise_for_status()
            result = response.json()

            assistant_message = {
                "role": "assistant",
                "content": result["answer"],
                "sources": result.get("sources", []),
                "confidence": result.get("confidence", "low")
            }

            st.session_state.chat_history.append(
                assistant_message
            )

            display_message(assistant_message)

        except requests.exceptions.ConnectionError:
            st.error(
                f"Cannot reach the backend at {BACKEND_URL}"
            )

        except requests.exceptions.Timeout:
            st.error(
                "The request timed out. Please try again."
            )

        except requests.exceptions.HTTPError as exc:
            st.error(
                f"Request failed: {get_error_detail(exc.response)}"
            )

        except requests.exceptions.RequestException as exc:
            st.error(f"An unexpected request error occurred: {exc}")
