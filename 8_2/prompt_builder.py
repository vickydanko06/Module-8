"""
L2 — The RAG Architecture: Prompt Builder  (STARTER)
======================================================
Run with:
    python prompt_builder.py

Your goal: build the prompt assembly step of a RAG pipeline.

Required features:
    1. A SYSTEM_PROMPT string that instructs the model to:
       - Answer ONLY from the provided context
       - Say "I don't have enough information" when the answer isn't in the context
       - Cite sources by name
    2. A format_chunks(chunks) function that formats a list of chunk dicts into
       a single context string — each chunk labelled with its source
    3. A build_prompt(question, chunks) function that returns the complete
       assembled prompt as a string (system prompt + context + question)
    4. A token_estimate(text) helper that returns characters // 4
    5. A run_test(question, chunks) function that assembles and prints the
       full prompt + token count
    6. At least 2 test cases with different questions and chunk sets

Key concepts:
    Chunk dict format:
        {"text": "...", "source": "filename.txt", "distance": 0.42}

    Prompt assembly pattern:
        [System prompt]
        CONTEXT:
        [Source: doc1.txt]
        <chunk text>

        ---

        [Source: doc2.txt]
        <chunk text>
        USER QUESTION: <question>

    Token estimate:
        A rough approximation: len(text) // 4
        (GPT-4 uses ~4 chars per token on average)
"""

# ── System prompt ──────────────────────────────────────────────────────────
# TODO: Write a SYSTEM_PROMPT string that instructs the model to:
#   - Answer ONLY from the context provided
#   - Say "I don't have enough information" if the answer isn't present
#   - Cite sources by mentioning the document name
SYSTEM_PROMPT = "Answer the user's question based ONLY on the context provided below. " "If the context doesn't contain enough information to answer, say \"I don't have enough information\". " "Always cite which source document your answer comes from. " 


# ── Helpers ────────────────────────────────────────────────────────────────

def format_chunks(chunks: list[dict]) -> str:
    """Format a list of chunk dicts into a context string."""
    # TODO: For each chunk, produce:
    #   [Source: <chunk["source"]>]
    #   <chunk["text"]>
    # Separate chunks with "\n\n---\n\n"
    pass  # TODO
    
    """Format a list of chunk dicts into a context string."""

    formatted_chunks = []

    for chunk in chunks:
        formatted_chunk = f'[Source: {chunk["source"]}]\n{chunk["text"]}'
        formatted_chunks.append(formatted_chunk)

    return "\n\n---\n\n".join(formatted_chunks)


def token_estimate(text: str) -> int:
    """Rough token count estimate: characters // 4."""
    # TODO: return len(text) // 4
    pass  # TODO
    return len(text)//4


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Assemble the full RAG prompt."""
    # TODO: Combine SYSTEM_PROMPT, "CONTEXT:\n" + format_chunks(chunks),
    #   and "USER QUESTION: " + question into one string
    
    context = format_chunks(chunks)

    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"USER QUESTION: {question}"
    )



# ── Test runner ────────────────────────────────────────────────────────────

def run_test(question: str, chunks: list[dict]) -> None:
    """Assemble and print a prompt with token estimate."""
    # TODO: Call build_prompt(), print the result, print the token estimate
    
    prompt = build_prompt(question, chunks)
    print(prompt)

    tokens = token_estimate(prompt)
    print(f"\nEstimated tokens: {tokens}")



# ── Test cases ─────────────────────────────────────────────────────────────


if __name__ == "__main__":

    # Test case 1
    print("TEST CASE 1\n")

    question1 = "What is Python used for?"

    chunks1 = [
        {
            "text": "Python is used for web development and automation.",
            "source": "python.txt",
            "distance": 0.21
        },
        {
            "text": "Python is widely used in artificial intelligence and data science.",
            "source": "data_science.txt",
            "distance": 0.35
        }
    ]

    run_test(question1, chunks1)

    # Test case 2
    print("\n" + "=" * 60 + "\n")
    print("TEST CASE 2\n")

    question2 = "How can companies protect sensitive data?"

    chunks2 = [
        {
            "text": "Encryption protects sensitive data from unauthorized access.",
            "source": "encryption.txt",
            "distance": 0.18
        },
        {
            "text": "Multi-factor authentication helps prevent unauthorized account access.",
            "source": "authentication.txt",
            "distance": 0.29
        }
    ]

    run_test(question2, chunks2)
