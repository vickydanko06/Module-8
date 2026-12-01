"""
L1 — Running Local LLMs with Ollama: Explorer  (STARTER)
==========================================================
Run with:
    python ollama_explorer.py

Prerequisites: Ollama running (`ollama serve`) with a model pulled.
               Adjust MODEL below to match what you have downloaded.

Your goal: run 4 experiments that show how system prompts, context,
           question length, and temperature affect LLM responses.

Experiments:
    1. Same question, 3 different system prompts
    2. RAG-style context grounding (answerable vs. unanswerable question)
    3. Response timing across short / medium / long questions
    4. (Bonus) Temperature comparison: 0.1 vs 1.0

Key concepts:
    Ollama /api/chat endpoint:
        POST http://localhost:11434/api/chat
        Body: {"model": MODEL, "messages": [...], "stream": False}
        Response: {"message": {"content": "..."}, ...}

    Message format:
        {"role": "system", "content": "..."}   — optional system prompt
        {"role": "user",   "content": "..."}   — user question

    Measuring time:
        import time
        start = time.time()
        # ... call generate() ...
        elapsed = time.time() - start
"""

import requests
import time

OLLAMA_URL = "http://localhost:11434"
MODEL = "llama3.2:1b"  # Change to match your downloaded model


# ── Core helper ────────────────────────────────────────────────────────────

def generate(messages: list[dict], temperature: float = 0.7) -> tuple[str, float]:
    """
    Call Ollama /api/chat and return (response_text, elapsed_seconds).
    """

    try:
        # Record start time
        start = time.time()

        # Send POST request to Ollama
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": MODEL,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": temperature
                }
            }
        )

        # Calculate elapsed time
        elapsed = time.time() - start

        # Extract response text
        response_text = response.json()["message"]["content"]

        # Return both values
        return response_text, elapsed

    except requests.exceptions.ConnectionError:
        return "Error: Could not connect to Ollama.", 0.0



# ── Experiment 1: System prompt comparison ─────────────────────────────────


def experiment_1():
    """Same question, three different system prompts."""
    """I thought this was very detailed and helped explain the way the LLM worked. """
    question = "What is an API?"

    # Define three system prompts
    prompts = [
        ("No system prompt", ""),
        ("Explain like I'm 5", "Explain like I'm 5 years old."),
        ("Senior software architect", "You are a senior software architect. Be technical and precise.")
    ]

    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Same question, different system prompts")
    print("=" * 60)

    for label, system_prompt in prompts:

        # Create an empty messages list
        messages = []

        # Add system prompt if one exists
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })

        # Add the user's question
        messages.append({
            "role": "user",
            "content": question
        })

        # Call Ollama
        response_text, elapsed = generate(messages)

        # Display results
        print(f"\n{label}")
        print(f"Response: {response_text}")
        print(f"Time: {elapsed:.2f} seconds")

# ── Experiment 2: RAG-style context grounding ──────────────────────────────

def experiment_2():
    """Provide context; test answerable vs. unanswerable question."""
    """The LLM was able to answer my question about Gen1 but not Gen2 even though I didnt provide all the details it gave me for Gen 1"""

    # TODO: Write a short paragraph (3–5 sentences) about any topic you choose
    context = "In Gen - 1 pokemon there are 151 different pokemon. These pokemon range to 15 different types of pokemon. The most common type of pokemon is poison while the least common type is a tie between dragon and ghost. While every pokemon has a type, some have dual types. 62 of the 151 are created this way with their dual types."  # TODO

    # TODO: Write one question that CAN be answered from the context
    answerable_question = "How many Gen 1 pokemon are there"  # TODO

    # TODO: Write one question that CANNOT be answered from the context
    unanswerable_question = "How many Gen 2 pokemon are there"  # TODO

    system_prompt = (
        "Answer ONLY from the provided context. "
        "If the context does not contain the answer, say exactly: "
        "'I don't have enough information to answer that.'"
    )

    print("\n" + "=" * 60)
    print("EXPERIMENT 2: RAG-style context grounding")
    print("=" * 60)

    for label, question in [
        ("Answerable", answerable_question),
        ("Unanswerable", unanswerable_question),
    ]:
        # Build messages with system prompt and context
        messages = [
            {
                "role": "system",
                "content": f"{system_prompt}\n\nContext:\n{context}"
            },
            {
                "role": "user",
                "content": question
            }
        ]

        # Call Ollama
        response_text, elapsed = generate(messages)

        # Display results
        print(f"\n{label}")
        print(f"Question: {question}")
        print(f"Response: {response_text}")



# ── Experiment 3: Response timing ──────────────────────────────────────────


def experiment_3():
    """Ask questions of varying length, compare response times."""
    """The longer the question the longer it takes to come up with an answer. The more detailed question the more detailed the response"""

    # Define three questions of varying lengths
    questions = [
        (
            "Short",
            "What is a Pokémon type?"
        ),
        (
            "Medium",
            "Can you explain how different Pokémon types interact "
            "with each other during battles and why certain types "
            "have advantages over others?"
        ),
        (
            "Long",
            "Can you explain how the Pokémon type system works in "
            "Generation 1, including how different types interact "
            "during battles, how dual types affect weaknesses and "
            "resistances, and how players can strategically build "
            "a balanced team to overcome different opponents while "
            "taking advantage of the strengths of each Pokémon type?"
        )
    ]

    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Response timing")
    print("=" * 60)

    for label, question in questions:

        # Build messages list
        messages = [
            {
                "role": "user",
                "content": question
            }
        ]

        # Call Ollama
        response_text, elapsed = generate(messages)

        # Display results
        print(f"\n{label}")
        print(f"Question: {question}")
        print(f"Time: {elapsed:.2f} seconds")



# ── Experiment 4 (bonus): Temperature comparison ───────────────────────────


def experiment_4():
    """Same prompt, temperature 0.1 vs 1.0."""
    
    question = "Tell me a one-sentence fact about the ocean."

    print("\n" + "=" * 60)
    print("EXPERIMENT 4 (Bonus): Temperature comparison")
    print("=" * 60)

    for temp in [0.1, 1.0]:

        # Build messages list
        messages = [
            {
                "role": "user",
                "content": question
            }
        ]

        # Call Ollama with specified temperature
        response_text, elapsed = generate(
            messages, temperature=temp
        )

        # Display results
        print(f"\nTemperature: {temp}")
        print(f"Response: {response_text}")



# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    experiment_1()
    experiment_2()
    experiment_3()
    experiment_4()