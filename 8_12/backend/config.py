"""
Backend: Settings  (STARTER)
==============================
Copy your completed config.py from the Environment Management &
Configuration exercise here. No changes needed — it already reads
from environment variables.

TODO: Paste your config.py content here.
"""

# TODO: paste config.py here


import os


class Settings:
    """
    Central configuration class. All values read from environment variables.
    Import as: from config import settings
    """

    # TODO: Add each setting as a property or set them in __init__
    # Example for ollama_url:
    #   self.ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434")

    def __init__(self):
        # TODO: self.ollama_url   = ...
        # TODO: self.model_name   = ...
        # TODO: self.chroma_path  = ...
        # TODO: self.max_results  = int(...)
        # TODO: self.confidence_threshold = float(...)
        # TODO: self.debug        = os.environ.get("DEBUG", "false").lower() == "true"
        self.ollama_url: str= os.environ.get("OLLAMA_URL","http://localhost:11434")
        self.model_name: str=os.environ.get("MODEL_NAME","llama3.2:1b")
        self.chroma_path: str=os.environ.get("CHROMA_PATH","./rag_db")
        self.max_results: int = int(os.environ.get("MAX_RESULTS","3"))
        self.confidence_threshold: float=float(os.environ.get("CONFIDENCE_THRESHOLD","1"))
        self.debug: bool=os.environ.get("DEBUG","False").lower() =="true"

    def __repr__(self) -> str:
        """Print all settings for inspection."""
        # TODO: return a multi-line string showing each setting and its value
        return(
            f"Ollama URL: {self.ollama_url}\n"
            f"Model Name: {self.model_name}\n"
            f"Chroma Path: {self.chroma_path}\n"
            f"Max Results: {self.max_results}\n"
            f"Confidence Threshold: {self.confidence_threshold}\n"
            f"Debug: {self.debug}\n"
        )


# Module-level singleton — import this everywhere
settings = Settings()


if __name__ == "__main__":
    # TODO: print(settings) to verify the values are loaded correctly
    print(settings)