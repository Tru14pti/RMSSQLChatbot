"""
Entry point — single question mode.

Usage:
    python run_chatbot.py <session_id> <model_name> "<question>"

Example:
    python run_chatbot.py session_001 gpt-4o "How many employees are there?"
"""
import sys
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from config.loader import load_config
from chatbot.chain import ask


def main():
    if len(sys.argv) != 4:
        print("Usage: python run_chatbot.py <session_id> <model_name> '<question>'")
        sys.exit(1)

    session_id, model_name, question = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg    = load_config()
    answer = ask(cfg, model_name, session_id, question)
    print(answer)


if __name__ == "__main__":
    main()