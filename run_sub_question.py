"""
Entry point — sub-question decomposition mode.
Best for complex, multi-part questions.

Usage:
    python run_sub_question.py <session_id> <model_name> "<question>"

Example:
    python run_sub_question.py session_001 gpt-4o \
        "How many offshore employees are there and which ones work in Sales?"
"""
import sys
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from config.loader import load_config
from chatbot.sub_question_chain import ask_with_sub_questions


def main():
    if len(sys.argv) != 4:
        print("Usage: python run_sub_question.py <session_id> <model_name> '<question>'")
        sys.exit(1)

    session_id, model_name, question = sys.argv[1], sys.argv[2], sys.argv[3]
    cfg    = load_config()
    answer = ask_with_sub_questions(cfg, model_name, session_id, question)
    print(answer)


if __name__ == "__main__":
    main()