"""
Sub-question decomposition pipeline.
Breaks a complex question into sub-questions using LlamaIndex,
answers each with the SQL chatbot, then synthesises a final answer.
"""
import os
import logging
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from llama_index.question_gen.openai import OpenAIQuestionGenerator
from llama_index.core.tools import ToolMetadata
from llama_index.core import QueryBundle, Settings
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_openai import ChatOpenAI

from chatbot.chain import ask

logger = logging.getLogger(__name__)

TOOL_METADATA = ToolMetadata(
    name="Sub-Query",
    description="Contains employee and resource information from the company database.",
)

SUMMARY_PROMPT_TEMPLATE = """
Please summarise the following answers according to the original question.

QUESTION: {original_question}
ANSWERS:  {sub_answers}

SUMMARY:
"""


def generate_sub_questions(question: str, temperature: float = 0.2) -> list[str]:
    """Decompose a complex question into focused sub-questions."""
    Settings.llm = LlamaOpenAI(temperature=temperature, model="gpt-3.5-turbo")
    question_gen = OpenAIQuestionGenerator.from_defaults(llm=Settings.llm)
    sub_questions = question_gen.generate(
        tools=[TOOL_METADATA],
        query=QueryBundle(question),
    )
    return [sq.sub_question for sq in sub_questions]


def synthesise_answers(
    original_question: str,
    sub_answers: list[str],
    cfg: dict,
) -> str:
    """Combine sub-question answers into a single coherent response."""
    llm = ChatOpenAI(
        model="gpt-3.5-turbo",
        temperature=0.4,
        openai_api_key=cfg["openai_api_key"],
    )
    prompt = PromptTemplate(
        template=SUMMARY_PROMPT_TEMPLATE,
        input_variables=["original_question", "sub_answers"],
    )
    chain  = LLMChain(llm=llm, prompt=prompt, verbose=True)
    result = chain.invoke({
        "original_question": original_question,
        "sub_answers":       "\n".join(sub_answers),
    })
    return result["text"]


def ask_with_sub_questions(
    cfg: dict,
    model_name: str,
    session_id: str,
    question: str,
) -> str:
    """Full pipeline: decompose → answer each → synthesise."""
    sub_questions = generate_sub_questions(question)
    logger.info("Generated %d sub-questions", len(sub_questions))

    sub_answers = []
    for sub_q in sub_questions:
        logger.info("Answering sub-question: %s", sub_q)
        answer = ask(cfg, model_name, session_id, sub_q)
        sub_answers.append(answer)

    return synthesise_answers(question, sub_answers, cfg)