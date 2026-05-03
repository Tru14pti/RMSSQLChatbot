"""
Standard single-question SQL chatbot chain.
Uses Pinecone to retrieve the most relevant few-shot SQL example,
injects it into the prompt, then runs a LangChain SQL agent.
"""
import logging
import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.agent_toolkits import create_sql_agent
from langchain_community.agent_toolkits.sql.toolkit import SQLDatabaseToolkit
from langchain.prompts import ChatPromptTemplate, FewShotChatMessagePromptTemplate
from langchain_core.prompts import MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from pinecone.grpc import PineconeGRPC as Pinecone

from chatbot.session import MongoDBChatMessageHistory
from core.sql_database import MultiSchemaSQLDatabase

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a data analyst at a company interacting with users asking
questions about the company's database. Your tasks are:
1. Analyze the question using the database schema. REFRAME the question according
   to conversation history context.
2. Write an executable SQL query using LIKE for text searches where appropriate.
3. Execute the query and retrieve results.
4. Respond clearly, informatively, and without sensitive data.
5. If results are empty, respond: "Do not have data to fulfill this requirement."
6. "Resource" and "People" are aliases for "Employee".
7. Refer to few-shot examples provided in the prompt.
8. EmployeeStatusId: active=1, inactive=2, resigned/notice period=3, long leave=4.

Input: "{question}"
Conversation History: {history}
SQL query: "SQL Query here"

Execute the query and respond to the user.
"""

DB_SCHEMAS = ["resource", "project", "recruitment", "master"]


def _fetch_few_shot_example(vectorstore, question: str) -> list[dict]:
    """Retrieve the closest matching few-shot example from Pinecone."""
    retriever = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={"score_threshold": 0.7, "k": 1},
    )
    docs = retriever.invoke(question)
    if not docs:
        return []

    meta = docs[0].metadata
    return [{
        "question":  meta.get("question", ""),
        "SQLQuery":  meta.get("Sqlquery", meta.get("query", "")),
    }]


def build_chain(cfg: dict, model_name: str) -> RunnableWithMessageHistory:
    pc         = Pinecone(api_key=cfg["pinecone_api_key"])
    index      = pc.Index(cfg["pinecone_index_name"])
    embeddings = OpenAIEmbeddings()
    vectorstore = PineconeVectorStore(index_name=index, index=index, embedding=embeddings)

    llm = ChatOpenAI(
        model=model_name,
        temperature=cfg["temperature"],
        openai_api_key=cfg["openai_api_key"],
    )

    db      = MultiSchemaSQLDatabase.from_credentials(cfg, schemas=DB_SCHEMAS)
    toolkit = SQLDatabaseToolkit(db=db, llm=llm)
    agent   = create_sql_agent(
        llm,
        toolkit=toolkit,
        agent_type="openai-tools",
        agent_executor_kwargs={"handle_parsing_errors": True},
        verbose=True,
    )

    def get_chain_with_examples(question: str):
        examples       = _fetch_few_shot_example(vectorstore, question)
        example_prompt = ChatPromptTemplate.from_messages([
            ("human", "{question}\nSQLQuery:"),
            ("ai",    "{SQLQuery}"),
        ])
        few_shot = FewShotChatMessagePromptTemplate(
            example_prompt=example_prompt,
            examples=examples,
        )
        prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            few_shot,
            MessagesPlaceholder(variable_name="history"),
            ("human", "{question}"),
        ])
        return prompt | agent

    def get_session_history(session_id: str) -> MongoDBChatMessageHistory:
        return MongoDBChatMessageHistory(
            connection_string=cfg["mongodb_connection_string"],
            session_id=session_id,
            context_limit=cfg["context_limit"],
            database_name=cfg["mongodb_database_name"],
            collection_name=cfg["mongodb_collection_name"],
        )

    return vectorstore, get_chain_with_examples, get_session_history


def ask(cfg: dict, model_name: str, session_id: str, question: str) -> str:
    """Main entry point for a single question."""
    vectorstore, get_chain, get_history = build_chain(cfg, model_name)
    chain = get_chain(question)

    chain_with_history = RunnableWithMessageHistory(
        chain,
        get_history,
        input_messages_key="question",
        history_messages_key="history",
    )
    response = chain_with_history.invoke(
        {"question": question},
        config={"configurable": {"session_id": session_id}},
    )
    return response["output"]