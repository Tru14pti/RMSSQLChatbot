"""
Upload few-shot SQL examples to Pinecone.
Each example is a question + SQL query pair that the chatbot
uses as a reference during inference.

Usage:
    python run_ingestion.py
"""
import os
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings
from langchain.schema import Document

# --- Example bank ---
# Add or update examples here. The chatbot retrieves the closest
# matching example at query time using semantic similarity.
EXAMPLES = [
    {
        "question": "Share me the list of resource with project management skills",
        "Sqlquery": """SELECT DISTINCT E.EmployeeName FROM resource.Employee E
                       INNER JOIN resource.EmployeeTechSkills ETS ON E.id=ETS.EmployeeId
                       INNER JOIN master.Skill S ON S.id=ETS.SkillId
                       WHERE (S.Skill LIKE '%project management%'
                           OR S.Skill LIKE '%projectmanagement%')
                       AND E.IsActive=1 AND E.IsDeleted=0
                       AND E.EmployeeStatusId IN (1,3)""",
    },
    {
        "question": "Unallocated Sr. resource with RPA experience",
        "Sqlquery": """SELECT DISTINCT e.EmployeeName FROM resource.Employee E
                       INNER JOIN resource.EmployeeProject EP ON E.id=EP.EmployeeId
                       WHERE (EP.AllocatedPercentage=0.00 OR EP.AllocatedPercentage IS NULL)
                       AND E.EmployeeName NOT IN (
                           SELECT DISTINCT e.EmployeeName FROM resource.Employee e
                           INNER JOIN resource.EmployeeProject ep ON e.Id=ep.EmployeeId
                           WHERE ep.BillablePercentage>0.00 AND ep.Status='Approved'
                           AND ep.IsActive=1 AND ep.IsDeleted=0
                       )
                       AND E.IsActive=1 AND E.IsDeleted=0
                       AND EP.IsActive=1 AND EP.IsDeleted=0
                       AND EmployeeStatusId NOT IN (2)""",
    },
    {
        "question": "Resource allocated less than 80%",
        "Sqlquery": """SELECT E.EmployeeName, E.Location FROM resource.Employee E
                       INNER JOIN resource.EmployeeProject EP ON E.id=EP.EmployeeId
                       WHERE EP.AllocatedPercentage<80.00
                       AND E.IsActive=1 AND E.IsDeleted=0
                       AND EP.IsActive=1 AND EP.IsDeleted=0
                       GROUP BY E.Location, E.EmployeeName""",
    },
]


def upload_examples(index_name: str):
    embeddings  = OpenAIEmbeddings(show_progress_bar=True)
    vectorstore = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    documents = [
        Document(
            page_content=ex["question"],
            metadata={"question": ex["question"], "Sqlquery": ex["Sqlquery"]},
        )
        for ex in EXAMPLES
    ]

    vectorstore.add_documents(documents)
    print(f"Uploaded {len(documents)} examples to index '{index_name}'.")