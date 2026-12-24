"""Retrieve relevant chunks, then ask the model to answer from them."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from src.prompt import SYSTEM_PROMPT


def build_answerer(retriever, llm):
    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
    chain = prompt | llm | StrOutputParser()

    def answer(question: str) -> dict:
        docs = retriever.invoke(question)
        if not docs:
            return {"answer": "I couldn't find anything about that in the documents.", "sources": []}
        context = "\n\n".join(d.page_content for d in docs)
        sources = []
        for d in docs:
            label = f"{d.metadata.get('source', '?')}, p. {int(d.metadata.get('page', 0))}"
            if label not in sources:
                sources.append(label)
        return {"answer": chain.invoke({"context": context, "question": question}), "sources": sources}

    return answer
