
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder
)

from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader


# ==================================================
# 1. ENVIRONMENT SETUP
# ==================================================


# Get the current Python file's directory
BASE_DIR = Path(__file__).resolve().parent

# Move one level up to AI Training folder
PROJECT_DIR = BASE_DIR.parent

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.3,
    max_output_tokens=1000
)


# ==================================================
# 2. BASIC LCEL CHAIN
# prompt -> model -> parser
# ==================================================

basic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{question}")
])

basic_chain = basic_prompt | llm | StrOutputParser()

# Test basic chain
basic_response = basic_chain.invoke({
    "question": "What is Retrieval Augmented Generation?"
})

print("\nBASIC LCEL RESPONSE:")
print(basic_response)


# ==================================================
# 3. LOAD DOCUMENTS
# ==================================================

def load_documents():

    documents = []

    docs_folder = BASE_DIR

    if not docs_folder.exists():
        raise FileNotFoundError("docs folder not found!")

    for file_path in docs_folder.iterdir():

        if file_path.suffix.lower() == ".pdf":

            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())

        elif file_path.suffix.lower() == ".txt":

            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )

            documents.extend(loader.load())

    if not documents:
        raise ValueError("No PDF or TXT documents found!")

    return documents


documents = load_documents()

print("\nDocuments loaded:", len(documents))


# ==================================================
# 4. SPLIT DOCUMENTS INTO CHUNKS
# ==================================================

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)

chunks = text_splitter.split_documents(documents)

print("Total chunks:", len(chunks))


# Prepare document context
document_context = "\n\n".join(
    [
        f"Source: {chunk.metadata.get('source', 'Unknown')}\n"
        f"Content: {chunk.page_content}"
        for chunk in chunks
    ]
)


# ==================================================
# 5. PYDANTIC OUTPUT SCHEMA
# ==================================================

class SummaryOutput(BaseModel):

    title: str = Field(
        description="Short title of the answer"
    )

    key_points: list[str] = Field(
        description="Important points from the documents"
    )

    sentiment: Literal[
        "positive",
        "neutral",
        "negative"
    ] = Field(
        description="Overall sentiment of the discussed content"
    )


# Ask Gemini to return structured Pydantic output
structured_llm = llm.with_structured_output(
    SummaryOutput,
    method="json_schema"
)


# ==================================================
# 6. CONVERSATIONAL PROMPT
# ==================================================

conversation_prompt = ChatPromptTemplate.from_messages([

    (
        "system",
        """
        You are an intelligent document assistant.

        Answer using only the provided document context.

        Do not invent information.

        If information is missing, clearly mention that
        it is not available in the documents.

        Consider previous conversation history when
        answering follow-up questions.

        Return:
        - title
        - key_points
        - sentiment

        Document Context:
        {context}
        """
    ),

    MessagesPlaceholder(variable_name="history"),

    ("human", "{question}")
])


# ==================================================
# 7. CONVERSATION HISTORY STORAGE
# ==================================================

# Stores separate histories for different sessions
store = {}


def get_session_history(session_id: str):

    if session_id not in store:

        store[session_id] = InMemoryChatMessageHistory()

    return store[session_id]


# ==================================================
# 8. FORMAT STRUCTURED OUTPUT FOR MEMORY
# ==================================================

def prepare_output(result):

    return {
        # Text representation saved in chat history
        "history_text": result.model_dump_json(),

        # Actual validated Pydantic object
        "structured_output": result
    }


# ==================================================
# 9. BUILD STRUCTURED LCEL CHAIN
# prompt -> structured model -> output formatter
# ==================================================

structured_chain = (
    conversation_prompt
    | structured_llm
    | RunnableLambda(prepare_output)
)


# ==================================================
# 10. ADD RUNNABLE WITH MESSAGE HISTORY
# ==================================================

chain_with_history = RunnableWithMessageHistory(

    structured_chain,

    get_session_history,

    input_messages_key="question",

    history_messages_key="history",

    output_messages_key="history_text"
)


# ==================================================
# 11. TEST THREE CONVERSATION TURNS
# ==================================================

session_config = {
    "configurable": {
        "session_id": "employee_session_001"
    }
}

questions = [

    "What paid leave benefits do employees receive?",

    "How many of those unused leaves can be carried forward?",

    "Does that carry-forward limit also apply to sick leaves?"

]


for turn, question in enumerate(questions, start=1):

    print(f"\n========== TURN {turn} ==========")

    print("USER:", question)

    # Invoke chain with the same session ID
    result = chain_with_history.invoke(

        {
            "question": question,
            "context": document_context
        },

        config=session_config
    )

    # Retrieve Pydantic object
    output = result["structured_output"]

    print("\nAI RESPONSE:")

    print(output.model_dump_json(indent=2))


# ==================================================
# 12. VERIFY CONVERSATION MEMORY
# ==================================================

history = get_session_history("employee_session_001")

print("\n========== CONVERSATION HISTORY ==========")

for message in history.messages:

    print(f"\n{message.type.upper()}:")
    print(message.content)

print("\nTotal messages stored:", len(history.messages))


# ==========================================
# INTERACTIVE CONVERSATION
# ==========================================

session_config = {
    "configurable": {
        "session_id": "employee_session_001"
    }
}

print("\n================================")
print("   DOCUMENT CHATBOT STARTED")
print("================================")
print("Ask questions about your company policy.")
print("Type 'exit' to stop.\n")

while True:

    # Get question from user
    question = input("You: ")

    if question.lower().strip() == "exit":
        print("Chat ended!")
        break

    # Invoke chain with conversation history
    result = chain_with_history.invoke(
        {
            "question": question,
            "context": document_context
        },
        config=session_config
    )

    # Extract structured Pydantic response
    output = result["structured_output"]

    print("\nAI Response:")
    print(output.model_dump_json(indent=2))
    print("\n" + "-" * 50)