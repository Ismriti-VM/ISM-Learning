
import os
import json
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# Initialize the model
llm = ChatOpenAI(
    model="gemini-3.5-flash-lite",
    temperature=0
)

# Define the system and user prompt
# ChatPromptTemplate This allows us to define reusable system and user prompts.
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        You are an information extraction assistant.

        Extract the person's name, age and profession.

        Return ONLY valid JSON.
        Do not include markdown or additional explanations.

        Use null if any information is missing.

        Expected JSON format:
        {{
            "name": "string or null",
            "age": "integer or null",
            "profession": "string or null"
        }}
        """
    ),
    #Dynamic input- {input_text} is a placeholder. We supply its value when invoking the
    (
        "human",
        "Extract information from this text: {input_text}"
    )
])

# Create a chain by connecting the prompt and model
# LCEL pipe operator
# ```
# The pipe operator connects two Runnable components:
# ChatPromptTemplate

# Formats system and user messages

# ChatOpenAI

# Sends messages to the LLM

# AIMessage

# Contains the generated JSON string
# ```
chain = prompt | llm

# Input text
user_text = """
My name is Rahul. I am 25 years old and work as a
Software Engineer at a technology company.
"""

# Invoke the chain
response = chain.invoke({
    "input_text": user_text
})

# Convert the JSON string into a Python dictionary
# JSON parsing result = json.loads(response.content)

# The model returns text, even if that text represents JSON.

# json.loads() converts that JSON string into a Python dictionary.

# Important: Prompt instructions alone do not guarantee valid JSON. For production use, consider structured output with a schema and validation.
result = json.loads(response.content)

print("Structured Output:")
print(result)

# Access individual fields
print("Name:", result["name"])
print("Age:", result["age"])
print("Profession:", result["profession"])