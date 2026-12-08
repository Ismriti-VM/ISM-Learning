
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

# Load Gemini API key
load_dotenv()

# Initialize Gemini through LangChain
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.1,
    max_output_tokens=300
)

# Send a prompt
response = llm.invoke(
    "Explain Python decorators in simple terms."
)

# Print generated response
print("\nGemini Response:")
print(response.content)