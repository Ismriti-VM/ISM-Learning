
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

# Locate and load the .env file
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

# Get Gemini API key
api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# Send prompt to Gemini
response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="Explain Python decorators in simple terms."
)

# Display response
print("\nGemini Response:")
print(response.text)