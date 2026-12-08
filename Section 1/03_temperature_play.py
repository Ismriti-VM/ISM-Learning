
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

api_key = os.getenv("GOOGLE_API_KEY")

# Initialize Gemini client
client = genai.Client(api_key=api_key)

# Same prompt for both experiments
prompt = "Give me a creative name for an AI startup."

# Experiment 1: Low temperature
response_low = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(
        temperature=0.1,
        max_output_tokens=100
    )
)

print("\n--- LOW TEMPERATURE (0.1) ---")
print(response_low.text)


# Experiment 2: High temperature
response_high = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt,
    config=types.GenerateContentConfig(
        temperature=1.5,
        max_output_tokens=100
    )
)

print("\n--- HIGH TEMPERATURE (1.5) ---")
print(response_high.text)