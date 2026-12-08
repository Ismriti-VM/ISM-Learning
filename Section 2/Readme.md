# The objective is to build a chatbot that can:
 1. Read a collection of PDF or text documents.
 2. Split documents into smaller chunks.
 3. Accept questions from the user.
 4. Remember previous conversations using RunnableWithMessageHistory.
 5. Use LCEL to connect prompts, models and output parsers.
 6. Return structured, validated Pydantic output using with_structured_output().
