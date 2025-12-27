from google import genai

client = genai.Client(
    api_key=""
)

response = client.models.generate_content(
    model="models/gemini-2.5-flash-lite",
    contents="What is RAG?"
)

print(response.text)
