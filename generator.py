import requests
from groq import Groq
import json

# 1. SETUP: Authenticate with your Free Tier Groq Key
GROQ_API_KEY = "GROQ_API_KEY"
client = Groq(api_key=GROQ_API_KEY)

# 2. INGESTION: Grab the markdown from the URL
target_url = "https://docs.github.com/en/get-started/start-your-journey/about-github-and-git"
jina_api_url = f"https://r.jina.ai/{target_url}"

print("1. Fetching documentation from the web...")
response = requests.get(jina_api_url)
raw_markdown = response.text

# 3. PROMPT ENGINEERING: Give the LLM its product requirements
system_instruction = """
You are an expert Technical Product Manager. Your job is to read the provided product documentation and map out its feature hierarchy. 
Output a strictly structured JSON array of objects. 
Extract the data into exactly 3 layers:
- Layer 1: Major Module / Category
- Layer 2: Feature
- Layer 3: Sub-feature / Detail

Format the output EXACTLY like this example, and return ONLY valid JSON:
[
  {
    "Layer 1": "Module Name",
    "Layer 2": "Feature Name",
    "Layer 3": "Sub-feature description"
  }
]
"""

print("2. Sending text to Groq AI for structural analysis...")

# 4. EXECUTION: Send the prompt and the scraped text to the LLM
prompt = f"{system_instruction}\n\nHere is the documentation:\n{raw_markdown}"

# We use 'llama3-8b-8192' model and force JSON output
chat_completion = client.chat.completions.create(
    messages=[
        {"role": "system", "content": "You are a helpful assistant that outputs strictly in JSON."},
        {"role": "user", "content": prompt}
    ],
    model="llama-3.1-8b-instant",
    temperature=0.1, # Low temperature means less hallucination
    response_format={"type": "json_object"},
)

# 5. DELIVERY: Save the AI's output to a file
output_data = json.loads(chat_completion.choices[0].message.content.strip())

with open("aviso_features.json", "w") as f:
    json.dump(output_data, f, indent=4)

print("✅ Success! The AI has processed the text. Open 'aviso_features.json' to see the 3-layer hierarchy!")