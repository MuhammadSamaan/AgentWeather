"""Check the Groq connection: print the HTTP status and the available model IDs."""
import os

import requests
from dotenv import load_dotenv

load_dotenv()
key = os.environ.get("GROQ_API_KEY", "")
print("Key found in .env:", bool(key), "| length:", len(key))

response = requests.get("https://api.groq.com/openai/v1/models",
                        headers={"Authorization": f"Bearer {key}"}, timeout=30)
print("HTTP status:", response.status_code)
if response.ok:
    for model in sorted(m["id"] for m in response.json()["data"]):
        print("  ", model)
else:
    print(response.text[:300])