import os
from dotenv import load_dotenv
import requests

load_dotenv(override=True)

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")

print(f"Connecting to: {base_url}")
print(f"Using Key: {api_key[:5]}...")

try:
    # Most OpenAI-compatible proxies have a /models endpoint
    url = f"{base_url}/models".replace("/chat/completions", "")
    if url.endswith("//models"): url = url.replace("//models", "/models")
    
    headers = {"Authorization": f"Bearer {api_key}"}
    response = requests.get(url, headers=headers, timeout=10)
    
    if response.status_code == 200:
        data = response.json()
        print("\nSUCCESS! Here are the available models:\n")
        found_gemini = False
        for model in data.get('data', []):
            mid = model['id']
            if "gemini" in mid.lower():
                print(f" -> FOUND GEMINI: {mid}")
                found_gemini = True
            elif "gpt" in mid.lower():
                print(f"    (GPT): {mid}")
        
        if not found_gemini:
            print("\nWARNING: No 'gemini' models found in the list. The proxy might not support it!")
    else:
        print(f"\nError {response.status_code}: {response.text}")

except Exception as e:
    print(f"\nConnection failed: {e}")