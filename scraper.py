import requests

# 1. The Target: The Help Center URL we want to analyze
# We are using a public GitHub help page as our test subject
target_url = "https://docs.github.com/en/get-started/start-your-journey/about-github-and-git"

# 2. The PM Hack: Prepend the Jina Reader API to the URL
jina_api_url = f"https://r.jina.ai/{target_url}"

print(f"Reaching out to extract text from: {target_url}...")

# 3. Execution: Send the request to the internet
response = requests.get(jina_api_url)

# 4. Validation: Check if it worked and print a snippet
if response.status_code == 200:
    print("\n✅ Success! The webpage has been converted to clean text.")
    print("-" * 50)
    print("Here is a sneak peek (first 500 characters) of what we grabbed:\n")
    print(response.text[:500])
else:
    print(f"❌ Something went wrong. Error code: {response.status_code}")