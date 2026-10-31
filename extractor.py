import os
import requests
from dotenv import load_dotenv
import json

# Load environment variables securely
load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")

# Target repository ( OWNER = "django", REPO = "django" , OWNER = "scikit-learn", REPO = "scikit-learn")
OWNER = "pandas-dev"
REPO = "pandas"
BASE_URL = f"https://api.github.com/repos/{OWNER}/{REPO}/pulls"

def test_api_connection():
    headers = {
        "Authorization": f"Bearer {GITHUB_TOKEN}",
        "Accept": "application/vnd.github.v3+json"
    }
    # Request completed PRs, maximum 100 per page
    params = {
        "state": "closed",
        "per_page": 100,
        "page": 1
    }
    
    print(f"Establishing connection to GitHub API for {OWNER}/{REPO}...")
    response = requests.get(BASE_URL, headers=headers, params=params)
    
    if response.status_code == 200:
        prs = response.json()
        print(f"\nSuccess! Fetched {len(prs)} pull requests.")
        
        # Extract and print a clean summary of the very first PR
        sample = prs[0]
        summary = {
            "pr_number": sample.get("number"),
            "title": sample.get("title"),
            "author": sample.get("user", {}).get("login"),
            "created_at": sample.get("created_at"),
            "merged_at": sample.get("merged_at"),
            "state": sample.get("state")
        }
        print("\nSample PR Data:")
        print(json.dumps(summary, indent=2))
        return True
    else:
        print(f"\nError {response.status_code}: {response.text}")
        print("Please check your .env file and GitHub token permissions.")
        return False

if __name__ == "__main__":
    test_api_connection()