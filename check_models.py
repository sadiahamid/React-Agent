import json, os, urllib.request
from pathlib import Path

for line in (Path(__file__).parent / ".env").read_text().splitlines():
    if "=" in line and not line.startswith("#"):
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))

base = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/")
req = urllib.request.Request(
    base + "/models",
    headers={"Authorization": "Bearer " + os.getenv("LLM_API_KEY", ""),
             "User-Agent": "react-agent/1.0"},
)
try:
    data = json.load(urllib.request.urlopen(req, timeout=20))
    for m in data.get("data", []):
        print(m["id"])
except Exception as e:
    print("Error:", e)