"""Usage: python test.py reference.png questioned.png [url]"""
import sys
import requests

url = sys.argv[3] if len(sys.argv) > 3 else "http://localhost:9696/predict"
with open(sys.argv[1], "rb") as a, open(sys.argv[2], "rb") as b:
    r = requests.post(url, files={"reference": a, "questioned": b}, timeout=30)
print(r.status_code, r.json())
