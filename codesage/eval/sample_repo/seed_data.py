# One-off script with no functions or classes — exercises the whole-file
# fallback chunk in the chunker (files with no clean AST boundaries).
import json

DEFAULT_USERS = [
    {"username": "alice", "salt": "abc123"},
    {"username": "bob", "salt": "def456"},
]

with open("seed.json", "w") as f:
    json.dump(DEFAULT_USERS, f)

print(f"Seeded {len(DEFAULT_USERS)} users")
