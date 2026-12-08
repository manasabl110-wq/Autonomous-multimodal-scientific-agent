import json
from pathlib import Path
from autosci.agents.critic_agent import CriticAgent

path = Path("outputs/experiments/H5/record.json")
record = json.loads(path.read_text(encoding="utf-8"))

result = CriticAgent().review(record)

print(json.dumps(result, indent=2))
