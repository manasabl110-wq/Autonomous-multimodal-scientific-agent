"""Command-line demo of the Member 3 pipeline.

Examples:
    python scripts/run_member3_demo.py --offline
    python scripts/run_member3_demo.py --hypothesis "Drug A lowers blood pressure more than placebo."
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autosci.code_execution import CodeGenerator, ExperimentRunner, OfflineTemplateGenerator
from autosci.models import Hypothesis

parser = argparse.ArgumentParser(description="Run one hypothesis through generate -> validate -> Docker.")
parser.add_argument("--hypothesis", default="Group B has a higher mean score than group A.")
parser.add_argument("--offline", action="store_true", help="Use a fixed template instead of Gemini.")
args = parser.parse_args()

generator = OfflineTemplateGenerator() if args.offline else CodeGenerator()
runner = ExperimentRunner(generator=generator)
record = runner.run_hypothesis(Hypothesis(id="H1", statement=args.hypothesis))

print(f"\nStatus : {record.status.value}")
if record.error:
    print(f"Error  : {record.error}")
if record.final_results:
    print("Results:", json.dumps(record.final_results, indent=2))
print(f"Saved  : {record.output_dir}")
