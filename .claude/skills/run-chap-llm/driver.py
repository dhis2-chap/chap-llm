"""Drive the chap_llm pipeline up to the prompt: adapter -> facts -> prompt (no LLM call).

Usage (from the repo root):
  uv run python .claude/skills/run-chap-llm/driver.py [INPUT] [--type evaluation|xai]
      [--audience A] [--show facts|system|user|all]
Defaults: evaluation on tests/data/eval.nc, epidemiologist, facts.
For xai, INPUT is a folder of seed_<n>.json files (default tests/data/xai/minimalist).
"""
import argparse
import json
from pathlib import Path

from chap_llm.adapter.evaluation import load_evaluation
from chap_llm.adapter.xai import load_xai
from chap_llm.contracts.audience import validate_audience
from chap_llm.facts import build_evaluation_facts
from chap_llm.facts.xai import build_xai_facts
from chap_llm.prompt import build_prompt

XAI_DATA = Path("tests/data/xai")
# the dataset each committed XAI example was run on (for the segment periods)
XAI_DATASETS = {
    "minimalist": XAI_DATA / "laos_subset.csv",
    "multistep": XAI_DATA / "lao_admin1_monthly_names_bokeo.csv",
}

p = argparse.ArgumentParser()
p.add_argument("input", nargs="?")
p.add_argument("--type", choices=["evaluation", "xai"], default="evaluation")
p.add_argument("--audience", default="epidemiologist")
p.add_argument("--show", choices=["facts", "system", "user", "all"], default="facts")
a = p.parse_args()

aud = validate_audience(a.audience)
if a.type == "evaluation":
    source = Path(a.input or "tests/data/eval.nc")
    result = load_evaluation(source)
    facts = build_evaluation_facts(result, aud)
    about = f"locations={len(result.locations)}"
else:
    source = Path(a.input or XAI_DATA / "minimalist")
    result = load_xai(source, dataset=XAI_DATASETS.get(source.name))
    facts = build_xai_facts(result, aud)
    about = f"location={result.location} seeds={len(result.runs)}"
system, user = build_prompt(facts, aud, result_type=a.type)
print(f"# {source} type={a.type} audience={aud} model={result.model_name} {about}")
if a.show in ("facts", "all"):
    print(json.dumps(facts, indent=2, ensure_ascii=False))
if a.show in ("system", "all"):
    print("--- SYSTEM ---\n" + system)
if a.show in ("user", "all"):
    print("--- USER ---\n" + user)
print(f"OK system={len(system)} chars user={len(user)} chars")
