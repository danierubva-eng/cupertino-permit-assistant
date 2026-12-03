import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any, List

DEFAULT_GRAPH_PATH = Path(__file__).resolve().parent.parent / "graph" / "zoning_graph.json"


@lru_cache(maxsize=8)
def load_zoning_graph(filepath: str = str(DEFAULT_GRAPH_PATH)) -> Dict[str, Any]:
    path = Path(filepath)
    if not path.is_absolute():
        path = DEFAULT_GRAPH_PATH.parent.parent / path
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def resolve_envelope_rules(district_code: str, overlays: List[str] = None, specific_plans: List[str] = None, graph_filepath: str = str(DEFAULT_GRAPH_PATH)) -> Dict[str, Any]:
    graph = load_zoning_graph(graph_filepath)
    if district_code not in graph["districts"]:
        raise ValueError(f"District {district_code} not found in the zoning graph.")
    resolved_rules = dict(graph["districts"][district_code]["rules"])
    citations = dict(graph["districts"][district_code]["citations"])
    if overlays:
        for overlay in overlays:
            if overlay in graph["overlays"]:
                modifications = graph["overlays"][overlay]["modifications"]
                for param, config in modifications.items():
                    if param in resolved_rules:
                        action = config["action"]
                        val = config["value"]
                        if action == "add":
                            resolved_rules[param] += val
                        elif action == "min_limit":
                            resolved_rules[param] = min(resolved_rules[param], val)
                        citations[param] = f"{citations[param]} + modified by {graph['overlays'][overlay]['citations'][param]}"
    if specific_plans:
        for plan in specific_plans:
            if plan in graph["specific_plans"]:
                overrides = graph["specific_plans"][plan]["overrides"]
                for param, val in overrides.items():
                    if param in resolved_rules:
                        resolved_rules[param] = val
                        citations[param] = graph["specific_plans"][plan]["citations"][param]
    return {
        "resolved_rules": resolved_rules,
        "citations": citations
    }

def evaluate_proposal(proposal: Dict[str, float], resolved_envelope: Dict[str, Any]) -> Dict[str, Any]:
    rules = resolved_envelope["resolved_rules"]
    citations = resolved_envelope["citations"]
    evaluation = {}
    for param, proposed_value in proposal.items():
        if param in rules:
            allowed_limit = rules[param]
            if "setback" in param:
                is_compliant = proposed_value >= allowed_limit
                comparison = ">="
            elif "height" in param or "coverage" in param:
                is_compliant = proposed_value <= allowed_limit
                comparison = "<="
            else:
                is_compliant = True
                comparison = "valid"
            evaluation[param] = {
                "proposed": proposed_value,
                "allowed_limit": allowed_limit,
                "comparison": comparison,
                "passed": is_compliant,
                "citation": citations[param]
            }
    return evaluation
