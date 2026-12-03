import json
from typing import Dict, Any, List

from src.resolve_envelope import resolve_envelope_rules, evaluate_proposal
from src.rag import CupertinoRAG
from src.local_model import generate_report

class CupertinoComplianceAgent:
    def __init__(self, vectorstore_dir: str = 'data/vectorstore'):
        self.rag_engine = CupertinoRAG(vectorstore_dir=vectorstore_dir)

    @staticmethod
    def _format_local_report(
        math_results: Dict[str, Any],
        reason: str,
        precedent_error: str = None
    ) -> str:
        rows = [
            "| Parameter | Status | Allowable | Proposed | Legal Citation |",
            "|---|---|---:|---:|---|"
        ]
        failures = []
        for param, result in math_results.items():
            status = "PASS" if result['passed'] else "FAIL"
            rows.append(
                f"| {param} | {status} | {result['allowed_limit']} "
                f"| {result['proposed']} | {result['citation']} |"
            )
            if not result['passed']:
                failures.append(
                    f"- **{param}** fails: proposed {result['proposed']} "
                    f"{result['comparison']} allowable {result['allowed_limit']}."
                )

        if not math_results:
            rows.append("| No evaluated parameters | N/A | N/A | N/A | N/A |")

        report = [
            "# Zoning Compliance Audit",
            f"> Deterministic-only report. Local model unavailable: {reason}",
            "",
            "## Executive summary",
            *rows,
            "",
            "## Findings",
            *(failures or ["No zoning-rule failures were identified in the submitted parameters."]),
        ]
        if precedent_error:
            report.extend([
                "",
                f"> Precedent retrieval is unavailable: {precedent_error}"
            ])
        report.extend([
            "",
            "This report reflects only the rules and citations currently present in the zoning graph."
        ])
        return "\n".join(report)

    def run_compliance_audit(self,
                             district_code: str,
                             proposal: Dict[str, float],
                             overlays: List[str] = None,
                             specific_plans: List[str] = None) -> str:
        # 1. Resolve and Evaluate Deterministic Zoning Boundaries
        envelope = resolve_envelope_rules(district_code, overlays, specific_plans)
        math_results = evaluate_proposal(proposal, envelope)

        # 2. Extract Keywords for RAG Precedent Search based on failed parameters or districts
        failed_params = [param for param, result in math_results.items() if not result['passed']]
        query_keywords = f"{district_code} " + " ".join(failed_params)

        # Retrieve up to 2 context matches from RAG
        try:
            retrieved_docs = self.rag_engine.retrieve_precedents(query_keywords, k=2)
            precedent_context = "\n".join([
                f"[Precedent Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}"
                for doc, _ in retrieved_docs
            ])
        except Exception as e:
            precedent_context = f"No historical precedent index loaded yet or error encountered: {str(e)}"
            precedent_error = str(e)
        else:
            precedent_error = None

        # 3. Create a grounded prompt from the deterministic rule-graph results.
        prompt = f'''You are the Cupertino Permit Compliance Assistant. Generate a structured zoning audit report based on verified calculations and qualitative planning precedents.

=== MATHEMATICAL RULES EVALUATION ===
{json.dumps(math_results, indent=2)}

=== HISTORICAL PRECEDENTS & PLANNING CONTEXT ===
{precedent_context}

=== REPORT INSTRUCTIONS ===
Construct a professional compliance report for the applicant:
1. Start with an executive summary table showing Parameter, Status (PASS or FAIL), Allowable, Proposed, and Legal Citation.
2. Discuss any failures. Highlight historical precedent recommendations (such as moving setbacks to meet guidelines or seeking variances based on past staff reports).
3. Keep the mathematical rules as absolute facts; do not hallucinate or alter any numeric limits.
'''

        # 4. Generate the report locally with the merged Deletion-Tuned model.
        try:
            return generate_report(prompt)
        except Exception as e:
            return self._format_local_report(
                math_results,
                str(e),
                precedent_error
            )
