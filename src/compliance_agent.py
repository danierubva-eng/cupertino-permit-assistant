import json
from typing import Dict, Any, List
from google import genai
from google.colab import userdata

from src.resolve_envelope import resolve_envelope_rules, evaluate_proposal
from src.rag import CupertinoRAG

class CupertinoComplianceAgent:
    def __init__(self, vectorstore_dir: str = 'data/vectorstore'):
        self.rag_engine = CupertinoRAG(vectorstore_dir=vectorstore_dir)

        # Initialize GenAI Client securely using Google Colab Secrets
        try:
            api_key = userdata.get('GOOGLE_API_KEY')
            self.client = genai.Client(api_key=api_key)
        except Exception:
            self.client = None
            print("WARNING: GOOGLE_API_KEY secret not found in Google Colab Secrets. LLM generation will be unavailable.")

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
                f"[Precedent Source: {doc.metadata['source']}]\n{doc.page_content}"
                for doc, _ in retrieved_docs
            ])
        except Exception as e:
            precedent_context = f"No historical precedent index loaded yet or error encountered: {str(e)}"

        # 3. Create Grounded Prompt representing the Core Rule-Graph Engine outputs (Using escaped triple single-quotes)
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

        # 4. Generate Audit Report utilizing Gemini
        if not self.client:
            return f"[Mock Report Mode - No API Key Provided]\n\nPROMPT CONTENT SENT TO ENGINE:\n{prompt}"

        try:
            response = self.client.models.generate_content(
                model='gemini-2.5-flash-lite',
                contents=prompt,
            )
            return response.text
        except Exception as e:
            return f"Error generating report with Gemini: {str(e)}\n\nPrompt:\n{prompt}"
