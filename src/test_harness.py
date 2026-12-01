import sys
from pathlib import Path
from src.resolve_envelope import resolve_envelope_rules, evaluate_proposal
from src.rag import CupertinoRAG

def run_integration_test():
    print("--- STEP 1: RESOLVING DETERMINISTIC RULES ---")
    envelope = resolve_envelope_rules(
        district_code='R1',
        overlays=['Hillside_Overlay'],
        specific_plans=['Heart_of_the_City']
    )
    proposal = {
        'max_building_height_ft': 40.0,
        'front_setback_ft': 25.0,
        'max_lot_coverage_percent': 38.0
    }
    evaluation = evaluate_proposal(proposal, envelope)
    assert evaluation['front_setback_ft']['passed'] is False, "Setback check logic error."
    assert evaluation['max_building_height_ft']['passed'] is True, "Specific Plan height override logic error."
    print("✅ Rule Resolution and Override Logic Passes Unit Tests!")

    print("\n--- STEP 2: VERIFYING LOCAL RAG ENGINE ---")
    rag = CupertinoRAG()
    matches = rag.retrieve_precedents("Stevens Creek", k=1)
    assert len(matches) > 0, "RAG failed to retrieve index documents."
    print(f"✅ RAG retrieval matches successfully. Nearest Precedent: {matches[0][0].metadata['source']}")

if __name__ == '__main__':
    run_integration_test()
