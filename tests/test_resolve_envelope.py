import json
import tempfile
import unittest
from pathlib import Path

from src.resolve_envelope import load_zoning_graph, resolve_envelope_rules


class ResolveEnvelopeTests(unittest.TestCase):
    def setUp(self):
        load_zoning_graph.cache_clear()

    def tearDown(self):
        load_zoning_graph.cache_clear()

    def test_graph_load_is_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            graph_path = Path(directory) / "graph.json"
            graph_path.write_text(json.dumps({"districts": {}}), encoding="utf-8")

            first = load_zoning_graph(str(graph_path))
            second = load_zoning_graph(str(graph_path))

        self.assertIs(first, second)
        self.assertEqual(1, load_zoning_graph.cache_info().hits)

    def test_unknown_overlays_and_plans_are_ignored(self):
        baseline = resolve_envelope_rules("R1")
        with_missing = resolve_envelope_rules(
            "R1",
            overlays=["not-a-real-overlay"],
            specific_plans=["not-a-real-plan"]
        )

        self.assertEqual(baseline, with_missing)

    def test_existing_overlay_and_plan_apply(self):
        result = resolve_envelope_rules(
            "R1",
            overlays=["Hillside_Overlay"],
            specific_plans=["Heart_of_the_City"]
        )

        self.assertEqual(45.0, result["resolved_rules"]["max_building_height_ft"])
        self.assertEqual(30.0, result["resolved_rules"]["front_setback_ft"])


if __name__ == "__main__":
    unittest.main()
