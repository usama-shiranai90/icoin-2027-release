"""Regression checks for unit-sensitive registration selection and target withholding."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "prescribing"))
from bdmed_decisions import DEFER, amounts, packet, unique_registration


def sample(serial="10", strength="500 mg", generic="Ingredient A", form="Tablet"):
    return {"catalog_serial": serial, "catalog_brand": "Example", "catalog_form": form,
            "catalog_strength": strength, "catalog_generic": generic, "catalog_manufacturer": "Example maker"}


class RegistrationChecks(unittest.TestCase):
    def test_denominator_and_combination_order(self):
        self.assertEqual(amounts("0.1 g/5 ml"), amounts("20 mg/ml"))
        self.assertNotEqual(amounts("20 mg/g"), amounts("20 mg/ml"))
        self.assertNotEqual(amounts("20 mg/g"), amounts("20 mg"))
        self.assertNotEqual(amounts("0.1%"), amounts("1 mg/ml"))
        self.assertEqual(amounts("5 mg + 2 mg/5 ml"), amounts("1 mg/ml + 0.4 mg/ml"))
        self.assertNotEqual(amounts("5 mg + 2 mg"), amounts("2 mg + 5 mg"))
        self.assertIsNone(amounts("500 mg per unknown unit"))
        self.assertIsNone(amounts("2 mg/0 ml"))

    def test_model_cannot_pick_a_hidden_rival_or_incomplete_combination(self):
        query = {"brand": "Example", "form": "Tab", "strength": "0.5 g"}
        self.assertEqual(unique_registration(query, [sample()]), "10")
        self.assertEqual(unique_registration(query, [sample(), sample("11")]), DEFER)
        self.assertEqual(unique_registration(query, [sample(generic="A + B")]), DEFER)
        self.assertEqual(unique_registration(query, [sample(form="Capsule")]), DEFER)
        self.assertEqual(unique_registration(dict(query, strength=""), [sample()]), DEFER)
        self.assertEqual(unique_registration(dict(query, brand="Example XR"), [sample()]), DEFER)

    def test_packet_excludes_annotations(self):
        query = {"brand": "Example", "form": "Tablet", "strength": "500 mg", "expected": "hidden"}
        evidence = packet(query, [dict(sample(), expected="hidden")])
        self.assertNotIn("hidden", str(evidence))
        self.assertEqual(evidence["records"][0]["serial"], "10")

    def test_pending_independent_readings_never_enter_denominator(self):
        from benchmark_bdmed_rag import reviewed_cases

        with TemporaryDirectory() as tmp:
            panel = Path(tmp)
            (panel / "reviewer_A.csv").write_text(
                "item,recorded_brand,recorded_form,recorded_strength\nR01,Example,Tablet,500 mg\n")
            cases, key, pending = reviewed_cases(panel, None)
            self.assertEqual((cases, pending), ([], 1))
            header = key.read_text(encoding="utf-8-sig").splitlines()[0]
            key.write_text(header + "\nR01,supported,10,https://issuer.example/label,page 1,2020\n")
            cases, _, pending = reviewed_cases(panel, key)
            self.assertEqual((cases[0]["expected"]["serials"], pending), (["10"], 0))
            key.write_text(header + "\nR01,must_defer,10,https://issuer.example/label,page 1,2020\n")
            with self.assertRaises(ValueError):
                reviewed_cases(panel, key)

    def test_agreement_aligns_items_and_excludes_unfinished_readings(self):
        from benchmark_bdmed_rag import reading_agreement

        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            reference = folder / "key.csv"
            reference.write_text("item,status\nR1,supported\nR2,must_defer\nR3,pending\nR4,pending\n")
            (folder / "reviewer_A.csv").write_text("item,decision\nR1,supported\nR2,conflict\nR3,\nR4,\n")
            (folder / "reviewer_B.csv").write_text("item,decision\nR2,insufficient\nR3,\nR4,conflict\nR1,supported\n")
            result = reading_agreement(folder, reference)
            self.assertEqual((result["families"], result["both_read"], result["same_decision"]), (4, 2, 1))
            self.assertEqual(result["reference_status"]["pending"], 2)


if __name__ == "__main__":
    unittest.main()
