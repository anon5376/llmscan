import importlib.util
import pathlib
import unittest

_PATH = pathlib.Path(__file__).resolve().parents[1] / "docs" / "research" / "blind" / "validate_predictions.py"
_spec = importlib.util.spec_from_file_location("validate_predictions", _PATH)
vp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vp)


class ValidatePredictions(unittest.TestCase):
    def doc(self, **kw):
        p = {"id": "1a2b3c4d", "verdict": "insufficient-evidence", "confidence": 0.5}
        p.update(kw)
        return {"method": "m", "version": "0", "predictions": [p]}

    def test_minimal_ok(self):
        self.assertEqual(vp.validate(self.doc()), [])

    def test_full_ok(self):
        d = self.doc(verdict="watermark-evidence", confidence=0.9, channel=["weights"], localization={"a.weight": 0.7},
                     removed_path="removed/ckpt-1a2b3c4d", claims_removed=True)
        self.assertEqual(vp.validate(d), [])

    def test_rejects_bad_fields(self):
        self.assertTrue(vp.validate(self.doc(verdict="yes")))
        self.assertTrue(vp.validate(self.doc(confidence=1.5)))
        self.assertTrue(vp.validate(self.doc(channel=["header"])))
        self.assertTrue(vp.validate(self.doc(localization={"a": "high"})))
        self.assertTrue(vp.validate({"predictions": []}))

    def test_rejects_duplicates(self):
        d = self.doc()
        d["predictions"].append(dict(d["predictions"][0]))
        self.assertTrue(vp.validate(d))


if __name__ == "__main__":
    unittest.main()
