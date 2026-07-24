import unittest

from utils.json_utils import extract_json_value


class JsonUtilsTest(unittest.TestCase):
    def test_extracts_fenced_json(self):
        payload = """Before
```json
{"verdict": "True", "steps": ["ok"]}
```
After"""
        parsed = extract_json_value(payload)
        self.assertEqual(parsed["verdict"], "True")
        self.assertEqual(parsed["steps"], ["ok"])

    def test_extracts_raw_json_with_trailing_comma(self):
        payload = '{"premises": [{"statement": "a", "FOL": "A"},],}'
        parsed = extract_json_value(payload)
        self.assertEqual(parsed["premises"][0]["statement"], "a")

    def test_extracts_embedded_json_object(self):
        payload = 'The answer is {"plan": ["Step 1", "Step 2"]} thanks.'
        parsed = extract_json_value(payload)
        self.assertEqual(parsed["plan"][0], "Step 1")


if __name__ == "__main__":
    unittest.main()

