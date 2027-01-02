import json
from concurrent.futures import ThreadPoolExecutor

import openai
import requests
from jsonschema import validate


class JSONConstrainedMixin:
    json_schema = json.dumps(
        {
            "type": "object",
            "properties": {
                "name": {"type": "string", "pattern": "^[\\w]+$"},
                "population": {"type": "integer"},
            },
            "required": ["name", "population"],
            "additionalProperties": False,
        }
    )

    def _assert_json_output(self, text, json_schema):
        def unique_object(pairs):
            obj = {}
            for key, value in pairs:
                self.assertNotIn(key, obj, f"Duplicate JSON key: {key!r}")
                obj[key] = value
            return obj

        obj = json.loads(text, object_pairs_hook=unique_object)
        validate(instance=obj, schema=json.loads(json_schema))

    def _run_decode_json(
        self, json_schema, return_logprob=False, top_logprobs_num=0, n=1
    ):
        payload = {
            "text": (
                "Introduce the capital of France. Return in a JSON format. The JSON Schema is: "
                + json.dumps(json_schema)
            ),
            "sampling_params": {
                "temperature": 0 if n == 1 else 0.5,
                "max_new_tokens": 128,
                "n": n,
                "stop_token_ids": [119690],
                "json_schema": json_schema,
            },
            "stream": False,
            "return_logprob": return_logprob,
            "top_logprobs_num": top_logprobs_num,
            "logprob_start_len": 0,
        }
        response = requests.post(self.base_url + "/generate", json=payload)
        ret = response.json()
        print(json.dumps(ret))
        print("=" * 100)

        self.assertEqual(response.status_code, 200, ret)
        self.assertIsInstance(ret, dict)
        self.assertIsInstance(ret.get("text"), str, ret)
        finish = ret["meta_info"]["finish_reason"]
        self.assertIn(finish["type"], ("stop", "length"), finish)
        if finish["type"] == "stop":
            # This request sets stop token IDs, but no stop strings or regexes.
            self.assertNotIsInstance(finish.get("matched"), str, finish)
        if json_schema:
            self._assert_json_output(ret["text"], json_schema)
        return payload

    def test_json_generate(self):
        self._run_decode_json(json_schema=self.json_schema)

    def test_json_invalid(self):
        # Keep the prompt and all other parameters identical to the valid request.
        payload = self._run_decode_json(json_schema=self.json_schema)
        payload["sampling_params"]["json_schema"] = "INVALID"
        response = requests.post(self.base_url + "/generate", json=payload)
        self.assertEqual(response.status_code, 400, response.text)
        message = response.json()["error"]["message"]
        self.assertIsInstance(message, str)
        self.assertTrue(message.strip())

    def test_json_openai(self):
        client = openai.Client(api_key="EMPTY", base_url=f"{self.base_url}/v1")

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a helpful AI assistant"},
                {
                    "role": "user",
                    "content": "Introduce the capital of France. Return in a JSON format. "
                    "The JSON Schema is: " + json.dumps(self.json_schema),
                },
            ],
            temperature=0,
            max_tokens=128,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "foo", "schema": json.loads(self.json_schema)},
            },
        )
        self._assert_json_output(response.choices[0].message.content, self.json_schema)

    def test_mix_json_and_other(self):
        json_schemas = [None, None, self.json_schema, self.json_schema] * 10

        with ThreadPoolExecutor(len(json_schemas)) as executor:
            list(executor.map(self._run_decode_json, json_schemas))
