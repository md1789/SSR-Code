import json

from swe_ssr_agent.ssr.schemas import Decomposition


def test_decomposition_schema_validation():
    payload = {
        "steps": [
            {
                "step_id": 0,
                "sub_question": "What is the user-visible bug?",
                "sub_answer": "The parser rejects blank-prefixed input.",
                "depends_on": [],
                "files_referenced": ["parser.py"],
                "symbols_referenced": ["parse"],
                "assumptions": ["Input should tolerate leading whitespace."],
                "patch_relevance": "diagnosis",
            }
        ]
    }

    decomposition = Decomposition.from_json_text(json.dumps(payload))

    assert len(decomposition.steps) == 1
    assert decomposition.steps[0].step_id == 0
    assert decomposition.steps[0].patch_relevance == "diagnosis"


def test_invalid_patch_relevance_falls_back_to_other():
    payload = {
        "steps": [
            {
                "step_id": 1,
                "sub_question": "What is the risk?",
                "sub_answer": "Regression risk is low.",
                "patch_relevance": "unsupported",
            }
        ]
    }

    decomposition = Decomposition.from_json_text(json.dumps(payload))

    assert decomposition.steps[0].patch_relevance == "other"

