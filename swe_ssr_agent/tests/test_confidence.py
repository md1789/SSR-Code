from swe_ssr_agent.ssr.confidence import heuristic_confidence, select_weakest_step
from swe_ssr_agent.ssr.schemas import ConfidenceScore, ResolveAnswer, SocraticStep


def test_confidence_aggregation_high_agreement():
    step = SocraticStep(
        step_id=2,
        sub_question="What concrete edit should fix the bug?",
        sub_answer="Change return a - b to return a + b.",
        files_referenced=["calculator.py"],
        symbols_referenced=["add"],
        patch_relevance="edit",
    )
    refs = [
        ResolveAnswer("Change return a - b to return a + b.", 0.9),
        ResolveAnswer("Use return a + b in calculator.py::add.", 0.8),
        ResolveAnswer("The add function should sum operands with a + b.", 0.85),
    ]

    score = heuristic_confidence(step, refs)

    assert score.step_id == 2
    assert score.confidence > 0.5
    assert score.agreement_count >= 1
    assert score.dominant_reference_answer


def test_select_weakest_step():
    scores = [
        ConfidenceScore(0, 0.9, 3, 0, 0.9, "a", [], False, ""),
        ConfidenceScore(1, 0.2, 0, 3, 0.3, "b", [], True, ""),
        ConfidenceScore(2, 0.5, 1, 2, 0.6, "c", [], True, ""),
    ]

    assert select_weakest_step(scores).step_id == 1
    assert select_weakest_step(scores, random_index=2).step_id == 2

