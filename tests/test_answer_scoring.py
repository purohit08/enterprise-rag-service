import pytest

from eval.run_answers import has_facts, is_correct, is_refusal, score


def test_every_fact_is_required():
    facts = [["trainium"], ["inferentia"]]
    assert has_facts("AWS uses Trainium and Inferentia [1].", facts)
    assert not has_facts("AWS uses Trainium [1].", facts)


def test_any_accepted_spelling_counts():
    assert has_facts("It was VS Code.", [["visual studio code", "vs code"]])


def test_a_wrong_claim_fails_even_if_the_fact_is_mentioned():
    question = {"facts": [["dlss 3"]], "reject": ["dlss 4 is the first"]}
    assert is_correct("DLSS 3 introduced it.", question)
    assert not is_correct("DLSS 4 is the first; it refines DLSS 3.", question)


@pytest.mark.parametrize(
    "answer",
    [
        "I don't know.",
        "The context does not mention the CEO of IBM.",
        "The provided context does not contain this information.",
    ],
)
def test_refusals_are_recognised(answer):
    assert is_refusal(answer)


@pytest.mark.parametrize(
    "answer", ["IBM's CEO is Arvind Krishna.", "It costs $10 a month [2]."]
)
def test_made_up_answers_are_not_refusals(answer):
    assert not is_refusal(answer)


def test_score_counts_each_kind_separately():
    rows = [
        {"facts": [["2017"]], "answer": "In November 2017."},
        {"facts": [["2021"]], "answer": "I don't know."},
        {"facts": None, "answer": "I don't know."},
    ]
    assert score(rows) == {
        "correct": 1, "answerable": 2, "declined": 1, "unanswerable": 1,
    }
