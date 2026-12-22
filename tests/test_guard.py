from app.core.guard import apply_guard, cap_terms, grounding, number_set

SOURCE = "Contoso Logistics pays $12,500 monthly. The term is 24 months under Ontario law."


def test_number_set_strips_commas():
    assert number_set("Fee of $12,500 and 1.5% interest, 2,009.") >= {"12500", "1.5"}


def test_grounding_flags_invented_facts():
    g = grounding("Contoso Logistics pays $12,500. Fees rise to $15,000 under Acme Holdings.", SOURCE)
    assert g["ungrounded_numbers"] == ["15000"]
    assert {"acme", "holdings"} <= set(g["ungrounded_terms"])
    assert g["num_score"] == 0.5


def test_grounding_clean_summary_scores_one():
    g = grounding("Contoso Logistics pays $12,500 monthly for 24 months.", SOURCE)
    assert g["num_score"] == 1.0 and g["ungrounded_numbers"] == []


def test_guard_drops_only_bad_sentences():
    text, rep = apply_guard("Contoso Logistics pays $12,500. Fees rise to $15,000.", SOURCE)
    assert text == "Contoso Logistics pays $12,500."
    assert rep["dropped"] == ["Fees rise to $15,000."]


def test_guard_never_returns_empty():
    text, rep = apply_guard("Fees are $99,999.", SOURCE)
    assert text == "Fees are $99,999." and rep["warning"]


def test_sentence_initial_words_not_treated_as_terms():
    assert cap_terms("Payment is due. Acme Holdings agrees.") == {"holdings"}
