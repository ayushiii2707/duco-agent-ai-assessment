from duco.perception.reconcile import confidence, find_page, mentions, normalise, overlaps


def test_normalise_ignores_case_spacing_and_typographic_punctuation():
    assert normalise("Right\n  knee – “ACL”") == 'right knee - "acl"'


def test_find_page_is_one_based_and_survives_line_wraps():
    pages = ["intro", "Oblique tear of the\nposterior horn"]
    assert find_page("oblique tear of the posterior horn", pages) == 2
    assert find_page("bucket-handle tear", pages) is None
    assert find_page("   ", pages) is None


def test_overlaps_is_containment_either_way():
    assert overlaps("ACL fully torn", "Impression: acl fully torn, right knee")
    assert overlaps("Impression: ACL fully torn, right knee", "acl fully torn")
    assert not overlaps("", "acl")
    assert not overlaps("meniscus tear seen", "ligament tear seen")


def test_overlaps_ignores_passages_too_short_to_identify_a_sentence():
    assert not overlaps("right knee", "Complete tear of the ACL, right knee.")
    assert not overlaps("Moderate", "Moderate joint effusion.")


def test_mentions_matches_whole_words_only():
    assert mentions("Patient: Aarav Sen, 35 / M", "aarav sen")
    assert mentions("MRI RIGHT KNEE", "right")
    assert not mentions("Bright signal", "right")
    assert not mentions("anything", "")


def test_confidence_levels():
    assert (confidence(True, True), confidence(True, False), confidence(False, True)) == (
        1.0,
        0.6,
        0.0,
    )
