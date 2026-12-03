from duco.perception.reconcile import confidence, find_page, normalise, overlaps


def test_normalise_ignores_case_spacing_and_typographic_punctuation():
    assert normalise("Right\n  knee – “ACL”") == 'right knee - "acl"'


def test_find_page_is_one_based_and_survives_line_wraps():
    pages = ["intro", "Oblique tear of the\nposterior horn"]
    assert find_page("oblique tear of the posterior horn", pages) == 2
    assert find_page("bucket-handle tear", pages) is None
    assert find_page("   ", pages) is None


def test_overlaps_is_containment_either_way():
    assert overlaps("ACL torn", "Impression: acl torn, right knee")
    assert overlaps("Impression: ACL torn, right knee", "acl torn")
    assert not overlaps("", "acl")
    assert not overlaps("meniscus", "ligament")


def test_confidence_levels():
    assert (confidence(True, True), confidence(True, False), confidence(False, True)) == (
        1.0,
        0.6,
        0.0,
    )
