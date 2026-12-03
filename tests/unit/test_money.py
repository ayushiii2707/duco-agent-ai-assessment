import pytest

from duco.cob.money import format_inr, from_rupees


@pytest.mark.parametrize(
    ("paise", "text"),
    [
        (0, "₹0"),
        (100, "₹1"),
        (99_900, "₹999"),
        (1_00_000, "₹1,000"),
        (6_000_00, "₹6,000"),
        (49_500_00, "₹49,500"),
        (4_00_500_00, "₹4,00,500"),
        (4_50_000_00, "₹4,50,000"),
        (1_00_00_000_00, "₹1,00,00,000"),
        (4_050, "₹40.50"),
        (5, "₹0.05"),
        (-49_500_00, "-₹49,500"),
    ],
)
def test_format_inr_uses_indian_grouping(paise, text):
    assert format_inr(paise) == text


def test_from_rupees():
    assert from_rupees(4_50_000) == 4_50_000_00
