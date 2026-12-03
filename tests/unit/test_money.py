from decimal import Decimal

import pytest

from duco.cob.money import apply_percent, format_inr, from_rupees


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


@pytest.mark.parametrize(
    ("paise", "percent", "expected"),
    [
        (10_000_00, "10", 1_000_00),
        (2_35_000_00, "20", 47_000_00),
        (5, "10", 1),  # 0.5 paise rounds half up
        (4, "10", 0),  # 0.4 paise rounds down
        (15, "10", 2),  # 1.5 paise rounds half up, not to even
        (0, "20", 0),
        (12_345, "0", 0),
        (12_345, "100", 12_345),
    ],
)
def test_apply_percent_rounds_half_up_to_whole_paise(paise, percent, expected):
    assert apply_percent(paise, Decimal(percent)) == expected


@pytest.mark.parametrize("bad", [10.0, "10"])
def test_apply_percent_rejects_anything_but_decimal(bad):
    with pytest.raises(TypeError):
        apply_percent(1_000, bad)


def test_apply_percent_rejects_float_amounts():
    with pytest.raises(TypeError):
        apply_percent(1_000.0, Decimal("10"))
