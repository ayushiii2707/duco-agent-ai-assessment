"""Money helpers. Amounts are integer paise; nothing here touches float."""

from decimal import ROUND_HALF_UP, Decimal


def from_rupees(rupees: int) -> int:
    return rupees * 100


def apply_percent(paise: int, percent: Decimal) -> int:
    """`percent`% of `paise`, rounded half up to whole paise (never banker's rounding)."""
    if type(paise) is not int:
        raise TypeError(f"amount must be int paise, got {type(paise).__name__}")
    if not isinstance(percent, Decimal):
        raise TypeError(f"percent must be Decimal, got {type(percent).__name__}")
    share = Decimal(paise) * percent / Decimal(100)
    return int(share.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def format_inr(paise: int) -> str:
    """Indian digit grouping: 45000000 -> "₹4,50,000". Paise appear only when non-zero."""
    sign = "-" if paise < 0 else ""
    rupees, fraction = divmod(abs(paise), 100)
    digits = str(rupees)
    head, groups = digits[:-3], [digits[-3:]]
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    text = f"{sign}₹{','.join(groups)}"
    return f"{text}.{fraction:02d}" if fraction else text
