"""Money helpers. Amounts are integer paise; nothing here touches float."""


def from_rupees(rupees: int) -> int:
    return rupees * 100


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
