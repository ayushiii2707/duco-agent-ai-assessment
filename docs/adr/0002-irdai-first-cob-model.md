# ADR-0002: IRDAI rules are binding; NAIC is a labelled comparator

- Status: Accepted
- Date: 2026-12-04

## Context
The brief uses US COB vocabulary: primary/secondary, coinsurance, cross-plan deductibles, deductible rollover. The couple, however, are in Mumbai with Indian group policies.

India has no order-of-benefit hierarchy. Under the IRDAI Master Circular of 29.05.2024, Ch. I ¶18(a), the policyholder chooses the primary insurer.

The standard Multiple Policies clause (IRDAI/HLT/REG/CIR/193/07/2020, cl. 10.8) works as follows:
- the other insurer independently settles amounts the first one disallowed, under its own terms;
- total recovery is capped at the expense.

The NAIC Model Regulation 120 (§6D, §7) is US law and has no force in India. Its "non-duplication" method is not part of either regime.

## Decision
- **Settlement model:** each policy computes an independent payable (admissible → deductible → co-pay → cap). The first insurer pays its payable; the second pays `min(unpaid balance, its independent payable)`. Each policy credits only its own accumulators. Claims are processed in date-of-service order.
- **Ordering:** enumerate every IRDAI-legal ordering and rank them by out-of-pocket, then upfront cash (cashless network), then floater depletion. The NAIC "non-dependent plan first" order is shown as a labelled default and comparator. The birthday rule is never applied to spouses.
- **Terminology:** map the brief's terms explicitly in the output: coinsurance → co-pay; deductible rollover → accumulator carry-over within the policy year.
- **Assumed policy terms** (deductibles, OPD cover) are synthetic, and the output labels them as such.

## Consequences
- With independent settlement, total out-of-pocket for a single claim is the same whichever insurer goes first. The agent must explain this, and show that cash flow and remaining cover are what actually differ. This is more defensible than inventing an out-of-pocket saving.
- A NAIC/non-duplication scenario variant demonstrates that the engine supports regimes where ordering does change out-of-pocket.
- Compliance statements cite only clauses recorded in `duco/compliance/regulations.md`.
