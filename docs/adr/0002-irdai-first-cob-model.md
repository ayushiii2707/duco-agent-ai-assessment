# ADR-0002: IRDAI rules are binding; NAIC is a labelled comparator

- Status: Accepted
- Date: 2026-12-04

## Context
The brief uses US COB vocabulary: primary/secondary, coinsurance, cross-plan deductibles, deductible rollover. The couple, however, are in Mumbai with Indian group policies.

India has no order-of-benefit hierarchy. Under the IRDAI Master Circular of 29.05.2024, Ch. I ¶18(a), the policyholder chooses the primary insurer.

If the chosen policy's available coverage is less than the admissible amount, the primary insurer coordinates the balance with the other insurers "as per the policy conditions".

The older standard "Multiple Policies" wording (2020 standardization circular, cl. 10.8) let the insured claim *disallowed* amounts from another policy "even if the sum insured is not exhausted". That circular was repealed on 29.05.2024 (2024 Master Circular, Annexure-6), so this right now exists only where a policy's own wording contains it. We verified these points against IRDAI's primary PDFs on 2026-12-04.

The NAIC Model Regulation 120 (§6D, §7) is US law and has no force in India. Its "non-duplication" method is not part of either regime.

## Decision
- **Settlement model:** each policy computes an independent payable (admissible → deductible → co-pay → cap). The first insurer pays its payable; the second pays `min(unpaid balance, its independent payable)`. Each policy credits only its own accumulators. Claims are processed in date-of-service order.
- **Ordering:** enumerate every IRDAI-legal ordering and rank them by out-of-pocket, then upfront cash (cashless network), then floater depletion. The NAIC "non-dependent plan first" order is shown as a labelled default and comparator. The birthday rule is never applied to spouses.
- **Terminology:** map the brief's terms explicitly in the output: coinsurance → co-pay; deductible rollover → accumulator carry-over within the policy year.
- **Assumed policy terms** are synthetic, and the output labels them as such: deductibles, OPD cover, a multiple-policies clause covering disallowed amounts, and 48 h / 30-day filing windows. Regulatory citations come only from the 2024 Master Circulars and the 2024 Products Regulations.

## Consequences
- With independent settlement, total out-of-pocket for a single claim is the same whichever insurer goes first. The agent must explain this, and show that cash flow and remaining cover are what actually differ. This is more defensible than inventing an out-of-pocket saving.
- A NAIC/non-duplication scenario variant demonstrates that the engine supports regimes where ordering does change out-of-pocket.
- Compliance statements cite only clauses recorded in `duco/compliance/regulations.md`.
