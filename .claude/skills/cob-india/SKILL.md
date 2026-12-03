---
name: cob-india
description: Domain rules for settling a claim across multiple Indian health insurance policies (IRDAI) with a US NAIC comparator. Use when working on duco/cob, duco/insurers, plan schedules, golden tests, the ordering optimizer, or any explanation of who pays first, deductibles, co-pay, sub-limits, sum insured, floater depletion, cashless vs reimbursement, or "coordination of benefits".
---

# Multiple-policy settlement in India (DuCO-Agent)

The canonical numbers and policy terms are in docs/PLAN.md §2–4. The decision record is docs/adr/0002-irdai-first-cob-model.md. Read both before changing the engine.

## Which framework applies
- **IRDAI is binding.** The policyholder chooses which policy to claim first (Master Circular 29.05.2024, Ch. I ¶18(a)). The other insurer independently settles the amounts that were disallowed, and total recovery is ≤ the expense (standardization circular 2020, cl. 10.8).
- **NAIC Model 120 is a comparator only.** Use §6D(1), "non-dependent plan first", as the labelled default suggestion and §7 for the US secondary rule. The birthday rule is for dependent children: **never apply it to spouses.**
- Do not cite the IRDAI (Health Insurance) Regulations 2016; they were repealed on 1 Apr 2024.

## Settlement arithmetic (one policy, one claim)
1. billed − non-payable items − proportionate room-rent deduction
2. cap by the service sub-limit / OPD limit → **admissible**
3. deductible = min(per-person remaining, family remaining)
4. co-pay % on the remainder (India says **co-pay**, not coinsurance)
5. cap by sum insured remaining (floater) or wallet remaining → **independent payable**

- First policy pays its independent payable.
- Second policy pays `min(unpaid balance, its independent payable)`.
- Each policy credits **only its own** accumulators: deductible, SI, sub-limit, wallet.
- Claims are processed in date-of-service order. That carry-over is what we call **"deductible rollover"**.
- There is no sharing of accumulators across plans.

## Ordering optimizer
- Enumerate every ordering per claim and simulate the claims in date order with accumulators carried forward.
- Rank by:
  1. total out-of-pocket;
  2. cash paid upfront (cashless only with an in-network insurer);
  3. remaining floater SI and how it's distributed;
  4. convention (the patient's own policy first).
- Under independent settlement, single-claim out-of-pocket ties across orderings. **Say so and explain it**; never invent a saving.
- The NAIC comparator may use non-duplication or carve-out secondaries, where ordering does change out-of-pocket. Label it "US comparator".

## Invariants (must hold for every adjudication)
- payments + out-of-pocket == billed
- each payer ≤ its independent payable
- second payer ≤ balance
- no negatives
- accumulators never decrease
- caps never exceeded

## Pre-authorization
- Required per **planned inpatient admission** (cashless request, IRDAI Part C form), with 48 h notice.
- OPD physiotherapy is reimbursement-only and needs no pre-auth.
- The second insurer receives an intimation plus other-insurance disclosure, and later the first insurer's settlement advice.
- Timelines to cite: 1 h for the cashless decision (¶15(b)), 3 h for discharge authorization (¶16(a)), reimbursement claims within 30 days.

## Pitfalls
- Letting an LLM compute any amount. All money comes from `duco/cob` in integer paise.
- Applying co-pay before the sub-limit, or the deductible after the co-pay.
- Treating OPD as covered by default. Base Indian group policies exclude it; our schedules add it explicitly as an assumption.
- Presenting assumed policy terms as facts. Always label them.
