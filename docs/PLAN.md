# DuCO-Agent — Architecture & Implementation Plan

DuCO-Agent reads Priya and Aarav Sen's four mock inputs (a scanned PT invoice, an MRI report PDF, a surgeon estimate photo and a voice transcript). It works out how their two group health policies settle each claim, calculates exact INR out-of-pocket and upfront cash, and produces pre-authorization letters, a cost-flow visual and a plain-language audio briefing.

This file records **what** we build and **why**. The research behind every decision is cited in §11, and the key decisions are recorded as ADRs in [docs/adr/](adr/). If something in this plan changes, update this file in the same PR.

---

## 1. How the rubric maps to the design

| Area | Weight | What earns the marks |
|---|---|---|
| Agentic autonomy & control flow | **40%** | One LangGraph `StateGraph`: an LLM planner/router, conditional edges driven by tool results, and four *grounded* validation loops (extraction, coding, math, letters). Also an insurer "query" loop, human-in-the-loop `interrupt()`s, an ordering optimizer that searches alternatives, and a visible decision trace. Scenario variants prove the path depends on the input. ([ADR-0001](adr/0001-single-stategraph-agent.md)) |
| Multi-modal integration | 20% | OpenAI vision/PDF structured extraction where every field carries an evidence quote, a second independent pass plus an arithmetic check to set confidence, a verbatim-quote reading of the MRI checked against the PDF text, and retrieve-then-rank clinical coding against a local code table |
| Math & compliance | 20% | A deterministic engine in integer paise, IRDAI-correct settlement order, a NAIC comparator track, hand-computed golden tests, invariant checks, and a cross-check against the mock insurer's adjudication ([ADR-0002](adr/0002-irdai-first-cob-model.md), [ADR-0003](adr/0003-deterministic-money-engine.md)) |
| Output aesthetics & usability | 20% | Plotly Sankey with ₹ amounts in the labels plus a "your share" bar, pre-auth letters in IRDAI Part C structure checked against a checklist, and an audio briefing gated at reading grade 6–8 (English + Hindi) |

**Prior art:** we found no public coordination-of-benefits or dual-coverage agent; the closest work is prior-authorization agents. We borrow the patterns that hold up in industry and open source (§11): **ML/LLM finds the facts, deterministic rules decide and calculate, humans handle exceptions, every decision is traced.**

---

## 2. Domain model (read this first)

### 2.1 India is the jurisdiction; IRDAI rules bind
All quotes below were verified word for word against IRDAI's own PDFs on 2026-12-04.

- **Choice of primary insurer** (binding). Master Circular on Health Insurance Business (IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024), Ch. I ¶18(a):
  > "A policyholder can file for claim settlement as per his/her choice under any policy. The Insurer of that chosen policy shall be treated as the primary Insurer. In case the available coverage under the said policy is less than the admissible claim amount, the primary Insurer shall seek the details of other available policies of the policyholder and shall coordinate with other Insurers to ensure settlement of the balance amount as per the policy conditions…"

  The detailed provisions are in the Master Circular on Protection of Policyholders' Interests (IRDAI/PP&GR/CIR/MISC/117/9/2024, 05.09.2024), Sec. 1 Part B, "At the time of claim", item 5.
- **How the second insurer pays.**
  - *Regulation:* the balance is settled "as per the policy conditions" of the other insurer. We model this as `min(balance, that insurer's independent payable)`.
  - *Contract (assumed):* claiming amounts the first insurer **disallowed** (its deductible or co-pay) while sum insured is still left is a policy-wording term, not a regulation. Our assumed schedules include a multiple-policies clause mirroring the former standard wording ("amounts disallowed under any other policy… even if the sum insured is not exhausted… independently settle", 2020 standardization circular cl. 10.8, **repealed 29.05.2024** by the 2024 Master Circular, Annexure-6).
  - *Indemnity principle (our invariant):* total recovery never exceeds the expense.
- **Timelines** (binding):
  - cashless authorization decision "immediately but not more than one hour" (¶15(b));
  - final discharge authorization "within three hours" (¶16(a)); if it's late, any "additional amount… charged by the hospital shall be borne by the insurer from shareholder's fund" (¶16(b));
  - insurers and TPAs "shall collect the required documents from the Hospitals" (¶17(c));
  - non-cashless claims are settled within 15 days of submission, and no claim may be "rejected or closed for want of documents or for delayed intimation" (Protection of Policyholders' Interests Master Circular, Part B).
  - The old 48-hour intimation and 30-day filing windows came from the repealed 2020 circular. We use them only as **assumed policy terms**.
- **Regulations to cite:** the two 2024 Master Circulars above, and the IRDAI (Insurance Products) Regulations 2024, which repealed the Health Insurance Regulations 2016 from 1 April 2024 (Reg 9(1)(d)). Never cite the 2016 Regulations or the 2020 circular as current law.
- **No order-of-benefit hierarchy exists in India.** The US NAIC Model Regulation 120 rules (§6D, "the plan covering the person other than as a dependent is primary") appear only as a **labelled comparator** and as the default suggestion. The **birthday rule applies to dependent children only and never to spouses.**

### 2.2 Terms in the brief, mapped to our model

| Term in the brief (US-flavoured) | What it means in our model |
|---|---|
| Primary / secondary plan | The insurer the policyholder **chooses** first / the insurer that settles the balance under its own policy conditions (both IRDAI ¶18(a)) |
| Coinsurance | **Co-pay**: a percentage of the admissible amount borne by the insured |
| Cross-plan deductibles | The second insurer covers amounts the first one *disallowed*, which includes the first plan's deductible and co-pay. Each plan applies **its own** deductible independently. Accumulators are never shared across plans (NAIC §7 also credits only the secondary's own deductible). |
| Deductible rollover | **Accumulator carry-over within a policy year.** Claims are processed in date-of-service order, so deductible met by Priya's earlier PT claim reduces the family deductible left for Aarav's surgery under the same plan. (In US usage "rollover" can also mean carry-over into the next plan year; we state our definition in the output.) |
| Pre-authorization | A cashless request per **planned admission** (Part C request form), not a per-code requirement. Advance intimation (assumed: 48 h) is a policy term. OPD physiotherapy is reimbursement-only and needs no pre-auth. |

### 2.3 Settlement arithmetic (each plan, each claim)
```
billed
 − non-payable items
 − proportionate room-rent deduction   (if room exceeds the cap)
 → capped by service sub-limit / OPD limit   = admissible
 − deductible  = min(per-person remaining, family remaining)
 − co-pay %    of what's left
 → capped by sum insured (floater) or OPD wallet remaining   = independent payable
```
- **First insurer pays** its independent payable.
- **Second insurer pays** `min(unpaid balance, its independent payable)`. This follows IRDAI ¶18(a) ("balance… as per the policy conditions") plus our assumed multiple-policies clause, and it matches NAIC §7.
- Both plans credit their own accumulators (deductible, sum insured, sub-limits, wallet) for the amounts they apply.
- **Invariant:** sum of payer payments + member out-of-pocket == billed.

**Consequence:** under independent settlement, total out-of-pocket for one claim is the same whichever insurer goes first: `min(bill, payable_A + payable_B)`. Ordering still matters for three things, and the **optimizer ranks orderings on them**:
1. **Upfront cash.** Cashless is only possible with the insurer whose network includes the hospital.
2. **Floater depletion.** Which policy's sum insured remains for the rest of the year.
3. **Multi-claim interactions.** Accumulators and sum insured carried between claims in date order.

The agent must *explain* why total out-of-pocket ties but the cash flow doesn't. Under the NAIC comparator with a non-duplication or carve-out secondary, ordering *does* change out-of-pocket; one scenario variant shows this.

---

## 3. Assumed policy schedules (synthetic, labelled as assumptions in every output)

Served by the mock insurer API from `duco/insurers/plans/*.json`. Deductibles are uncommon in base Indian group (GMC) policies; we include them because the brief explicitly asks for deductible handling, and we say so in the output.

| Term | Plan A — Insurer1 (Priya's employer) | Plan B — Insurer2 (Aarav's employer) |
|---|---|---|
| Insured / dependent | Priya (self) / Aarav (spouse) | Aarav (self) / Priya (spouse) |
| Sum insured | ₹5,00,000 family floater | ₹3,00,000 family floater |
| Deductible (policy year) | ₹10,000 per person, ₹15,000 family max | ₹15,000 per person, ₹25,000 family max |
| Co-pay | 10% | 20% |
| Room rent cap | 1% of SI per day (₹5,000) | 1% of SI per day (₹3,000) |
| Sub-limit: arthroscopic ligament reconstruction | none | ₹2,50,000 per event |
| OPD physiotherapy | Covered under base cover: ₹20,000 per person per year; deductible and co-pay apply; draws from SI | OPD wallet ₹15,000 per family per year; no deductible, no co-pay; separate from SI |
| Hospital network | Surgeon's hospital **is** in network (cashless available) | Not in network (reimbursement only) |
| Multiple-policies clause | Covers amounts disallowed by another policy, even if SI is not exhausted; settled independently under this policy's terms | Same |
| Claim filing (assumed) | Intimate planned admission 48 h before; file reimbursement within 30 days | Same |
| Policy year | 1 Apr 2026 – 31 Mar 2027 | 1 Apr 2026 – 31 Mar 2027 |

The surgeon's estimate is a package rate with the room category within both caps, so no proportionate deduction applies. The engine still implements it, and a scenario variant exercises it.

## 4. Golden expected results (hand-computed; used as test oracles)

**Claim 1: Priya's PT** (₹30,000 OPD, sessions 5 Oct – 20 Nov 2026, processed first)
- Plan A independent payable:
  - admissible = min(30,000, 20,000) = 20,000
  - deductible = min(10,000, 15,000) = 10,000 → 10,000
  - after 10% co-pay → **₹9,000**
- Plan B independent payable: wallet = **₹15,000**
- Either order: insurers pay 24,000 → **Priya pays ₹6,000**
- Rollover: Plan A's family deductible now has ₹5,000 left; Plan A's SI has ₹4,91,000 left; Plan B's wallet is used up.
- File by **20 Dec 2026**, the assumed 30-day policy window from the last session. The agent flags this as time-sensitive, and also notes that IRDAI bars rejecting a claim for delayed intimation alone.

**Claim 2: Aarav's surgery** (₹4,50,000 planned inpatient: CPT 29888 ₹3,50,000 + 29881 ₹1,00,000)
- Plan A independent payable:
  - deductible = min(10,000, family left 5,000) = **5,000** (the rollover)
  - (4,50,000 − 5,000) × 90% = **₹4,00,500**
- Plan B independent payable:
  - admissible = min(4,50,000, sub-limit 2,50,000) = 2,50,000
  - deductible 15,000 → (2,50,000 − 15,000) × 80% = **₹1,88,000**

| Surgery ordering | First pays | Second pays | Aarav OOP | Paid at discharge | Remaining SI A / B |
|---|---|---|---|---|---|
| **A first (recommended: cashless)** | A ₹4,00,500 | B ₹49,500 | **₹0** | **₹49,500**, reimbursed by B | ₹90,500 / ₹2,50,500 |
| B first (NAIC-style "own employer plan") | B ₹1,88,000 | A ₹2,62,000 | **₹0** | **₹4,50,000**, reimbursed later by B, then A | ₹2,29,000 / ₹1,12,000 |

**Family total out-of-pocket: ₹6,000 under every ordering.** Recommendation: Plan A first for the surgery, because it's cashless and only ₹49,500 is paid upfront instead of ₹4,50,000. The trade-off the agent states: Plan A (Priya's own policy) has only ₹90,500 of floater left for the rest of the year, versus ₹2,29,000. For PT the orderings tie on every criterion, so we use the convention: Plan A first, as it is Priya's own policy.

Each line above becomes a test in `tests/golden/`. If you change a policy term in §3, recompute §4 by hand in the same PR.

---

## 5. Agent architecture

### 5.1 Graph
One `StateGraph` with typed shared state (Pydantic). Each node is a function `(state) -> partial update`. The deterministic engines are **tools**, and the LLM never does arithmetic.

```
intake_router ── LLM planner: intents, people, claims, required outputs → TaskPlan
     │
extract ⇄ verify_extraction        Hunter (field-guided) + Mapper (free-scan) passes,
     │      ↳ retry ≤2 → interrupt  evidence quotes, line-items-sum-to-total check
clinical_code ⇄ verify_codes       retrieve-then-rank vs local tables; ICD↔CPT crosswalk;
     │                              code must exist in the table, else retry
fetch_coverage                      insurer API tools: eligibility, benefits, accumulators,
     │                              network status (retry/backoff on 429/503, re-query stale data)
plan_orderings                      enumerate IRDAI-legal orderings per claim (+ NAIC comparator)
     │
adjudicate ⇄ validate_math         engine runs each ordering in date order → invariants +
     │      ↳ fail → diagnose/retry insurer /adjudicate cross-check → optimizer ranks
needs_preauth? ──no──────────────┐  (planned admission?)
     │yes                        │
draft_letter ⇄ critique_letter   │  deterministic Part C checklist + LLM clinical review
     │                           │
approval_gate (interrupt)        │  human approves before "submission"
     │                           │
submit_preauth ⇄ handle_query    │  Insurer2 replies "query: attach MRI" → agent responds
     │                           │
render_outputs ◀─────────────────┘  breakdown, Sankey, letters PDF, audio script ⇄
     │                              readability gate → TTS
final_answer
```

### 5.2 What makes it agentic (and how we prove it)
- **Routing depends on state.** The TaskPlan, confidence scores, validation results and API responses pick the next node. If the query only asks "how much do we pay?", the letter branch is skipped.
- **Grounded reflection, not self-critique.** Every loop is triggered by an external check (arithmetic, code table, invariants, insurer API, letter checklist), with a bounded retry count and an error message saying how to fix the input.
- **Search, not a fixed path.** The optimizer evaluates every legal ordering and explains the choice.
- **Human-in-the-loop.**
  - `interrupt()` on low-confidence extraction or coding, and before letter submission.
  - Uses a checkpointer + `thread_id`, resumed with `Command(resume=…)`.
  - One interrupt per node, re-asked via a conditional edge (never `while True`).
  - Side effects before an interrupt must be idempotent.
- **Trace.** Every node entry and exit, tool call, retry and decision (with its reason) goes to `runs/<id>/trace.jsonl`, hash-chained for tamper evidence, and is shown as a timeline in the UI.
- **Scenario variants** (`scenarios/`): (1) the main case; (2) only one active policy; (3) a blurred invoice → human review; (4) insurer 503 → retry and recover; (5) a room upgrade → proportionate deduction; (6) a query asking for OOP only → no letters; (7) NAIC comparator with a non-duplication secondary → ordering changes OOP. Tests assert that each one takes a **different path** through the graph.

### 5.3 Multi-modal extraction
- **Images** (invoice, estimate):
  - Light OpenCV preprocessing: deskew/perspective, resize to ≤2,576 px long edge. No binarization.
  - OpenAI vision via the Responses API with a strict JSON schema built from the Pydantic models (`duco/llm.py`). Each field is `{value, evidence_quote, region, confidence}`. The schemas avoid `minimum`/`maximum`/`oneOf`; bounds are enforced by validators in code.
  - A second, free-scan pass that transcribes every labelled value plus the unlabelled text (letterhead, hand-written notes, headed lists such as a session log), without seeing the first pass's values; a field is auto-accepted only when **both passes agree and line items sum to the total**. LLM self-rated confidence is not calibrated, so agreement plus arithmetic is the real signal.
  - Tesseract output is an extra offline signal.
- **MRI PDF:**
  - A second, independent call asks the model to copy verbatim, with its page, the line behind every identification field the structured call reads (name, age/sex, referring doctor, scan date, study, history) and each finding. OpenAI has no document-citation feature, so code keeps only passages found in the pypdf text; any other quote is dropped and flagged (ADR-0004).
  - The structured call extracts the findings.
  - Code verifies that every `evidence_quote` appears in the pypdf text.
- **Transcript:** structured intent extraction (who, which claims, what outputs).
- **Cross-document consistency:** the MRI findings must support the estimate's procedures (ACL tear → 29888, meniscus tear → 29881). A conflict routes back to re-extraction.

### 5.4 Clinical coding
- Retrieve candidates from local tables, let the LLM pick, then validate deterministically. LLMs coding from memory get only 34–50% exact matches.
- Emit **three code systems**:
  - CPT, as the brief requires;
  - ICD-10-CM: S83.511A, S83.241A, M54.50 (+ G89.29 secondary);
  - **WHO ICD-10** for Indian forms: S83.7 "injury to multiple structures of knee", or S83.5 + S83.2; M54.5.
- **CPT descriptors are AMA-licensed.** We ship only the six codes we need, with paraphrased descriptions.
- **Never infer specificity.** Laterality comes from the MRI text, which our mock states explicitly ("right knee"). 97161 vs 97162 (evaluation complexity) is an inference the agent must justify from the invoice and flag.

### 5.5 Mock insurer APIs (FastAPI, NHCX/FHIR-shaped)
- Resources: `CoverageEligibilityRequest/Response`, `Claim` (`use = preauthorization | claim`, `insurance[].sequence/focal`), `ClaimResponse`, and `Communication` (insurer queries).
- They return accumulators, network status and the insurer's own adjudication (an EOB, used for cross-checking).
- Configurable failure injection: 429, 503, a stale accumulator, a missing field.
- Insurer2 answers the first pre-auth submission with a `Communication` query.

### 5.6 Outputs
- **Breakdown table:** per claim × ordering, with the recommendation and its reasons. Assumptions and sources are listed below it.
- **Cost flow:**
  - A Plotly Sankey (bill → Insurer1 / Insurer2 / you), with ₹ amounts in the node labels so they survive PNG/PDF export.
  - Payer colours are consistent across visuals.
  - A plain "you pay ₹X now, ₹Y after reimbursement" bar.
- **Pre-auth letters** (one per insurer, Jinja2 → HTML → WeasyPrint PDF):
  - Follow the IRDAI Part C structure: identifiers for **both** policies, an other-insurance disclosure stating each insurer's role, CPT + ICD-10 codes, injury mechanism and date, MRI findings quoted verbatim, medical necessity, planned date, length of stay and an itemised estimate.
  - Necessity is mapped to standard payer criteria: an ACL tear with a concomitant meniscus tear and a pivoting-sport injury waives the conservative-care requirement, and meniscectomy is necessary alongside an approved ACL reconstruction.
  - **Exam findings we don't have** (Lachman, pivot shift) are rendered as `[to be completed by treating surgeon]`, never invented.
- **Audio briefing:**
  - The script is generated only from validated numbers.
  - It is gated at Flesch-Kincaid and SMOG grade 6–8 (textstat) and kept under 90 seconds.
  - English + Hindi (Devanagari) via edge-tts (`en-IN`, `hi-IN` voices). A pre-rendered MP3 is committed so the demo works offline.

### 5.7 Stack
Python 3.13 · uv (all dependencies declared in the scaffold) · LangGraph (pinned; verify APIs against the installed version) · Pydantic v2 · OpenAI SDK, Responses API (default `gpt-5.5`, configurable, all calls through `duco/llm.py` with an on-disk cache so tests run offline) · OpenCV · pypdf · pytesseract · FastAPI · Plotly · Jinja2 + WeasyPrint · textstat · edge-tts · Streamlit · pytest + ruff · uv. Mock inputs use Pillow + Augraphy + a handwriting font, with a fixed seed.

---

## 6. Repository layout
```
duco/
  schemas.py      contracts shared by every module
  config.py, llm.py
  graph/          build.py, nodes/, trace.py   (AgentState lives in schemas.py)
  perception/     preprocess.py, vision.py, pdf.py, reconcile.py
  clinical/       codes.py, data/{icd10cm,who_icd10,cpt_subset,crosswalk}.json
  insurers/       api.py, client.py, plans/{plan_a,plan_b}.json
  cob/            money.py, settlement.py, accumulators.py, orderings.py, optimizer.py, invariants.py
  compliance/     regulations.md (quoted clauses + sources), letter_checklist.py
  outputs/        breakdown.py, sankey.py, letters/, audio.py
app/streamlit_app.py
inputs/           the 4 mock files    scripts/generate_inputs.py
scenarios/        variant definitions
tests/            unit, contract (per node), golden/, scenarios/
docs/             PLAN.md, adr/
```

## 7. Contracts (`duco/schemas.py`, frozen in the scaffold PR)
- `Extracted[T]{value, evidence_quote, source, region|page, confidence}`
- `SourceDocument`
- `LineItem{description, cpt, icd10cm[], who_icd10[], amount_paise, dates_of_service}`
- `ClaimCase{claim_id, patient_id, setting: opd|inpatient, planned_date|service_dates, line_items, total_paise, provider{network_status}}`
- `PolicySchedule`, `Membership{member_id, policy_id, relationship}`, `Accumulators`
- `SettlementStep{policy_id, position: first|second, admissible, deductible_applied, copay, cap_applied, independent_payable, paid, reasons[]}`
- `Adjudication`, `Ordering`, `StrategyResult{orderings, adjudications, total_oop, upfront_cash, remaining_si, rank_reasons}`
- `PreAuthLetter{policy_id, claim_id, sections, checklist_results, status, reference}`
- `AgentState`: task_plan, documents, cases, coverage, strategies, recommendation, letters, outputs, validation_errors, retries, trace

Fixtures in `tests/fixtures/` (`extracted_cases.json`, `strategies.json`) let every module be built and tested before its upstream exists.

## 8. Delivery phases
1. **Scaffold (tracer bullet).** Toolchain, CI, contracts, fixtures, policy JSONs, golden tests (xfail), and a graph whose stub nodes return fixture data, so `python -m duco run` works end to end from day one.
2. **Core.** Extraction, coding, COB engine (golden tests go green), mock insurer API, real graph routing and loops.
3. **Outputs & resilience.** Letters with the critic loop, Sankey/breakdown, audio, the insurer query loop, interrupts, scenario variants.
4. **Integration & polish.** Streamlit UI with a live trace timeline, README, all scenarios run end to end, demo recording.

## 9. Engineering workflow
Feature branches only; Conventional Commits; small PRs with the template filled in; merge commits; no direct pushes to `main` (enforced by `.githooks/`). See `.claude/rules/`.

## 10. Definition of done
Checked on 2026-12-04 against main (555 passed, 1 skipped; every scenario variant run end to end).
- [x] `python -m duco run` on the four inputs reproduces §4 exactly, including upfront cash and remaining SI. *Evidence:* `duco run --replay --approve` replays the live gpt-5.5 readings recorded that day and prints ₹6,000 family, ₹79,500 upfront, ₹90,500 / ₹2,50,500 SI left; `tests/unit/test_cli.py` and `tests/golden/` assert it.
- [x] Golden, invariant, contract and scenario-path tests pass in CI. *Evidence:* CI green on every merged PR; `tests/scenarios/test_variants.py` checks each of the seven variants takes its own route or settles differently.
- [x] The trace shows: a retry loop, the insurer query loop, an interrupt/resume and the optimizer's ranked decision. *Evidence:* main has the query loop, the approval interrupt/resume and the ranked decision; `insurer_503` adds a retry that recovers; `blurred_invoice` retries twice, then pauses at human review and resumes with a correction. Every chain verifies.
- [x] Both letters pass the Part C checklist, and no clinical fact is invented. *Evidence:* 14 of 14 checklist items pass for each letter in the main run; quotes are checked against the MRI text, and missing exam findings stay `[to be completed by treating surgeon]`.
- [x] The output states every assumption (§3) and cites IRDAI clauses from `duco/compliance/regulations.md`. *Evidence:* the recommendation's assumptions list and the letters' citations; `tests/unit/test_regulations.py` guards against repealed or foreign citations.
- [x] Sankey and "you pay" bar are readable at a glance; audio is grade 6–8, under 90 s, EN + HI. *Evidence:* ₹ amounts sit in the chart labels (`tests/unit/test_outputs.py`); English script FK 6.2, SMOG 7.2; briefings 80 s (EN) and 86 s (HI).
- [x] README: architecture diagram, how to run, assumptions, sources. *Evidence:* README.md (PR #45).

---

## 11. Sources (research notes, Dec 2026)
- IRDAI Master Circular on Health Insurance Business, IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024 (Ch. I ¶15–18; Ch. III ¶IV + Annexure-6 repeals): https://irdai.gov.in/document-detail?documentId=4942918
- IRDAI Master Circular on Protection of Policyholders' Interests, IRDAI/PP&GR/CIR/MISC/117/9/2024, 05.09.2024 (Sec. 1 Part B, "At the time of claim"): https://irdai.gov.in/document-detail?documentId=5625747
- IRDAI (Insurance Products) Regulations 2024, Gazette No. 206, 22.03.2024 (Reg 1(2), Reg 9(1)(d) repeals the 2016 Regulations): https://irdai.gov.in/document-detail?documentId=4590475
- *Historical only:* Master Circular on Standardization of Health Insurance Products, IRDAI/HLT/REG/CIR/193/07/2020 (cl. 10.8; repealed 29.05.2024): https://irdai.gov.in/documents/37343/366029/Master+Circular+on+Standardization+of+Health+Insurance+Products.pdf
- IRDAI cashless request form, Part C (TPA copy): https://www.mediassisttpa.in/assets/claim-forms/cashless-claim-form.pdf
- NAIC Coordination of Benefits Model Regulation MO-120 (§6D order, §7 secondary): https://content.naic.org/sites/default/files/model-law-120.pdf
- NHCX FHIR profiles: https://www.nrces.in/ndhm/fhir/r4/hcx-profile.html · FHIR R4 Claim: https://hl7.org/fhir/R4/claim-definitions.html
- WHO ICD-10 browser: https://icd.who.int/browse10/2019/en · CMS NCCI manual ch. IV (2026): https://www.cms.gov/files/document/04-chapter4-ncci-medicare-policy-manual-2026-final.pdf
- AMA CPT licensing (incl. AI use): https://www.ama-assn.org/practice-management/cpt/licensing-cpt-ai-faqs
- Premera Medical Policy 7.01.549, knee arthroscopy (ACL / meniscectomy criteria): https://www.premera.com/medicalpolicies/7.01.549.pdf
- LLM medical coding accuracy (Soroush et al., NEJM AI 2024): https://www.mountsinai.org/about/newsroom/2024/despite-ai-advancements-human-oversight-remains-essential · retrieve-then-rank coding: https://arxiv.org/html/2407.12849v1
- Dual-pass extraction confidence (ExtractConf): https://arxiv.org/abs/2606.24420
- OpenAI vision / PDF inputs / structured outputs: https://platform.openai.com/docs/guides/images-vision · https://platform.openai.com/docs/guides/pdf-files · https://platform.openai.com/docs/guides/structured-outputs
- Anthropic, Building effective agents: https://www.anthropic.com/engineering/building-effective-agents · LangGraph interrupts: https://docs.langchain.com/oss/python/langgraph/interrupts · single-agent vs supervisor benchmark: https://www.langchain.com/blog/benchmarking-multi-agent-architectures
- Deterministic rules + LLM in payer systems: https://blogs.perficient.com/determinism-on-a-non-deterministic-platform-the-ai-challenge-for-healthcare-payers/ · open-source patterns: https://github.com/agdanish/authrex, https://github.com/aniket-work/claimsrouter-ai
- Augraphy (synthetic scan degradation): https://github.com/sparkfish/augraphy · CDC Clear Communication Index: https://www.cdc.gov/ccindex/pdf/clear-communication-user-guide.pdf

**Still unverified (don't assert these in outputs):**
- whether NCCI has a code-pair edit for 29888 + 29881;
- the ICD-10-PCS codes for the procedures;
- the year the contribution clause was abolished;
- NHCX pre-auth production status;
- whether any circular issued after Sept 2024 amends these Master Circulars. None was found, but IRDAI's circular list could not be fetched automatically, so check it by hand before submission (filter: Department = Health, from 29.05.2024).
