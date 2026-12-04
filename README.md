# DuCO-Agent

An agentic, multi-modal Coordination of Benefits (COB) assistant for a couple with two Indian group health policies. It reads four mock documents (a physiotherapy invoice image, an MRI report PDF, a surgeon's estimate photo and a voice-note transcript), decides which insurer should be claimed from first, works out the exact out-of-pocket amount in rupees, drafts pre-authorization letters for both insurers, and produces a cost-flow chart and a spoken briefing in English and Hindi.

The couple are Priya and Aarav Sen. **Every person, provider, policy number and policy term in this repository is fictional.** The policy terms are assumptions, not real products, and the output says so.

IRDAI rules are the binding ones. US NAIC rules appear only as a labelled comparator. The design rests on one split: the LLM reads documents and picks codes, deterministic code decides and calculates, a person handles exceptions, and every step lands in a tamper-evident trace.

- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Results](#results)
- [Scenario variants](#scenario-variants)
- [How the agent works](#how-the-agent-works)
- [Compliance and sources](#compliance-and-sources)
- [Assumptions](#assumptions)
- [Testing](#testing)
- [Repository layout](#repository-layout)
- [Decision records](#decision-records)
- [Limitations](#limitations)

## Architecture

One LangGraph `StateGraph` with typed Pydantic state ([ADR-0001](docs/adr/0001-single-stategraph-agent.md)). Every node is a function `(state) -> partial update`, and every branch is a conditional edge that reads the state. Interrupt nodes are drawn as double-sided boxes.

```mermaid
flowchart TD
    STARTNODE([start]) --> intake_router
    intake_router --> extract
    extract --> verify_extraction
    verify_extraction -->|pass| clinical_code
    verify_extraction -->|retry| extract

    clinical_code --> verify_codes
    verify_codes -->|pass| fetch_coverage
    verify_codes -->|retry| clinical_code

    fetch_coverage -->|pass| plan_orderings
    fetch_coverage -->|retry| fetch_coverage

    plan_orderings --> adjudicate
    adjudicate --> validate_math
    validate_math -->|pass| needs_preauth
    validate_math -->|retry| adjudicate

    needs_preauth -->|yes| draft_letter
    needs_preauth -->|no| render_outputs

    draft_letter --> critique_letter
    critique_letter -->|pass| approval_gate
    critique_letter -->|retry| draft_letter

    approval_gate[["approval_gate (interrupt)"]]
    approval_gate -->|submit| submit_preauth
    approval_gate -->|ask_again| approval_gate
    approval_gate -->|declined| render_outputs

    submit_preauth -->|query| handle_query
    submit_preauth -->|retry| submit_preauth
    submit_preauth -->|done| render_outputs
    handle_query -->|continue| submit_preauth
    handle_query -->|ask_again| handle_query

    human_review[["human_review (interrupt)"]]
    verify_extraction -->|human_review| human_review
    verify_codes -->|human_review| human_review
    fetch_coverage -->|human_review| human_review
    validate_math -->|human_review| human_review
    critique_letter -->|human_review| human_review
    approval_gate -->|human_review| human_review
    submit_preauth -->|human_review| human_review
    handle_query -->|human_review| human_review

    human_review -->|stop| final_answer
    human_review -->|ask_again| human_review
    human_review -->|recheck| verify_extraction
    human_review -.->|"continue: back to the step that escalated"| escalated["extract, clinical_code, fetch_coverage, adjudicate, draft_letter, approval_gate, submit_preauth or handle_query"]

    render_outputs --> final_answer
    final_answer --> ENDNODE([end])
```

How to read it:

- `retry` edges are bounded (two retries per check). A check that keeps failing, or one that retrying cannot change (a failed maths check), goes to `human_review` instead.
- `human_review` answers: `stop` ends the run with nothing settled or sent; `recheck` re-validates corrected values; `continue` returns to the step that escalated (the last box is shorthand for one edge to each of those eight nodes in `duco/graph/build.py`).
- `needs_preauth` is a pure routing node. A question that only asks "how much will we pay?" skips the whole letter branch.
- The query loop (`submit_preauth` and `handle_query`) is what happens when an insurer pends a pre-auth asking for a document.

## Quickstart

Requirements: Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
scripts/setup-dev.sh   # once per clone: enables the git hooks in .githooks/
uv sync                # installs Python 3.13 and every dependency from uv.lock
```

**Run offline, no API key.** `--replay` reads and codes with the recorded live replies (the checks that run on them are the real ones):

```sh
uv run python -m duco run --replay --approve
```

`--approve` answers the approval gate for you. Without it the run asks at a terminal, or pauses and prints how to continue.

**Run a scenario variant** (offline; see [Scenario variants](#scenario-variants)):

```sh
uv run python -m duco run --variant blurred_invoice --approve
uv run python -m duco run --variant single_policy --approve
```

**Pause and resume.** A run stops at the approval gate, or at human review, and waits for a person. The blurred invoice variant stops at human review; `--approve` never answers human review, because a person has to read the value in doubt:

```text
Needs human review:
  - pt_invoice: line items 3000000 paise != stated total 300000 paise
  ...
Waiting for a person: nothing was settled or sent. Answer with
  python -m duco resume r-blur --answer '{"action": "stop"}'
or continue with corrections, e.g.
  python -m duco resume r-blur --answer '{"action": "continue", "corrections": {"<doc_id>": {"stated_total_paise": 3000000}}}'
```

```sh
uv run python -m duco resume <run_id> --approve          # approve the filing plan
uv run python -m duco resume <run_id> --answer '<json>'  # e.g. {"action": "stop"} at human review
```

The run is rebuilt from `runs/<run_id>/` with the options it started with, so resuming works from a new terminal. Correcting the blurred total to ₹30,000 returns the run to the main-case numbers, and it then waits at the approval gate.

**Live run** (reads the documents with the OpenAI API, cached on disk in `.llm_cache/`):

```sh
cp .env.example .env            # then set OPENAI_API_KEY in .env (gitignored)
uv run python -m duco run
```

`DUCO_OFFLINE=1` replays the cache only. Useful options: `--query "<question>"`, `--run-id`, `--runs-dir`, `--no-png` (skip chart images), `--scenario <insurer behaviour>` (for example `insurer_outage`, where retries run out and the run goes to human review).

**Streamlit app:**

```sh
uv run streamlit run app/streamlit_app.py
```

The sidebar picks the inputs, the scenario variant and the mode (replay or live). While the agent runs, a live trace timeline fills in node by node. The approval gate and human review appear as forms (approve or decline; stop, or correct values and continue). The results are in tabs: the breakdown and recommendation, the cost-flow chart, the pre-auth letters and the audio briefing.

**Where outputs land** (the `runs/` folder is gitignored):

```text
runs/<run_id>/
  trace.jsonl          every node, tool call, retry and decision, hash-chained
  checkpoints.sqlite   LangGraph checkpoints, so a paused run survives the process
  run.json             the options the run started with, used by `duco resume`
  outputs/
    letters/           one pre-auth letter per insurer (HTML, and PDF when enabled)
    visuals/           breakdown.html, cost_flow.html (Sankey), you_pay.html
    audio/             briefing_en/hi .txt and .mp3
```

**Checks:**

```sh
uv run pytest
uv run ruff check && uv run ruff format --check
```

On a machine where WeasyPrint or Pango crashes (this includes some Macs), set `DUCO_LETTER_PDF=0` to skip the letter PDFs. The HTML letters are still written, and the skipped PDFs are noted in the trace:

```sh
DUCO_LETTER_PDF=0 uv run python -m duco run --replay --approve
```

## Results

Hand-computed in [docs/PLAN.md §4](docs/PLAN.md#4-golden-expected-results-hand-computed-used-as-test-oracles) and reproduced exactly by `duco run --replay --approve`. Claims are processed in date-of-service order. "Upfront" is cash the family pays before anyone reimburses them.

| Claim | Ordering | 1st payer pays | 2nd payer pays | You pay | Upfront | SI left, Plan A / Plan B |
|---|---|---|---|---|---|---|
| Priya's physiotherapy, ₹30,000 OPD | Plan A first (Priya's own policy) | A ₹9,000 | B ₹15,000 | ₹6,000 | ₹30,000 | ₹4,91,000 / ₹3,00,000 |
| Priya's physiotherapy, ₹30,000 OPD | Plan B first | B ₹15,000 | A ₹9,000 | ₹6,000 | ₹30,000 | ₹4,91,000 / ₹3,00,000 |
| Aarav's ACL surgery, ₹4,50,000 planned inpatient | **Plan A first (cashless)** | A ₹4,00,500 | B ₹49,500 | ₹0 | **₹49,500** | ₹90,500 / ₹2,50,500 |
| Aarav's ACL surgery, ₹4,50,000 planned inpatient | Plan B first | B ₹1,88,000 | A ₹2,62,000 | ₹0 | ₹4,50,000 | ₹2,29,000 / ₹1,12,000 |

**Family out-of-pocket is ₹6,000 under every ordering.** Plan B's physiotherapy wallet is separate from its sum insured, so its SI is untouched by the physiotherapy claim.

**Recommendation: Plan A first for the surgery.**

- **Cashless.** Plan A's network includes the surgeon's hospital; Plan B's does not. The family pays ₹49,500 at discharge (reimbursed by Plan B) instead of ₹4,50,000.
- **Same total.** Each insurer works out its own payable independently, so out-of-pocket does not change with the order. The order changes cash flow and which policy's cover is used up.
- **The trade-off the agent states.** Plan A (Priya's own policy) keeps only ₹90,500 of its floater for the rest of the policy year, against ₹2,29,000 if Plan B goes first. Choosing Plan A is a ₹90,500 trade of future cover for present cash.
- **Deductible rollover.** The ₹10,000 of Plan A's family deductible that Priya's physiotherapy used leaves ₹5,000, so Plan A's deductible on the surgery is ₹5,000 rather than ₹10,000: (₹4,50,000 − ₹5,000) × 90% = ₹4,00,500. The order the claims reach the insurer matters here: filing the surgery's pre-authorization before the physiotherapy claim would have Plan A approve (₹4,50,000 − ₹10,000) × 90% = ₹3,96,000.
- **Physiotherapy** ties on every measure, so the agent uses the convention that the patient's own policy goes first. The claim is time-sensitive under the assumed 30-day window (file by 20 Dec 2026), though IRDAI bars rejecting a claim for delayed intimation alone.

## Scenario variants

Each file in `scenarios/` changes the inputs, the insurers' behaviour or the question. Run one with `uv run python -m duco run --variant <name> --approve`. A test asserts that each variant takes its own path through the graph.

| Variant | What it changes | What happens |
|---|---|---|
| `main` | Nothing: both policies, the four inputs as read, Insurer2 queries the first pre-auth | Full path: letters, approval, a query loop, outputs. Family pays ₹6,000, ₹79,500 upfront. |
| `single_policy` | Plan B has lapsed (eligibility says not in force) | One payer order per claim and no second payer. Physiotherapy: Plan A ₹9,000, you pay ₹21,000. Surgery: Plan A ₹4,00,500, you pay ₹49,500. Family pays ₹70,500. No Plan B letter, no query loop. |
| `insurer_503` | Plan A's first eligibility call returns 503 | `fetch_coverage` retries ("attempt 1: unavailable; retrying in 0.5s") and recovers. Same numbers as `main`. |
| `blurred_invoice` | The invoice total reads ₹3,000 instead of ₹30,000 | Line items (₹30,000) no longer match the stated total. Two re-reads cannot fix it, so the run pauses at `human_review`. Correcting the total and continuing gives the `main` numbers. |
| `room_upgrade` | Aarav picks the single room, ₹4,500 a day, above Plan B's ₹3,000 cap | Same route as `main`, different money: Plan B deducts ₹1,50,000 proportionately. Its ₹2,50,000 ACL sub-limit still binds, so the family total stays ₹6,000. |
| `oop_only` | The question only asks how much the family pays | `needs_preauth` routes straight to outputs: no letters, no approval, no filing, no audio. |
| `naic_comparator` | Labelled US comparator mode: Plan B is an assumed non-duplication secondary, and the NAIC §6D(1) order goes first | Ordering now changes out-of-pocket. Family out-of-pocket in the NAIC order is ₹15,000, ranging from ₹6,000 to ₹64,500 across orders. Under IRDAI it is ₹6,000 under every order. |

## How the agent works

- **State-driven routing.** Which node runs next depends on the task plan, validation results, confidence and insurer API responses, not on a fixed sequence. The planner reads the question and the documents and picks the intents, so some questions skip the letter branch entirely.
- **Grounded validation loops, bounded.** Every loop is triggered by an external check, never by the model critiquing itself: arithmetic and evidence quotes for extraction, the local code tables for coding, invariants for the maths, the insurer's own adjudication as a cross-check, and a Part C checklist for letters. Each loop retries at most twice, carries a hint saying how to fix the input, and then escalates to a person. A retry redoes only the failed document or claim.
- **Dual-pass extraction.** A field-guided pass and an independent free-scan pass each read the image. A value is auto-accepted only when both agree and the line items sum to the stated total; model self-rated confidence is not used as the signal. Every field carries an evidence quote. MRI findings are quoted verbatim and kept only if the quote is found in the PDF text layer ([ADR-0004](docs/adr/0004-openai-responses-api.md)).
- **Retrieve-then-rank coding.** Candidate ICD-10-CM, WHO ICD-10 and CPT codes are retrieved from local tables, the model picks among them, and a validator rejects any code not in the table or not supported by the ICD-to-CPT crosswalk. Specificity is never inferred: laterality comes from the MRI text, and missing exam findings stay as `[to be completed by treating surgeon]`.
- **Deterministic money engine.** `duco/cob/` is pure Python. Money is integer paise, percentages use `Decimal` with `ROUND_HALF_UP`, and amounts print with Indian digit grouping. The settlement order is admissible (sub-limits first), deductible, co-pay, then the sum-insured or wallet cap. **The LLM never computes money**; it may only quote numbers the engine produced ([ADR-0003](docs/adr/0003-deterministic-money-engine.md)). Every adjudication must pass the invariants in `duco/cob/invariants.py`: payments plus out-of-pocket equal the bill, no payer pays more than its own benefit, the second payer never exceeds the remaining balance, nothing is negative, accumulators never decrease, and sum insured and sub-limits are never exceeded.
- **Ordering optimizer.** The agent enumerates every legal payer ordering, runs the engine on each in date order, and ranks them on out-of-pocket, then upfront cash (cashless needs a network hospital), then cover kept for the rest of the year. It states why the winner won and what it costs.
- **Mock insurer API.** Two in-process insurers speak FHIR-shaped eligibility, claim and communication resources. Deterministic fault injection (timeouts, 429, 503, stale accumulators, a dropped field, "not in force") makes each failure happen on the same call every run. Insurer2 pends the first pre-auth with a query asking for the MRI, and the agent attaches it and resubmits.
- **Two interrupts.** `approval_gate` pauses before anything reaches an insurer. A no sends nothing, and an unreadable answer is asked again, at most twice. `human_review` shows the failed checks, the values in doubt with the printed text each was read from, and the bill's line items. The person stops, or corrects a value and continues; the correction is recorded with old and new value, kept over later re-reads, and re-checked by the real checks.
- **Durable checkpoints.** Progress is saved to `runs/<id>/checkpoints.sqlite` at every step, so `duco resume` continues a paused run in a new process.
- **Hash-chained trace.** Every node entry and exit, tool call, retry, decision and interrupt goes to `runs/<id>/trace.jsonl`. Each event's hash covers the previous event's hash, so editing or dropping a line breaks the chain (`verify_chain`). A resumed run continues the same chain.

## Compliance and sources

IRDAI rules bind. India has no order-of-benefit hierarchy: the policyholder chooses the primary insurer, and the other insurer settles the balance under its own policy conditions. The US NAIC Model Regulation 120 is used only as a labelled comparator. Outputs may state a regulation only through an entry in [duco/compliance/regulations.md](duco/compliance/regulations.md), and a test checks that the entries parse and that nothing from its "never cite as current law" list appears outside the repeal entry.

| Entry | Source and clause | Used for |
|---|---|---|
| HI-18a | [IRDAI Master Circular on Health Insurance Business](https://irdai.gov.in/document-detail?documentId=4942918), IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024, Ch. I ¶18(a) | The policyholder chooses the primary insurer; the balance is settled "as per the policy conditions" |
| HI-15b | Same circular, Ch. I ¶15(b) | Cashless authorization decision "immediately but not more than one hour" |
| HI-16a | Same circular, Ch. I ¶16(a) | Final discharge authorization "within three hours" |
| HI-16b | Same circular, Ch. I ¶16(b) | Late discharge charges "borne by the insurer from shareholder's fund" |
| HI-17c | Same circular, Ch. I ¶17(c) | Insurers and TPAs "shall collect the required documents from the Hospitals" |
| PPI-B-docs | [IRDAI Master Circular on Protection of Policyholders' Interests](https://irdai.gov.in/document-detail?documentId=5625747), IRDAI/PP&GR/CIR/MISC/117/9/2024, 05.09.2024, Sec. 1 Part B, "At the time of claim" | No claim "rejected or closed for want of documents or for delayed intimation" |
| PPI-B-15days | Same circular, same part (paraphrase) | Claims that are not cashless are settled within 15 days of submission |
| PR-2024-9-1-d | [IRDAI (Insurance Products) Regulations, 2024](https://irdai.gov.in/document-detail?documentId=4590475), Gazette No. 206, 22.03.2024, Reg 9(1)(d) (paraphrase) | The 2016 Health Insurance Regulations were repealed from 1 April 2024 |
| NAIC-6D1 | [NAIC Coordination of Benefits Model Regulation MO-120](https://content.naic.org/sites/default/files/model-law-120.pdf), §6D(1) (paraphrase; **US comparator only, not Indian law**) | Used only by the `naic_comparator` variant: the plan covering the person other than as a dependent pays first |

**What is never cited as current law:** the IRDAI (Health Insurance) Regulations, 2016 (repealed by the 2024 Regulations above) and the 2020 Master Circular on Standardization of Health Insurance Products (repealed on 29.05.2024 by the 2024 Master Circular on Health Insurance Business). The old "multiple policies" wording in that 2020 circular survives here only as an assumed policy term.

Comparator and reference sources, in [docs/PLAN.md §11](docs/PLAN.md#11-sources-research-notes-dec-2026): the [NAIC Coordination of Benefits Model Regulation MO-120](https://content.naic.org/sites/default/files/model-law-120.pdf) (§6D order, §7 secondary), the IRDAI cashless request form (Part C), NHCX FHIR profiles, and the WHO ICD-10 browser.

## Assumptions

All synthetic, labelled as assumptions in every output, and served by the mock insurers from `duco/insurers/plans/*.json` (full table: [docs/PLAN.md §3](docs/PLAN.md#3-assumed-policy-schedules-synthetic-labelled-as-assumptions-in-every-output)).

| Term | Plan A (Priya's employer) | Plan B (Aarav's employer) |
|---|---|---|
| Sum insured | ₹5,00,000 family floater | ₹3,00,000 family floater |
| Deductible per policy year | ₹10,000 per person, ₹15,000 family | ₹15,000 per person, ₹25,000 family |
| Co-pay | 10% | 20% |
| Room rent cap | 1% of SI a day (₹5,000) | 1% of SI a day (₹3,000) |
| Sub-limit | none | ₹2,50,000 for arthroscopic ligament reconstruction |
| OPD physiotherapy | ₹20,000 per person per year, deductible and co-pay apply, draws from SI | ₹15,000 family wallet, no deductible or co-pay, separate from SI |
| Hospital network | Surgeon's hospital is in network (cashless) | Not in network (reimbursement) |
| Policy year | 1 Apr 2026 to 31 Mar 2027 | Same |

Also assumed: each policy covers amounts the other disallowed, settled independently under its own terms; planned admissions are intimated 48 hours ahead; reimbursement is filed within 30 days.

**Why deductibles are included.** Deductibles are uncommon in base Indian group (GMC) policies. The brief asks for cross-plan deductible handling and rollover, so we include them and say so. Each plan applies its own deductible independently and accumulators are never shared across plans. "Rollover" means carry-over within the policy year, in date-of-service order; the output states this definition.

## Testing

```sh
uv run pytest      # one test, the letter PDF, is skipped when DUCO_LETTER_PDF=0
```

| Kind | Where | What it proves |
|---|---|---|
| Golden | `tests/golden/` | The hand-computed PLAN §4 numbers, checked against the COB engine: payers, out-of-pocket, upfront cash, remaining SI |
| Invariants | `tests/unit/test_invariants.py` | Every engine result holds the money invariants, and each kind of violation is caught |
| Contract and node | `tests/unit/` | Each graph node and module in isolation, against fixtures in `tests/fixtures/`: engine, optimizer, insurer API and fault injection, perception, clinical coding, letters, audio, trace chain, durable runs, CLI |
| Scenario path | `tests/scenarios/` | Every variant runs the real graph and takes its own route; the room upgrade deducts proportionately |
| Offline replay | `duco run --replay` and the tests | The recorded live replies are replayed through the real checks. Tests never touch the network and read only the response cache. |

CI runs `uv sync --locked`, `ruff check`, `ruff format --check` and `pytest`.

## Repository layout

```text
duco/
  schemas.py        Pydantic contracts shared by every module
  config.py, llm.py settings; the one gateway for LLM calls (structured output, on-disk cache)
  runs.py           start and resume durable runs
  scenarios.py      scenario variant loader
  graph/            build.py (the StateGraph), nodes/, trace.py, replay.py, recordings/
  perception/       preprocess, vision, pdf, transcript, reconcile, assemble
  clinical/         coder, validate, data/ (ICD-10-CM, WHO ICD-10, CPT subset, crosswalk)
  insurers/         mock insurer API, client, fault injection, plans/{plan_a,plan_b}.json
  cob/              money, settlement, accumulators, orderings, optimizer, invariants
  compliance/       regulations.md (quoted clauses with sources), letter checklist
  outputs/          breakdown, sankey, letters/, audio, prerendered/
app/                Streamlit app
inputs/             the four mock documents
scenarios/          scenario variant definitions
scripts/            setup-dev.sh, generate_inputs.py, render_briefing_audio.py
tests/              unit/, golden/, scenarios/, fixtures/
docs/               PLAN.md, adr/
```

## Versions and releases

Releases follow [Semantic Versioning](https://semver.org/). Each one is an annotated `vX.Y.Z` tag on a merge commit on `main`, with its changes in [CHANGELOG.md](CHANGELOG.md). `uv run python -m duco --version` prints the installed version, and a test keeps it equal to `pyproject.toml`. Branches are deleted once merged: the merge commits keep their history, and a branch whose tip never reached `main` is kept as an `archive/<branch>` tag first. The pre-push hook accepts only those two tag shapes.

## Decision records

- [ADR-0001: One LangGraph StateGraph with tool nodes, not a multi-agent supervisor](docs/adr/0001-single-stategraph-agent.md)
- [ADR-0002: IRDAI rules are binding; NAIC is a labelled comparator](docs/adr/0002-irdai-first-cob-model.md)
- [ADR-0003: All money is computed by a deterministic engine in integer paise](docs/adr/0003-deterministic-money-engine.md)
- [ADR-0004: LLM calls use OpenAI's Responses API, with quote-then-verify for the MRI](docs/adr/0004-openai-responses-api.md)

The full design is in [docs/PLAN.md](docs/PLAN.md), and the build log, with the reasoning behind each decision, is in [WORKFLOW.md](WORKFLOW.md).

## Limitations

- **Letter PDFs need Pango and WeasyPrint.** Where they crash, set `DUCO_LETTER_PDF=0`; the HTML letters are still written.
- **The mock insurers live in memory.** A resumed run starts them afresh. That is safe at both pauses, because nothing reaches an insurer before approval; a real insurer API would keep its own state.
- **NAIC is a US comparator only.** It has no force in India, and its non-duplication method is not part of the IRDAI regime. The `naic_comparator` variant exists to show that ordering changes out-of-pocket under that method.
- **CPT descriptors are paraphrased.** They are AMA-licensed, so only the six codes the case needs are included, with our own descriptions.
- **The policy terms are synthetic.** The numbers show the method, not any real insurer's product.
- **Still unverified** ([docs/PLAN.md §11](docs/PLAN.md#11-sources-research-notes-dec-2026), not asserted in any output):
  - whether NCCI has a code-pair edit for 29888 and 29881;
  - the ICD-10-PCS codes for the procedures;
  - the year the contribution clause was abolished;
  - NHCX pre-authorization production status;
  - whether any IRDAI circular issued after September 2024 amends the two Master Circulars. None was found, but IRDAI's circular list could not be fetched automatically, so check it by hand (filter: Department = Health, from 29.05.2024).
