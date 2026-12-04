# Workflow Log

How DuCO-Agent was built: what we did, why we did it, and where a human made the call. Newest entries go at the bottom. The full design is in [docs/PLAN.md](docs/PLAN.md), and the big decisions are in [docs/adr/](docs/adr/).

---

### 1. Set up guardrails before writing any code
**What:** Feature branches only, Conventional Commits, a PR template, and git hooks that block commits and pushes to `main` and reject badly formatted commit messages. `main` starts with a single README commit, because a pull request needs a base branch to merge into.
**Why:** Commit hygiene and the PR workflow are evaluated. Hooks enforce the rules automatically instead of relying on memory.

### 2. Kept secrets out of the repository
**What:** The access token lives only in local git config. Personal credential helpers are switched off for this repo, and the rules forbid tokens in files, commits or PRs.
**Why:** GitHub automatically revokes a token that gets pushed, and a leaked token is a security risk.

### 3. Wrote a first plan, then stepped back
**What:** A first architecture plan was drafted quickly.
**Human call:** It rested on assumptions rather than research, so we paused before writing code.
**Why:** Fixing a plan is much cheaper than fixing code.

### 4. Researched in parallel
**What:** Three research agents ran at the same time:
1. how companies and open-source projects handle coordination of benefits and prior authorization, plus agent-architecture best practice;
2. Indian (IRDAI) and US (NAIC) insurance rules and the medical codes;
3. document extraction, medical coding accuracy, and output design.

**Key findings:**
- Nobody has published a coordination-of-benefits agent, so this is open ground.
- In India the policyholder *chooses* which insurer pays first. The US "who pays first" rules don't apply.
- LLMs get medical codes exactly right only 34–50% of the time unless they check against a code table.
- The industry pattern: AI gathers the facts, deterministic rules do the maths, humans handle exceptions.

### 5. Looked for existing skills before writing our own
**What:** Searched public skill registries and GitHub, and read the candidates: AWS's healthcare coordination-of-benefits skill, Anthropic's healthcare coding skills, LangChain's agent skill, and Matt Pocock's engineering skills.
**Human call:** The LangChain skill's freshness and publisher were questioned, so we checked. It is official and recent, but it steers toward a higher-level abstraction that would hide the step-by-step graph we want to show. Dropped.
**Decision:** Install nothing external. Write two project skills, `cob-india` and `clinical-coding`, from the research. Borrow two ideas: the PR template's summary/evidence/merge-danger sections, and ADRs.
**Why:** Public skills were US-focused or relied on tools we don't have, and every external skill costs context and needs to be trusted.

### 6. Redesigned around Indian rules
**What changed:**
| Before | After |
|---|---|
| US rule for "who pays first" | The policyholder chooses (IRDAI). The US rule is shown only as a labelled comparison. |
| Second plan pays only the difference over the first plan's payment (a US method) | Second plan settles the balance under its own terms: `min(balance left, what it would pay on its own)` |
| Promised a ₹94,000 saving from the right claim order | Out-of-pocket is the same (₹6,000) whichever order is used. Order changes **cash paid upfront** (₹49,500 cashless vs ₹4,50,000) and how much cover is left. |
| "Coinsurance", pre-auth per code | "Co-pay", pre-auth per hospital admission |
| US diagnosis codes only | US codes plus the WHO ICD-10 codes that Indian forms use |

**Why:** The case is set in Mumbai. Using Indian rules and explaining honestly where the order does and doesn't matter is more correct than an impressive-looking number.

### 7. Verified before publishing
**What:**
- A separate script recomputed every expected rupee amount from the policy terms. All four claim orderings matched the plan.
- **Human call:** Re-check the regulation quotes against IRDAI's own documents before pushing. This found that a 2020 circular we were quoting had been **repealed in 2024**. We corrected the citations and turned the repealed rules into clearly labelled policy assumptions.

**Why:** Compliance is evaluated, and one source had contradicted another, which is a warning sign. Every regulatory quote now points to a current primary source.

### 8. Recorded the big decisions as ADRs
**What:**
- [ADR-0001](docs/adr/0001-single-stategraph-agent.md): one LangGraph graph, not a team of agents.
- [ADR-0002](docs/adr/0002-irdai-first-cob-model.md): Indian rules first.
- [ADR-0003](docs/adr/0003-deterministic-money-engine.md): all money is computed by tested code, never by the AI.

**Why:** Reviewers can see why each choice was made, not just what was built.

### 9. Started this log
**What:** This file, plus a rule in `CLAUDE.md` to add an entry after every meaningful step.
**Why:** Reviewers can follow the process, and it doubles as a revision sheet.

### 10. Built the scaffold as a tracer bullet
**What:**
- One toolchain (uv, Python 3.13, ruff, pytest) with every dependency the plan needs declared up front.
- The shared data contracts in `duco/schemas.py`: money is strict integer paise, so a float or negative amount is rejected rather than rounded.
- The two assumed policy schedules as JSON, tested row by row against the plan.
- Sample case and strategy data matching the hand-computed numbers, checked against the settlement invariants.
- One test per hand-computed number. They are marked "expected to fail" until the settlement engine exists, but only for "not implemented", so a wrong number still fails.
- A stub agent graph that runs end to end and writes every step and routing decision, with its reason, to a tamper-evident trace.
- CI runs lint and tests, and checks PR titles and commit messages with the same script as the local hook.

**Why:** Both halves of the system can now be built in parallel against fixed contracts and sample data, and `python -m duco run` works from day one.
**Human call:** Python 3.13 instead of 3.12, because 3.12 isn't installed locally.

### 11. Generated realistic mock inputs from one content spec
**What:**
- A seeded script renders all four documents from one content spec: a skewed scanned invoice, a phone photo of the surgeon's estimate (perspective, uneven light, shadow), a two-page MRI PDF and a voice-note transcript.
- Tests check the spec against the sample case data, so the documents, sample data and hand-computed answers can't drift apart.
- Realism choices: no medical codes are printed (Indian bills don't carry them, so the agent must infer them), the admission date and surgeon's notes are handwritten, and the MRI states the side ("right knee") so nothing has to be guessed.
- The MRI PDF has a real text layer, so every quoted finding can be checked against the document and cited by page.

**Why:** Multi-modal extraction is graded. Inputs that are slightly messy, but consistent with known answers, test the extraction properly and keep the end-to-end numbers verifiable.

### 12. Built clinical coding as retrieve, then choose, then check
**What:**
- Local code tables hold only what this case needs, plus close relatives as deliberate distractors (other knee side, other tear types, other low-back-pain codes, a two-meniscus procedure). CPT is limited to six codes with paraphrased descriptions, because CPT wording is licensed.
- For each line and finding, the agent retrieves a few candidates; the AI chooses only among them; code then checks every choice.
- Errors go back for a retry with a hint: a code not in the table or not retrieved, a quote not found in the documents, the wrong knee side, a procedure without a diagnosis that justifies it, or duplicate codes.
- Detail the documents never state (assessment complexity, tear pattern) goes to a human instead of being guessed. It also lowers confidence, which comes from the checks, not from the AI's own rating.
- WHO ICD-10 codes for Indian forms are derived from the US codes by table lookup, never chosen by the AI.

**Why:** AI models code from memory poorly (34–50% exact). Restricting the choice to retrieved table entries, then checking it, turns coding into a verifiable step.

### 13. One gateway for every AI call
**What:**
- All model calls go through `duco/llm.py`. It asks for output in a fixed Pydantic shape and validates the reply before anything uses it.
- Every reply is saved to a local cache keyed by exactly what was asked, so the demo and tests replay answers without calling the API. Tests always run in offline mode, so a missing cache entry is an error, never a paid call.
- If a safety filter declines a request, the API retries on a recommended fallback model; a final decline is raised with its category so the agent can route the case to a person.
- The model stays Claude Sonnet 5.5, as the plan chose, and can be changed in one setting.

**Why:** One place to control cost, caching and failure handling. Graders can rerun the whole pipeline offline and get identical results.

### 14. Read the MRI twice and checked every quote
**What:**
- The MRI is read in two independent ways: a structured reading (facts and findings, each with a quote) and a separate citations reading, where the AI must point to the exact text. They can't be one request, so they are two calls.
- Code checks every quote against the PDF's own text and takes the page number from the PDF, not from the AI. An invented quote scores zero and triggers a retry.
- Confidence comes from agreement: 1.0 when both readings found the same finding, 0.6 when only the quote checks out. Disagreement between the readings goes to a person rather than looping.
- From the voice note, the AI writes a task plan (which outputs, which languages). Code checks it against the words actually spoken: a requested output the plan forgot triggers a retry, and an output nobody asked for goes to a person.
- The AI's replies use lists, not free-form keys, because the structured-output format drops free-form keys silently. This was found by reading the SDK, before any paid call.

**Why:** Grounded evidence and two-pass agreement are more trustworthy than the AI rating its own confidence, and the task plan decides which parts of the agent run.

### 15. Built the settlement engine test-first
**What:**
- Plain code settles each claim in the IRDAI order: what is admissible, then the deductible, then the co-pay, then the cover limit. The second insurer pays the smaller of the balance and its own share.
- Claims run in date order, and each insurer tracks only its own deductible and cover used, so a deductible met on the first claim carries into the second.
- After every settlement a checker confirms the money adds up, no insurer pays past its own limit, and nothing goes negative. Any failure becomes an issue the agent can route.
- The engine tries every insurer order for both claims and ranks them by out-of-pocket, then cash paid upfront, then cover left for the rest of the year.

**Why:** Money is graded on exactness, so no AI touches the numbers. The hand-computed expected answers, written before the engine, now pass against it.

**Human call:** Three readings of the mock policy terms were confirmed: Plan A's outpatient limit caps what is admissible, Plan B's wallet applies at the final cap, and Plan B as second insurer counts its full deductible as met.

### 16. Stopped a reading from vouching for itself
**What:**
- A review of the MRI and transcript readers found that a value sitting inside its own quote counted as a second reading, so one pass could score full confidence.
- Now only the separate cited reading can confirm an MRI field, and it is asked to quote the patient, scan, study and history lines too. Transcript facts are read once, so they top out at "quote verified".
- Short passages like "right knee" no longer count as two readings agreeing, and a bare "how much" no longer counts as asking for out-of-pocket.

**Why:** Confidence decides whether a person has to check a value, so it must come from independent evidence, never from the model agreeing with itself.

### 17. Built mock insurers that can fail on purpose
**What:**
- Two mock insurers speak a small slice of FHIR, the format India's claims exchange (NHCX) uses: an eligibility check with cover used so far, a network check (cashless or reimbursement), pre-auth and claim submission, and a "query" message asking for documents.
- Each insurer settles with the same engine and plan files as the agent, so its answer is an independent cross-check. It remembers settled claims, so the physiotherapy deductible carries into the surgery, and a resubmitted claim is never paid twice.
- Named scenarios make chosen calls fail: a timeout, a server error, a rate limit, out-of-date figures, a missing field, or a query instead of an approval. Random failures use a seed, so a run always fails the same calls.
- A small client turns every reply into a checked data object and every failure into a named error. It retries the ones worth retrying, waits as long as the insurer asks, and logs every attempt for the run trace.

**Why:** The agent needs real failures to show its retry, query and human-review paths, and the graders need to see the same run twice. Tests run the whole golden case through the insurers with no network.

### 18. Made the surgeon's estimate look like a real phone photo
**What:**
- The estimate photo was a flat, evenly lit page, so the image reader had nothing real to correct. It is now a folded, slightly curled page on a wooden desk, with a coffee ring, a pen, a thumb pinning the corner, lens bowing, room light and an arm's shadow.
- The first version came out washed out: pale ink and a white thumb. Measuring each step showed two library effects were brightening and draining colour from the whole picture, so they were replaced with simple ones that only darken, like real shadows do.
- Only the estimate image changed. The other three inputs regenerate identically, and a plain OCR pass still reads every amount.

**Why:** Multi-modal reading is graded, and a reader that only ever sees a perfect scan proves little. The case's numbers stay exactly as the expected answers assume.

### 19. Redrew the estimate to look like a real Indian hospital estimate
**What:**
- A real hospital bill estimate was shared as a reference (used for its layout only; none of its details were copied). Real estimates are bordered forms that price every bed category side by side, list what the package includes, mark extras "as per actual" and add a GST note.
- The mock estimate now has that shape: standard, twin and single columns, with twin ringed and ticked by hand and its total written out in words. The case's numbers are unchanged.
- The single room costs more per day than Plan B's room-rent cap, so reading the wrong column would change the answer. Tests pin that the marked column is the case and that the trap is real.
- A plain OCR pass reads very few amounts from a bordered grid, so it can only be a weak extra signal; the vision reader has to do the work.

**Why:** A reader that only meets one clean amount per line proves little. Picking the patient's column is what a claims assistant really has to get right.

**Human call:** Use the three-column layout, with the twin column as the patient's choice.

---

### 20. Read each bill image twice and let arithmetic decide
**What:**
- Before reading, a photographed page is found by its print rather than its brightness, so a blank sheet lying under it is no longer mistaken for the page. A flat scan is only straightened.
- The first reading is told which fields to find. The second just transcribes every label and every priced cell, so it doesn't know what the first one is looking for. A value counts as confirmed only when both readings saw it.
- Code then checks the money: the lines add up to the total, the total matches the amount written in words, the number of physiotherapy sessions billed matches the session log, and every printed weekday matches its date.
- On the estimate, both readings must agree on which bed category is ringed by hand. The single-room column adds up correctly on its own, so arithmetic alone would not catch that mistake; the hand mark and the amount in words do.
- A failed check is retried with a hint to the first reading only. A disagreement between the two readings goes to a person.

**Why:** A model's confidence in its own reading is not a reliable signal. Two independent readings plus sums that must add up are signals that can be checked.

---

### 21. Drew where the money goes, from the engine's numbers only
**What:**
- A flow chart shows each bill splitting into what Plan A pays, what Plan B pays and what the family pays, with the rupee amount printed on every block so it still reads as a picture or a printout.
- A bar shows "you pay ₹79,500 now, ₹6,000 after reimbursement" per claim and for the family, and notes the ₹4,00,500 the hospital settles directly with the insurer.
- A web page version of the breakdown table marks the recommended order for each claim and lists the reasons, the trade-off and the assumptions. It also serves as the table view behind the charts.
- Each payer keeps one colour in every visual, whichever order it pays in. The colours were checked with a colour-blindness tool, and because two of them are pale on white, every block carries its amount as text.
- The charts refuse to draw a claim whose payments plus the family's share don't add up to the bill.

**Why:** People trust a number they can follow. The pictures only redraw what the settlement engine already worked out, so they can never disagree with the table.

### 22. Wrote the pre-auth letters from checked facts, then checked the letters
**What:**
- Each insurer gets its own letter for the planned surgery. The insurer that pays first gets a cashless request. The other gets notice of the admission and a request to pay the balance later.
- No AI writes the letters. Amounts come from the settlement engine, codes from the code tables, injury details and MRI findings from the readers' verified quotes, and regulation text from a new registry. The registry holds only quotes that were checked against IRDAI's own documents, each with its source and paragraph.
- Anything the documents don't say, such as knee examination results or the surgeon's registration number, is left as a highlighted gap for the surgeon to fill in.
- A 14-point checklist based on the IRDAI cashless request form then checks each letter: both policies named, each insurer's role, valid codes, MRI quotes word for word against the PDF, no invented examination results, an itemised estimate that adds up, amounts matching the engine, only recorded regulations, assumptions labelled. Each check has a test where it must fail.
- An AI reviewer reads the clinical sections as a second opinion. Anything it flags must quote the letter word for word, it never edits the letter, and what it flags goes to a person.

**Why:** A pre-auth letter is a legal and medical document, so a fact that sounds right but isn't is worse than a gap. Building it only from checked parts, then checking the result, keeps every sentence traceable.

---

### 23. Spoke the result as a short briefing in English and Hindi
**What:**
- A one-and-a-half-minute spoken summary tells the family which plan to use first, what they pay now and in the end, and which dates to keep. It is built from sentence templates; every amount comes from the settlement engine and every date from the plan terms, so no model writes or rounds a number.
- Readability is measured on what the listener hears, with amounts spelled out ("four lakh fifty thousand rupees"). The English must score grade 6–8 on two formulas. To get there, deadlines name the person ("Send Priya's claim") instead of repeating "surgery" and "physio".
- There is no Hindi grade formula, so the Hindi script is checked for sentence length, duration and stating exactly the English amounts. That limit is stated, not hidden.
- If a check fails, both languages retry together with a shorter script, so they always carry the same numbers. An amount the engine never produced stops the script and is never voiced. Anything still failing goes to a person.
- Speech uses free Indian English and Hindi neural voices. Offline, or if speech fails, a committed recording is played only when a stored fingerprint shows it says exactly this script. The real recordings are 80 s and 87 s, and their length is checked again against 90 s.
- Assumed deadlines are said aloud to be assumptions from the plan terms, not law.

**Why:** Some family members would rather listen than read. A spoken number that is wrong or hard to follow is worse than none, so the voice only reads checked numbers in plain words.

**Human call:** Hindi as the second language, a 90-second limit, and an honest "no Hindi grade formula" instead of a borrowed English one.

---

### 24. Settled the case inside the agent, with the insurers answering live
**What:**
- The agent now asks both mock insurers for each person's eligibility, the cover already used this year and whether the hospital is in network, then lists every payer order IRDAI allows, runs every combination through the settlement engine, ranks them and checks every rule before anything moves on.
- Every insurer call is logged, including each retry. A brief outage, a rate limit, a stale answer or a malformed reply is retried and the run carries on. An outage that outlasts the retries sends the case to a person instead of guessing.
- A problem that trying again cannot fix now goes straight to a person. The settlement engine gives the same answer every time, so rerunning it after a failed check would only waste the retry budget.
- The engine's four strategies match the hand-checked ones exactly: the same payer order, amounts, ranking and cover left for each claim.
- A small engine bug turned up: a patient no policy covers crashed the order list instead of producing a clear refusal. It now gives the clear refusal, with a test.
- The command line takes a scenario name, so each failure path can be shown on demand.

**Why:** Getting coverage from the insurer, not from a file, is what makes the agent's next step depend on what the outside world says. Knowing which failures are worth retrying is what keeps retries from looping uselessly.

---

### 25. Drafted, checked and delivered everything from inside the agent
**What:**
- After settling the case, the agent now drafts both pre-auth letters, runs the 14-point checklist on them and writes the files into the run's own folder: the breakdown page, the cost-flow chart, the "you pay" bar, the letters and the spoken briefing.
- It only makes what was asked for. A question about cost alone gets the charts and no letters, and the briefing is spoken only in the languages requested.
- The letters are built from templates, so drafting them again gives the same letter. A failed checklist item therefore goes to a person instead of round the loop.
- When the AI second opinion on a letter can't run (offline, with no saved reply), the letter is still delivered, and the missing review is flagged for a person rather than blocking the run.
- Until the real document readers are connected, stand-in readers return the same checked MRI and estimate readings the letter tests use, and a test checks every quote against the MRI report.

**Why:** Each output is useful only if it comes out of the same run, from the same numbers, with any gaps clearly flagged. One folder per run keeps the trace, the letters, the charts and the audio together.

---

### 26. Moved every AI call to OpenAI without changing what the agent checks
**What:**
- No Anthropic key is available, so the one AI gateway (`duco/llm.py`) now calls OpenAI's Responses API, asking for a strict JSON shape built from the same Pydantic models. Nothing outside the gateway and the MRI reader had to change. This replaces the model choice in entry 13.
- OpenAI has no document citations, so the MRI's second reading now copies each finding word for word. Code keeps only the quotes it can find in the PDF's own text. Anything else is dropped and flagged, which replaces the citations call in entry 14.
- Every failure still arrives as the same error types, so the graph's retry and human-review routing is untouched. Old cached replies can never be replayed as new ones, because the cache key names the provider.
- Every AI step was run once live: the MRI, both bills, the voice note, the coder and the letter review. Every quote the MRI reading returned was found in the PDF, and the coder picked exactly the expected codes. All tests pass offline.

**Why:** The agent's trust comes from deterministic checks against the source documents, not from any one provider's features. Moving that check into code keeps it provider-neutral.

**Human call:** Switch to OpenAI, keep every feature working, and make the change as new commits rather than rewriting shared history. See [ADR-0004](docs/adr/0004-openai-responses-api.md).

---

### 27. Merged the provider switch, and recorded a review on every merged pull request
**What:**
- Before merging the letters wiring (#24) and the OpenAI switch (#25), both were tested together on a scratch copy first. The only conflict was this log, where both added an entry.
- After merging, a real test bug showed up. Two tests read the developer's own saved AI replies, so once a live letter review had been saved, they failed on that machine while CI, which has none, stayed green. Tests now get an empty reply cache of their own.
- Fifteen merged pull requests had no review comment, which the workflow requires. Each now has one, marked as a post-merge review and pinned to the commit it reviews. Each review was checked against the code, the CI history and the first live run.
- The reviews left four follow-ups:
  - **MRI confidence:** the referring doctor's line is never quoted by the second reading, so the whole MRI reading scores 0.6 even when both readings agree.
  - **Regulation sentence:** the ordering explanation still writes its IRDAI sentence inline instead of taking it from the recorded regulations.
  - **Test dependency:** a test library that the tests import directly should be declared.
  - **Hospital name:** the estimate's hospital name could be checked against the insurer's network list instead of needing both readings to copy it.

**Why:** A review records what was actually checked, and the test bug shows why. It only appears once the agent has run live, which CI never does.

**Human call:** Merge both, comment on every pull request, and keep the documentation current so every open item is tracked.

---

### 28. Fixed the follow-ups the reviews found
**What:**
- **Second readings now quote every line they have to check.** The second MRI reading was never asked for the referring doctor's line, and the second bill reading only copied labelled values. So the hospital name, the hand-written notes and the session log went unchecked, and correct values scored 0.6.
  - The MRI's list of lines to quote is now tied to the fields the first reading reads, and a test keeps the two in step.
  - The bill reading now copies unlabelled text too, still without seeing the first reading's answers.
- **What the live re-runs showed.** Two fresh live runs of each document:
  - The MRI and the physio invoice were fully verified both times.
  - The surgeon's estimate was fully verified once. The other time, the check flagged a real misread: the second reading took the hand-written admission date as the 13th. That is a Sunday, while the note says Tuesday, which the 15th is.
- **The ordering explanation now quotes the recorded IRDAI clause** word for word through the regulations file, as the letters do, instead of its own paraphrase.
- **Test tooling:** a test library the tests use is now declared, and test runs no longer leave an empty folder behind.

**Why:** A value that is right but unchecked is still unchecked. The second reading only adds trust for what it is actually asked to read.

**Human call:** Fix every follow-up, the second reading of the doctor's line first, and review everything before committing. Keeping the full IRDAI quote rather than writing a shorter paraphrase avoids a new reading of the regulation.

---

### 29. Built the claims from what the readers actually read
**What:**
- **Claims are now assembled from the readings, not from hand-made cases.** Plain code turns each verified bill into a claim: amounts into paise, dates, the patient's policy id and the provider's id from a small mock registry. Nothing is guessed.
  - An amount, date or total that can't be parsed is an error, so that document is read again with a hint.
  - A patient on no policy, an unknown provider, an MRI of the other knee or a scan dated after the admission goes to a person.
- **The agent now reads and codes for real.** The stubs are gone: the voice note sets the task plan, each bill and the MRI are read, the claims are assembled, and each claim is coded.
  - A retry re-reads only the documents that failed, and re-codes only the claims that failed, with the check's hint in the prompt.
  - A reader or coder that can't be reached sends that document or claim to a person instead of failing the run.
- **Tests replay recorded live readings,** so the readings assembled in tests are the ones the live models really returned, and they settle to the same numbers as PLAN §4.
- **The full run now starts from the four input files.** Replaying the recorded live replies, it gives the PLAN §4 result: ₹6,000 family share, ₹79,500 paid upfront, Plan A ₹4,00,500 cashless and Plan B ₹49,500 for the surgery.

**Why:** The end-to-end numbers only mean something if they come from the documents. Hand-made cases would hide a misread.

---

### 30. Asked a person before anything reaches an insurer, then filed in date order
**What:**
- **The agent pauses for approval.** Before anything is sent, the run stops and shows the whole filing plan: which claim goes to which insurer, in what order, the amount the engine expects each to pay, and any letter check still open.
  - The run resumes with the person's answer. An answer it can't read is asked again, at most twice, then goes to a person. If the person says no, nothing is sent and the outputs are still delivered.
  - At the command line it asks yes or no. `--approve` answers yes; without a terminal or `--approve`, it waits with nothing sent.
- **Claims are filed in date-of-service order, first insurer before second.** Priya's physio claim goes to both insurers before Aarav's surgery pre-auth.
  - Every insurer answer is compared, field by field, with the engine's figures. A difference stops filing and goes to a person, because the same terms on the same history can't give another answer on a retry.
  - The second insurer is told what the first actually paid.
- **Insurer queries are answered.** Insurer2 asks for the MRI before registering the intimation. The agent replies with the report and then files the rest of the plan. A request for a document the run doesn't have goes to a person.
- **Result on the main case:** physio ₹9,000 from Plan A and ₹15,000 from Plan B; surgery ₹4,00,500 cashless from Plan A and ₹49,500 from Plan B after the MRI query. Every figure matches the engine.

**Why:** Sending a claim is hard to take back, so a person decides. The order matters for the money too: if the surgery pre-auth went first, Plan A would approve ₹3,96,000, because it doesn't yet know the physio claim met ₹5,000 of the family deductible. A test shows the agent catches that gap and stops.

**Human call:** File in date order, physio claim first, so every insurer figure matches the engine, rather than sending only the surgery pre-auths and explaining a ₹4,500 gap.

### 31. Made the agent runnable offline from a fresh clone
**What:**
- The live replies recorded from the AI model now ship with the code, and `duco run --replay` reads and codes with them. Every check still runs on them; only the AI call is replayed.
- Without it, a fresh clone with no API key and no saved replies stopped at human review on every document.
- In replay mode the AI's clinical review of the letters is skipped and the trace says nothing about it; the deterministic letter checklist still runs.

**Why:** Anyone checking the work, and the scenario runs to come, must be able to reproduce the PLAN §4 answer without an API key or another machine's cache.

### 32. Proved the path depends on the input with scenario variants
**What:**
- `scenarios/` holds six variants of the case. Each changes one thing (an input, the insurers' behaviour or the question) and runs the real agent offline on the recorded readings.
  - **Blurred invoice:** the total reads as ₹3,000, the line items no longer add up, two re-reads fail, and a person takes over before any money is worked out.
  - **Only one policy in force:** Plan B has lapsed, so the agent leaves it out; the family pays ₹70,500 instead of ₹6,000.
  - **Insurer 503:** the first eligibility call fails and the client's backoff recovers it.
  - **Room upgrade:** the single room is above Plan B's room cap, so Plan B deducts ₹1,50,000 proportionately. Its ₹2,50,000 ACL sub-limit still binds, so the total doesn't move.
  - **Out-of-pocket only:** no letters, no approval, nothing filed.
- A test checks that every variant takes a different route (nodes entered plus retries), except the room upgrade, whose difference is in the settlement.

**Why:** An agent's path should depend on what it finds. Running the same graph on changed inputs, and showing the routes differ, is the direct evidence.

---

### 33. Let a person take over or correct a misread value, then carry on
**What:**
- Human review is now a real pause, like the approval gate. The person sees the failed checks, the values in doubt with the printed text each was read from, and the bill's line items.
- They answer **stop** (they handle the case; nothing more is settled or sent) or **continue**, optionally with corrected values. A correction is marked as confirmed by a person, recorded in the trace with the old and new value, and kept in the state so a later re-read cannot undo it.
- The run goes back to the step that escalated, with that step's retries reset. A corrected reading is checked again rather than read again.
- On the blurred invoice, correcting the total from ₹3,000 to ₹30,000 settles to the main-case numbers: the family pays ₹6,000.
- An answer it can't use is asked again, at most twice, then the case stays with the person. `--approve` never answers human review.

**Why:** Stopping at "a human would look at this" leaves the work unfinished. Letting the person fix exactly what was misread, then rerunning the real checks, keeps them in control without redoing the case by hand.

---

### 34. Made paused runs survive the process that started them
**What:**
- Every run now saves its progress to `runs/<id>/checkpoints.sqlite` and its options (variant, insurer scenario, replay, inputs) to `runs/<id>/run.json`.
- `duco resume <id> --approve` or `--answer '<json>'` rebuilds the agent with the same options and carries the run on from where it paused, at the approval gate or at human review.
- The trace carries on the same tamper-evident chain: a resumed run appends to it with no gap in the numbering, and the chain check still holds.
- Tested by pausing in one run object, dropping it, and resuming from the files alone; also run by hand as three separate commands (pause, correct the blurred total, approve), which ended at the main-case ₹6,000.

**Why:** A person rarely answers in the same minute. A pause that only lives in memory is not really a pause: the approval or the review would be lost when the terminal closed.

**Limit:** the mock insurers live in memory, so a resume starts them afresh. That is safe because nothing reaches an insurer before approval; a real insurer API keeps its own state.

---

### 35. Showed when payer order would change out-of-pocket: the US comparator
**What:**
- A new variant, `naic_comparator`, settles the same case under the US NAIC model rules. It is labelled "US comparator (not Indian law)" everywhere and nothing is filed.
- NAIC §6D(1) puts the plan that covers the person as an employee first: Plan A for Priya's physio, Plan B for Aarav's surgery. The birthday rule is for dependent children only, so it is never used for spouses.
- Assumed plan design: Plan B coordinates as a **non-duplication** secondary (its own benefit less what the first plan paid). Plan A stays a standard secondary.
- Hand-computed before coding, and matched exactly by the engine and the tests:
  - Physio ₹30,000. A then B: 9,000 + (15,000 − 9,000) → Priya pays **₹15,000**. B then A: 15,000 + min(15,000, 9,000) → **₹6,000**.
  - Surgery ₹4,50,000. A then B: 4,00,500 + max(0, 1,88,000 − 4,00,500) → Aarav pays **₹49,500**. B then A: 1,88,000 + min(2,62,000, 4,00,500) → **₹0**.
  - Family: **₹15,000** in the NAIC order. Across all orders it ranges from ₹6,000 to ₹64,500; under IRDAI it is ₹6,000 whichever order.
- The IRDAI numbers in PLAN §4 do not move, and a test checks that.

**Why:** Under IRDAI each insurer settles on its own terms, so out-of-pocket ties across orders. Showing a regime where order does matter explains why the agent's Indian recommendation turns on cash flow, not on the total.

**Human call:** which plan is non-duplication is an assumption, chosen so the comparison is visible. It is labelled as plan design, not a NAIC rule.

---

### 36. Built the Streamlit app
**What:**
- `app/streamlit_app.py` is a front end for the agent: pick the documents (bundled or uploaded), a scenario variant, replay or live mode and an optional request, then run.
- The agent runs in a background thread while the page shows its trace as a live timeline, with badges for decisions, retries, pauses, resumes and errors.
- At the approval gate the page shows what would be sent to whom and asks for approve or decline. At human review it shows the issues, each value in doubt with the text it was read from and the line items, and takes corrections (the stated total in rupees, converted to whole paise only as an input) or a hand-over. The run then resumes, and may pause again.
- The result view shows the family's total, the cash paid upfront and each plan's sum insured left, then the recommendation with its reasons, trade-offs and labelled assumptions, and tabs for the breakdown, cost flow, "you pay" bar, letters, audio and the trace with its hash-chain check. A US comparator headline gets a banner saying it is not Indian law.
- Tested headlessly with Streamlit's `AppTest` in replay mode: the main case reaches the approval pause, approval shows ₹6,000 total and ₹79,500 upfront, and the blurred invoice shows the review form. Tests run on the page's own thread through an environment flag.

**Why:** Output and usability are graded, and the pauses are the part of the design a person must be able to act on. Every amount on the page is an engine value from the run's state, and charts reuse the existing figure builders, so the page cannot disagree with the letters or the trace.

**Limit:** replay mode shows the recorded reading of the bundled case, so uploaded files only mean something in live mode.

---

### 37. Wrote the README
**What:**
- Wrote the project README: what the agent does, the graph as a diagram that follows `duco/graph/build.py` edge by edge, how to run it (offline replay, scenario variants, resume, live, Streamlit), where outputs land, the results table, the scenario variants, how the agent works, sources, assumptions, testing, layout, ADRs and limitations.
- Took every figure from PLAN §4 or from a fresh run of the commands it documents: the main case, each scenario variant, and the pause and resume on the blurred invoice. Every regulation comes from `duco/compliance/regulations.md`.

**Why:** The README is the first thing a reviewer reads, and the last open item in the definition of done. Documenting only commands that were actually run keeps it from drifting away from what the code does.

---

### 38. Audited the whole project and released 1.0.0
**What:**
- Audited main end to end: lint, format, the lockfile and all tests; every scenario variant and a resume from a new process run as the README describes; each graph edge checked against the routing rules; every LLM call goes through the gateway with a schema; no keys or local-only files anywhere in the history; the Streamlit app checked in a browser.
- Found and fixed two problems: the you-pay chart cut off its row names, and the pre-push hook rejected every tag because it read tags as branches.
- Released 1.0.0: the version in `pyproject.toml`, `duco --version`, a CHANGELOG, and a `v1.0.0` tag on the merge commit. Stale branches are deleted; the two whose tips never reached `main` are kept as `archive/` tags.

**Why:** A release tag should name one tested state of `main`, and the version a user sees should match it. Merged branches add noise without adding history, because the merge commits already keep it.

**Human call:** Delete the stale branches and tag the release as 1.0.

---

## Quick revision: questions to be ready for
- **Why is it agentic and not a pipeline?** Each next step depends on what the tools return. Checks fail into retry loops, the agent compares alternative claim orders, it pauses for a human when unsure, and every decision is written to a trace.
- **Why one graph instead of many agents?** All steps share one case file, and benchmarks show that handing work between agents adds errors and cost at this size.
- **Who pays first?** In India, whichever insurer the policyholder chooses. The other insurer settles the balance under its own policy terms.
- **Why does the order not change out-of-pocket?** Each insurer works out its share independently, so the total covered is the same either way. The order only changes cashless eligibility, cash paid upfront, and which policy's cover gets used.
- **How do you keep the maths right?** Integer paise, a deterministic engine, hand-computed test cases, invariant checks, and a cross-check against the mock insurer's own calculation.
- **How do you avoid wrong medical codes?** The AI picks only from codes retrieved from a local table, a validator rejects anything not in it, and low-confidence picks go to a human.
- **How can every module start before the ones it depends on exist?** Shared contracts are frozen first, and sample data that matches the hand-computed answers stands in for missing modules. The expected-answer tests are written before the engine, so it is built test-first.
- **How do you know the trace is trustworthy?** Each event's hash covers the previous event's hash, so editing or deleting a line breaks the chain.
- **How do you know the mock documents are consistent?** One content spec generates them, and tests compare it with the sample case data that the expected answers are built on.
- **How do you know an extracted fact is real?** Its quote must appear in the document text, its page comes from the document, and an independent second reading must find it too, or a person checks it.
- **If out-of-pocket is the same either way, how do you pick the order?** Ties break on cash paid upfront (cashless at a network hospital), then on how much cover each family keeps for the rest of the year.
- **How do you test failure handling without a real insurer?** The mock insurers fail on cue from a named scenario or a seed, so a timeout, an outage or a document query happens on the same call every run, and tests check that the agent retries, recovers or hands over to a person.
- **How do you stop the agent reading the wrong column of a bill?** A second, unguided reading must agree on which column is marked by hand, and the total must match the amount written in words. The wrong column can add up perfectly, so arithmetic alone is not enough.
- **How do you stop a letter inventing medical facts?** It is assembled only from checked parts, gaps stay as marked gaps for the surgeon, and a checklist tests every quote against the MRI report and flags any examination finding nobody recorded.
- **What did you do when sources disagreed?** Went to the primary IRDAI documents, found a repealed circular, and corrected the design.
- **How do you know a spoken briefing is easy to follow and right?** Amounts are spelled out before grading, so the grade measures what is heard. English must score grade 6–8, Hindi must match the English amounts exactly, and a recording is reused only if its fingerprint matches the script.
- **Why not retry every failed check?** Only when trying again can change the answer. A brief insurer outage can clear, so it is retried. The settlement engine gives the same answer every time, so a failed maths check goes straight to a person.
- **What happens when the AI part is unavailable?** The deterministic work still finishes. The letters, charts and audio are delivered, and the missing AI check is flagged for a person in the trace instead of being skipped silently.
- **What happens if you have to change AI provider?** Only the gateway changes. Every reply is checked against the documents and code tables in code, so the checks, the routing and the tests stay the same. The MRI's quotes are verified against the PDF text by code rather than trusted from the API.
- **How do you know merged work was reviewed?** Every pull request has a review pinned to the commit it checked, saying what was run and what was found. Reviews written after merging say so, and anything they find is logged as a follow-up.
- **Why did a correct value only score 0.6?** The second reading had never been asked for that line, so nothing independent backed the value up. Every field the first reading reads now has its line asked for by the second, and a test keeps the two lists in step.
- **Does a retry redo the whole run?** No. Each failed check names its document or claim, so only that document is read again, or only that claim is coded again, with the check's hint added. Everything that passed is kept.
- **Why does the order you file claims in change what an insurer pays?** The deductible is shared by the family. An insurer only counts what an earlier claim met once that claim reaches it. Filing the physio claim first lets Plan A approve the surgery at ₹4,00,500; sending the pre-auth first gets ₹3,96,000.
- **How does a person stay in control?** The run pauses before anything is sent and resumes only with an answer. A no sends nothing, and an answer it can't read is asked again, at most twice, then goes to a person.
- **What happens after the agent hands a case to a person?** The run pauses with the values in doubt and the text each was read from. The person can stop, or correct a value and continue: the correction is traced, kept over later re-reads, and the real checks run again from the step that failed.
- **What if nobody answers until tomorrow?** The run is saved to disk at every step. `duco resume` picks it up in a new process with the same options, and the trace continues the same hash chain.
- **When would the order of insurers change what the family pays?** When the second plan only tops up to its own benefit (non-duplication), as some US plans do. The comparator shows ₹6,000 to ₹64,500 depending on order; under IRDAI each insurer settles independently, so it is ₹6,000 either way.
- **How does a person use the agent without a terminal?** A Streamlit page runs it in a background thread, shows the trace live, and asks at the same two pauses (approval, review) the command line does, then resumes the saved run.
- **How do you version it?** Semantic versioning: a `vX.Y.Z` tag on a merge commit on main, a CHANGELOG entry, and a test that keeps `duco --version` equal to `pyproject.toml`. Merged branches are deleted; their history lives in the merge commits.
