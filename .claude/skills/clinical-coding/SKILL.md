---
name: clinical-coding
description: Rules for inferring and validating ICD-10-CM, WHO ICD-10 and CPT codes from the mock clinical documents (MRI report, PT invoice, surgeon estimate). Use when working on duco/clinical, code tables, the crosswalk, the coding node or its validator, or any letter/output that shows diagnosis or procedure codes.
---

# Clinical coding for DuCO-Agent

## Process (retrieve, then rank, then validate)
1. **Extract findings with evidence.** Each finding carries a verbatim quote from the source document.
2. **Retrieve candidates** from the local tables in `duco/clinical/data/`. Never code from memory: LLMs exactly match only 34–50% of codes when they do.
3. **Let the LLM choose** among the retrieved candidates, using the documented specificity.
4. **Validate deterministically.** The code must exist in the table at full billable length, and the ICD code must support the paired CPT in `crosswalk.json`. On failure, route back to step 2 with the error.

## Specificity rules
- Code exactly what the document states. **Never infer** laterality, severity, chronicity or tear pattern.
- If the documentation doesn't specify, the unspecified code is correct.
- One code per diagnosis. Never list siblings or alternatives on the claim.
- Low-confidence choices go to human review. Example: 97161 (low-complexity PT evaluation) vs 97162 (moderate complexity) must be justified from the invoice text, and flagged if the invoice doesn't state it.

## Code systems we emit
| Finding | ICD-10-CM | WHO ICD-10 (Indian forms) | CPT (brief) |
|---|---|---|---|
| Complete ACL tear, right knee | S83.511A | S83.5 (or S83.7 with the meniscus tear) | 29888 |
| Medial meniscus tear, right knee, current | S83.241A | S83.2 | 29881 |
| Chronic low back pain | M54.50 (+ G89.29 secondary) | M54.5 (WHO has no G89) | 97161, 97110 |

- A complete ACL tear codes to the S83.51- "sprain" family. 7th character **A** = active treatment.
- IRDAI Part C asks for ICD-10 for diagnoses and ICD-10-PCS for procedures. PCS codes are **unverified**: show them as pending, never guess.

## Licensing
CPT descriptors are AMA-copyrighted, and the AMA restricts loading CPT into AI systems. Ship only the codes above, with paraphrased descriptions, and never bulk-import a CPT file.

## Not applicable here
US NCCI bundling and the modifier-51 multiple-procedure reduction are US fee-schedule rules. Indian hospitals bill packages. Don't apply them, and don't claim that a 29888/29881 NCCI edit exists (unverified).
