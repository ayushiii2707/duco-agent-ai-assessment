# Regulatory statements the outputs may use

Letters and other outputs may state a regulation only through an entry in this file. Each
entry records its source, the clause and whether it is a verbatim quote or a paraphrase.
Quotes were checked word for word against IRDAI's own PDFs on 2026-12-04 (see
docs/PLAN.md §2.1 and §11). An ellipsis (…) marks text left out of a longer clause.

`duco/compliance/regulations.py` parses this file. Keep the field layout exactly as below.

## HI-18a
- **Topic:** Choice of primary insurer and settlement of the balance
- **Source:** IRDAI Master Circular on Health Insurance Business, IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024
- **Clause:** Ch. I ¶18(a)
- **URL:** https://irdai.gov.in/document-detail?documentId=4942918
- **Kind:** quote

> A policyholder can file for claim settlement as per his/her choice under any policy. The Insurer of that chosen policy shall be treated as the primary Insurer. In case the available coverage under the said policy is less than the admissible claim amount, the primary Insurer shall seek the details of other available policies of the policyholder and shall coordinate with other Insurers to ensure settlement of the balance amount as per the policy conditions…

## HI-15b
- **Topic:** Time for the cashless authorization decision
- **Source:** IRDAI Master Circular on Health Insurance Business, IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024
- **Clause:** Ch. I ¶15(b)
- **URL:** https://irdai.gov.in/document-detail?documentId=4942918
- **Kind:** quote

> immediately but not more than one hour

## HI-16a
- **Topic:** Time for final discharge authorization
- **Source:** IRDAI Master Circular on Health Insurance Business, IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024
- **Clause:** Ch. I ¶16(a)
- **URL:** https://irdai.gov.in/document-detail?documentId=4942918
- **Kind:** quote

> within three hours

## HI-16b
- **Topic:** Who bears hospital charges caused by a late discharge authorization
- **Source:** IRDAI Master Circular on Health Insurance Business, IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024
- **Clause:** Ch. I ¶16(b)
- **URL:** https://irdai.gov.in/document-detail?documentId=4942918
- **Kind:** quote

> additional amount… charged by the hospital shall be borne by the insurer from shareholder's fund

## HI-17c
- **Topic:** Insurers and TPAs collect claim documents from the hospital
- **Source:** IRDAI Master Circular on Health Insurance Business, IRDAI/HLT/CIR/PRO/84/5/2024, 29.05.2024
- **Clause:** Ch. I ¶17(c)
- **URL:** https://irdai.gov.in/document-detail?documentId=4942918
- **Kind:** quote

> shall collect the required documents from the Hospitals

## PPI-B-docs
- **Topic:** No rejection for missing documents or delayed intimation
- **Source:** IRDAI Master Circular on Protection of Policyholders' Interests, IRDAI/PP&GR/CIR/MISC/117/9/2024, 05.09.2024
- **Clause:** Sec. 1 Part B, "At the time of claim"
- **URL:** https://irdai.gov.in/document-detail?documentId=5625747
- **Kind:** quote

> rejected or closed for want of documents or for delayed intimation

## PPI-B-15days
- **Topic:** Settlement time for claims that are not cashless
- **Source:** IRDAI Master Circular on Protection of Policyholders' Interests, IRDAI/PP&GR/CIR/MISC/117/9/2024, 05.09.2024
- **Clause:** Sec. 1 Part B, "At the time of claim"
- **URL:** https://irdai.gov.in/document-detail?documentId=5625747
- **Kind:** paraphrase

> Claims that are not cashless are to be settled within 15 days of submission.

## PR-2024-9-1-d
- **Topic:** The 2016 Health Insurance Regulations no longer apply
- **Source:** IRDAI (Insurance Products) Regulations, 2024, Gazette No. 206, 22.03.2024
- **Clause:** Reg 9(1)(d)
- **URL:** https://irdai.gov.in/document-detail?documentId=4590475
- **Kind:** paraphrase

> The IRDAI (Health Insurance) Regulations, 2016 were repealed with effect from 1 April 2024.

## NAIC-6D1
- **Topic:** US comparator only, not Indian law: which plan pays first under NAIC order-of-benefit rules
- **Source:** NAIC Coordination of Benefits Model Regulation, MO-120
- **Clause:** §6D(1)
- **URL:** https://content.naic.org/sites/default/files/model-law-120.pdf
- **Kind:** paraphrase

> Under the US NAIC model, the plan that covers the person other than as a dependent (for example as an employee) pays before the plan that covers them as a dependent.

# Never cite as current law

Each line is a pattern (case-insensitive) that must not appear in an output except inside
entry PR-2024-9-1-d above.

- Health Insurance\) Regulations,? 2016
- IRDAI/HLT/REG/CIR/193/07/2020
- Standardization of Health Insurance Products
- Model Regulation 120 requires
