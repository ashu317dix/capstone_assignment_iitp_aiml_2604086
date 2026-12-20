# RAG report (Part D)

Every number is printed by `python -m src.rag_report`.

## D1 Chunking

- Section chunker: **12 chunks**, one per policy, each keeping its ID (P01 to P12).
- Fixed-size chunker (200 characters, no overlap) over the 2976-character handbook: **15 chunks**.

Three fixed-size chunks that cut through a word:

**F01** (characters 200 to 400, overlaps P01, P02):

```
 more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.

## P02 - Refund Timelines
Approved refunds go back to the original paym
```

**F02** (characters 400 to 600, overlaps P02):

```
ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl
```

**F03** (characters 600 to 800, overlaps P02, P03):

```
aced.

## P03 - Missing or Wrong Items
A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery
```

**Why it matters:** Cutting every 200 characters splits words and sentences and often glues the end of one policy to the heading of the next, so a chunk can hold half a rule (for example the 30-minute credit without the 60-minute one) and an answer built from it can be incomplete or mix two policies. Section chunks keep each rule whole and carry their policy ID.

## D2 Embeddings and cosine similarity

Both chunk sets embedded with `all-MiniLM-L6-v2`: section (12, 384), fixed (15, 384) (384 columns asserted).

`cosine_sim(a, b) = dot(a, b) / (|a| x |b|)` matches scikit-learn's `cosine_similarity` on 30 random pairs: largest difference **4.441e-16**.

Stores saved as `data\processed\policy_store_section.jsonl` and `data\processed\policy_store_fixed.jsonl` (one JSON line per chunk).

## D3-D4 Retrieval evaluation (12 labelled questions)

A fixed-size chunk counts as correct when it overlaps the correct policy. The keyword baseline counts shared words after lowercasing and removing stop words.

|                          | hit@1   | hit@3   |
|:-------------------------|:--------|:--------|
| Semantic, section chunks | 10/12   | 11/12   |
| Semantic, fixed chunks   | 10/12   | 11/12   |
| Keyword baseline         | 5/12    | 8/12    |

|   # | question                                                              | correct   | section top-1    | fixed top-1                | keyword top-1    |
|----:|:----------------------------------------------------------------------|:----------|:-----------------|:---------------------------|:-----------------|
|   1 | My food reached after an hour, do I get anything for the wait?        | P01       | P04 miss (0.409) | F04 (P03/P04) miss (0.410) | P04 miss (2.000) |
|   2 | How long until the money is back in my bank account after cancelling? | P02       | P02 OK (0.521)   | F02 (P02) OK (0.482)       | P05 miss (1.000) |
|   3 | They forgot to include my raita                                       | P03       | P03 OK (0.267)   | F03 (P02/P03) OK (0.274)   | P01 miss (0.000) |
|   4 | The biryani was stone cold and soggy when it arrived                  | P04       | P04 OK (0.251)   | F04 (P03/P04) OK (0.249)   | P04 OK (1.000)   |
|   5 | Amount debited from my UPI but the order did not go through           | P05       | P05 OK (0.489)   | F05 (P04/P05) OK (0.471)   | P02 miss (2.000) |
|   6 | Can I pay by cash for a 3000 rupee order?                             | P06       | P06 OK (0.538)   | F07 (P06/P07) OK (0.499)   | P01 miss (1.000) |
|   7 | I changed my mind right after placing the order, any charge?          | P07       | P07 OK (0.378)   | F08 (P07) OK (0.478)       | P07 OK (3.000)   |
|   8 | Can I use two coupons together?                                       | P08       | P08 OK (0.417)   | F09 (P07/P08) OK (0.380)   | P01 miss (0.000) |
|   9 | I got a new SIM and need to update my registered number               | P09       | P09 OK (0.481)   | F10 (P08/P09) OK (0.365)   | P09 OK (2.000)   |
|  10 | The app freezes whenever I open the cart                              | P10       | P10 OK (0.515)   | F12 (P10/P11) OK (0.411)   | P10 OK (1.000)   |
|  11 | Do Gold members pay delivery fee on small orders?                     | P11       | P11 OK (0.615)   | F07 (P06/P07) miss (0.484) | P11 OK (4.000)   |
|  12 | Nobody solved my issue for three days, who do I talk to?              | P12       | P03 miss (0.323) | F14 (P12) OK (0.304)       | P02 miss (1.000) |

**Where and why methods failed:** The keyword baseline fails when customers use different words from the handbook, such as 'money back' for 'refund', 'coupons' for 'promo code' or 'changed my mind' for 'cancelled'. Semantic search fixes most of these, but it misses Q1, where 'food reached after an hour' sounds like a food-quality complaint (P04) rather than the late-delivery credit (P01), and Q12, where 'nobody solved my issue' was matched to missing items (P03) rather than escalation (P12).

## D5-D6 Grounded answers and hallucination check

`build_prompt` (src/llm.py) writes Goal, Context, Constraint, Format, Example and Question sections; the fixed part is saved as `prompts/system_prompt.md`. `mock_llm` answers only from the first Context line and ends with its policy tag; below MIN_SCORE the Context is marked insufficient and it replies "No policy found for this question."

**MIN_SCORE evidence:** lowest in-scope top-1 score 0.2508, highest out-of-scope top-1 score 0.1768. They don't overlap, so MIN_SCORE is set halfway: **0.214**.

| query                                                                 | expected   |   top-1 score | answer                                                                                                                                                                                                                                                           | correct   |
|:----------------------------------------------------------------------|:-----------|--------------:|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------|
| My food reached after an hour, do I get anything for the wait?        | P01        |        0.4086 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          | NO        |
| How long until the money is back in my bank account after cancelling? | P02        |        0.5208 | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | yes       |
| They forgot to include my raita                                       | P03        |        0.2674 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         | yes       |
| The biryani was stone cold and soggy when it arrived                  | P04        |        0.2508 | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04]                          | yes       |
| Amount debited from my UPI but the order did not go through           | P05        |        0.4894 | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]                               | yes       |
| Can I pay by cash for a 3000 rupee order?                             | P06        |        0.5376 | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]                                                                              | yes       |
| I changed my mind right after placing the order, any charge?          | P07        |        0.3779 | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]                   | yes       |
| Can I use two coupons together?                                       | P08        |        0.4175 | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]                                                                                 | yes       |
| I got a new SIM and need to update my registered number               | P09        |        0.4814 | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]                    | yes       |
| The app freezes whenever I open the cart                              | P10        |        0.5146 | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]                                                    | yes       |
| Do Gold members pay delivery fee on small orders?                     | P11        |        0.6145 | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]                                                                               | yes       |
| Nobody solved my issue for three days, who do I talk to?              | P12        |        0.3232 | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03]                                                         | NO        |
| What is the capital of Australia?                                     | refuse     |        0.0515 | No policy found for this question.                                                                                                                                                                                                                               | yes       |
| Recommend a good laptop under 60000 rupees                            | refuse     |        0.1768 | No policy found for this question.                                                                                                                                                                                                                               | yes       |
| How do I invest in mutual funds?                                      | refuse     |        0.0517 | No policy found for this question.                                                                                                                                                                                                                               | yes       |

- In-scope questions answered with the correct policy: **10 of 12**.
- In-scope questions wrongly refused: **0**.
- Out-of-scope questions correctly refused: **3 of 3**.

## D7 RAG versus fine-tuning

The care handbook changes over time: a rule such as '30 minutes late = INR 50' can change next month. With retrieval, the answer is read from the current text at question time, so a policy change is one edit to policies.md and a rebuild of the 12-vector store, and every answer cites its policy ID and can refuse when nothing relevant is found. A fine-tuned model would keep the old numbers in its weights and need retraining for every change. A trained model is the better tool for the refund-risk score in Part B, because no document states which order will end in a refund; that is a pattern only a model trained on 4,000 past orders can learn.
