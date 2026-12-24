# Confirmation on fresh tickets

Written and committed before any method was scored on `confirm_test`.

## Why

After the single test run, an exploratory analysis of the held-out results found why the risk router failed on schema drift. In every training episode the candidate is read from the field the question asks about, so two pairs of feature definitions agree on all training data and disagree under drift:

1. `requested_blank` fires on exactly the same training episodes as `candidate_not_in_field`, so the logistic fit splits one penalty between them. Under drift only the second fires.
2. The text features ask whether the notes name the agency in the asked field. Under drift the useful question is whether they name the candidate's agency.

Router v2 removes `requested_blank` and measures the text features against the candidate. It chooses the same action as the original router on all 800 IID test episodes and on 299 of 300 validation episodes. It was designed after seeing `heldout_test`, so its score there (0.706 against 0.299) cannot count as evidence.

## Data

`confirm_test` (`trustrl.data.load_confirm`): 600 tickets from the reserve, which no split has used. Seen templates only, ordered by a seed different from the split seed, balanced across agencies. Episodes come from the same builder as `heldout_test`: one clean episode per ticket plus schema drift or a near-miss control, nested layout. 1,200 episodes.

## Methods

Router (as built), router v2, the costs-only table, always verify, and the oracle. The reliability estimator follows on a GPU with the frozen adapter. Nothing is refit on `confirm_test`; every method is fitted on train and calibrated on validation as before.

## Predictions

Primary: router v2 minus router, mean utility on `confirm_test`, ticket-paired bootstrap. Supported if the 95% interval lies above 0.

Secondary:
- The router trusts more schema-drift episodes than router v2.
- Router v2 beats the costs-only table; the router does not beat it by more than 0.1.
- The estimator scores above the router and below router v2.

If the primary interval includes 0 or lies below it, the README reports that the mechanism did not replicate.
