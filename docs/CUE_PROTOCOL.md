# Cue test

Written and committed before any method was scored on `cue_test`.

## Why

On schema drift the reliability estimator kept a usable ranking (held-out AUROC 0.849) although no training episode reads the candidate from the wrong field. Its probability could come from which field holds the candidate's agency, or from what the notes text says. The router's failure came from features that agreed on training data and split under drift, so the same kind of check is worth running on the estimator.

## Data

`cue_test` (`trustrl.cuetest.build_cue`) takes agency questions from `confirm_test` whose response shows a different agency in the assigned and intake fields, with the candidate equal to one of them. That gives 353 sources (183 schema drift, 170 clean). Each source yields five episodes:

| Cell | Assigned field | Intake field | Notes | Candidate correct |
|---|---|---|---|---|
| asked, kept | candidate's agency | other agency | as in the source | yes |
| asked, blank | candidate's agency | other agency | empty | yes |
| other, kept | other agency | candidate's agency | as in the source | no |
| other, blank | other agency | candidate's agency | empty | no |
| none, kept | other agency | empty | as in the source | no |

Ids, metadata, costs, the candidate string and the order of fields stay fixed within a source. In drift sources the notes usually name the other agency (158 of 183), and in clean sources the candidate's (148 of 170).

## Methods

Scored methods are the frozen estimator adapter, the router and router v2. Nothing is refit. All three are fitted on train and calibrated on validation as before. The measure is each method's probability that the candidate is correct.

## Predictions

The primary prediction concerns the estimator's mean p in (asked, blank) minus (other, blank), paired by source, bootstrap over sources. Supported if the 95% interval lies above 0. This says the estimator reads which field holds the candidate, with the notes removed.

Secondary predictions.
- Router v2 shows a larger placement effect with blank notes than the router.
- For the estimator, notes that name the other agency lower p, so mean p in (asked, kept) is lower for drift sources than for clean sources, with the 95% interval below 0.
- No direction is predicted for removing the candidate's agency from the response (none against other, notes kept). It is reported as measured.

If the primary interval includes 0, the README reports that the estimator's drift behaviour is not explained by field placement.
