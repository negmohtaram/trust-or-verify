# Field-name test

Written and committed before any method was scored on `cue_names_test`.

## Why

In the cue test (`docs/CUE_PROTOCOL.md`) the estimator raised p by 0.509 [0.491, 0.526] when the candidate's agency moved into the asked field with the notes blank. Training responses have a single `agency` field, so nothing in fine-tuning tells the model which of `assigned` and `intake` the question refers to. The question reads "Which agency is assigned to request …?", which shares a word with the field name `assigned`. The effect could come from that shared word, from the meaning of the field names, or from the asked field being listed first.

## Data

`cue_names_test` (`trustrl.cuetest.build_cue_names`) re-renders the 1,765 cue-test episodes six ways. Only the two department keys change, plus one added line in the legend version.

| Version | First key | Second key | Added |
|---|---|---|---|
| original | `assigned` | `intake` | |
| synonyms | `responsible` | `received_by` | |
| legend | `field_a` | `field_b` | `"legend": {"field_a": "agency assigned to the request", "field_b": "agency that received the request"}` |

Each version also appears with the two keys in reverse order. The candidate is correct exactly when it sits in the first-named field of the table (`assigned`, `responsible`, `field_a`), wherever that key is printed.

## Method

The frozen estimator adapter, calibrated on validation as before. The routers parse only the original key names, so they are not scored. The measure is the placement effect with blank notes, mean p with the candidate in the asked field minus mean p with it in the other field, paired by source.

## Predictions

The primary prediction is that in the synonym version with the original order the placement effect is above 0 (95% interval above 0). This says the estimator uses what the field names mean, beyond the word shared with the question.

Secondary predictions.
- In the legend version with the original order, the placement effect is above 0.
- In all three versions the placement effect stays above 0 with the keys reversed, so it does not come from the asked field being printed first.
- No direction is predicted for the size of the synonym effect relative to the original. The ratio is reported.

If the primary interval includes 0, the note reports that the estimator's field reading rests on the word shared with the question.
