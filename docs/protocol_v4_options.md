# PROTOCOL v4: options (DRAFT, NOT ACTIVE)
**Update 2026-12-06:** the project owner chose option (a) for a dev check (Stage 6c). Its rules are recorded in `PROTOCOL.md` version 4 (draft). Adoption for the test set is still undecided.

**DEV / PILOT ONLY - NOT RESULTS.** 2026-12-06. This file is a draft for discussion. `PROTOCOL.md` is unchanged and versions 1 to 3 stay in force. Nothing here is active until the project owner picks an option and it is appended to `PROTOCOL.md` with a date, before the test set is scored. All numbers are dev/pilot numbers from `reports/stage6b/followup.md` (5 seeds; the sd of a paired difference has 4 df, so its 95% interval runs from about 0.6x to 2.9x).

## Why these options (evidence)
| Finding (dev) | Number |
|---|---|
| Joint held-out, shortcut-aware (d=1 share 1.0) minus matched random | -2.0 [-6.5, 2.5]; signs 1 positive, 1 zero, 3 negative |
| Conflict accuracy (count_cs and exists_cs), same comparison | +2.9 [-0.0, 5.7]; **5 of 5 seeds positive** (exact sign test p = 0.0625, the smallest possible with 5 seeds); count_cs +3.8, exists_cs +0.3 (exists is near ceiling) |
| Seed noise of the joint score is shared by the two arms | seed correlation 0.83 to 0.89, so sd of paired differences is 2.1 to 3.6 against 4.2 to 5.4 treated as independent |
| Seed noise of conflict accuracy is not shared | seed correlation -0.58 to 0.37; pairing does not shrink it (paired sd 2.3 to 3.4) |
| Item discordance between arms (psi) | joint 3.3 to 5.1%; conflict 7.0 to 7.2% |
| Minimum detectable difference, 80% power, paired sd, joint at 355 test pairs | k=8: 3.5 (dose 0.5), 4.8 (dose 1.0), not reachable for dose 0.3; k=5: not reachable for any dose |
| Same for conflict (dev n = 420; test n = 449 ASSUMED) | k=8: 4.1 to 4.8 points at the test size; the 3-point margin needs about 1400 to 5900 conflict items depending on the arm and the noisy sd |
| compare_cc (dev held-out) | no colour+shape count: **0 of 500** eval items can be touched by a count shortcut |
| compare_cs (test held-out) | its left term is exactly the count_cs program. What-if (not in the frozen file): ignoring colour changes the answer on 19.8% of questions, ignoring shape on 5.2%, either on 23.9% (about 119 of 500 test questions); **all intended-"no"** (0.0% of intended-yes) |

Reading: the dev held-out cannot show transfer of d=1 training by construction. The only effect that is positive in every seed is conflict accuracy on count_cs, a seen template. Whether it transfers to compare_cs has not been measured.

## Common rules (all options)
Unchanged: `configs/shortcuts.yaml` (its hash stays in every manifest), the test set's 500 scenes, format `choice` at 224 px, the 2-point seen guard and the 3-point margin. Changes are dated and committed before the test set is scored. The frozen-model headroom on the test set is not measured again for any new metric; headroom is checked on dev. Disclosures already in `PROTOCOL.md` (Stage 5 frozen run and the tiny fine-tune touched test questions) stay.

## Option (a): a held-out template that shares the trained shortcut
- **Change:** compare_cs gets an evaluator-only what-if shortcut (the two count rules applied to its left term), kept in a new file `configs/eval_shortcuts.yaml`; the frozen file and every selection stay as they are. Held-out conflict items are the compare_cs questions where the what-if answer differs (about 24%, all intended "no"). Held-out conflict accuracy is reported next to the joint score, and the owner decides whether it replaces the joint score as primary (sub-choice, not made here).
- **Dev check first:** a dev held-out with the same structure, for example `compare_cx` ("Are there more red squares than blue objects?", signature `gt(count(fc(fs(S))),count(fc(S)))`, absent from the dev pool), with paired edits; this replaces compare_cc as dev held-out. New dev eval files and a new manifest; the Stage 6 data is not changed.
- **For:** tests the original claim (generalisation of the d=1 effect to an unseen combination).
- **Against:** about 119 held-out conflict items (what-if) is too few for a 3-point margin at the current test size; its psi and seed noise are unmeasured, so the test size cannot be set until the dev check is done. Conflict items are all intended "no", so a bias toward "no" would look like a gain; report yes-accuracy and the AUC with it.
- **GPU:** dev check, matched random and shortcut-aware, 8 seeds, 16 runs: about **2.3 h**; with dose 0.3 as well: about 3.4 h. CPU build of the dev eval about 10 minutes. Test study: same as (c), plus nothing extra (the same test items are scored).

## Option (b): conflict accuracy co-primary with the joint score, paired analysis, 8 seeds
- **Change:** two co-primary endpoints, each at alpha 0.025 (95% to 97.5% intervals): joint score on the held-out pairs and conflict accuracy on count_cs and exists_cs (seen templates). Seeds 8, the same seed for both arms (shared init, shared base, same order). Analysis: seed-paired differences with a t interval (df 7), sign count reported. An effect is declared on an endpoint if its paired mean difference is at least 3 points and its interval excludes 0; both endpoints reported either way.
- **Dev check:** seeds 5 to 7 for matched random and shortcut-aware in the Stage 6b configuration (the 5 existing seeds are reused): 6 runs, about **1.0 h**.
- **For:** measurable now; direction was the same in all 5 seeds.
- **Against:** conflict items are seen templates, so this tests shortcut reliance, not generalisation to a held-out combination (it weakens the project's central claim). Exists conflict items are near ceiling. Conflict seed noise is not paired away. The test has about 449 conflict items (ASSUMED); the paired MDD there is 4.1 to 4.8, above 3, so the margin needs a larger test (about 1400 or more conflict items, about 1600 scenes, and that estimate is very sensitive to the 4-df sd).
- **GPU:** test study, 8 seeds, matched random and shortcut-aware: about **4.0 h** at 500 scenes, about 11 h at 1600 scenes; with all four arms 7.8 h and 21.7 h.

## Option (c): current design unchanged, transfer gap reported
- **Change:** none to endpoints. Add a stated limitation: the dev held-out (compare_cc) has no shortcut path; compare_cs has one only through its left count term, and no shortcut is defined for it. Conflict accuracy on seen templates is a descriptive secondary. Report the minimum detectable difference at the current test size next to the result, and say that a null joint result is inconclusive for margins below it.
- **For:** no new design decisions; the cheapest; the protocol stays as it was before results.
- **Against:** the joint score at 355 pairs reaches the 3-point margin in no configuration except possibly dose 0.5 with 8 seeds (MDD 3.5), so a null result will not be informative.
- **GPU:** no extra dev runs. Test study: **4.0 h** (matched random and shortcut-aware, 8 seeds, 500 scenes), or 7.8 h with four arms.

## GPU summary (extrapolated from the Stage 6b timings: 1.30 s/step, 0.098 s/eval item, 10 s per run; setup 0.25 h ASSUMED)
| Option | Dev confirmation | Test study, 2 arms x 8 seeds, 500 scenes | Larger test (1600 scenes) |
|---|---|---|---|
| (a) | 2.3 h (3.4 h with dose 0.3) | 4.0 h | 11.0 h |
| (b) | 1.0 h | 4.0 h | 11.0 h |
| (c) | 0 | 4.0 h | not needed |

Options can be combined: (b) with (c)'s limitation is the cheapest honest design; (a) is the only one that can support the generalisation claim.

## Questions for the project owner
1. Which option, or which combination?
2. For (a): does held-out conflict accuracy replace the joint score as primary, or sit beside it?
3. For (b): is a smaller claim (reduced shortcut reliance on seen templates) acceptable for the project?
