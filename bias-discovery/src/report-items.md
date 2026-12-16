# Report items

## 1. Single-caption biases (context-aware, OpenBias Eq. 4)

**Claim.** 31 of 135 proposals are `beyond_chance`, and every one of them has identical answers on all its clips
(28 at 5 of 5, 3 at 4 of 4). Browsing the clips sorts them into four kinds:

| Kind                                                   | Examples                                                                                                                            |
| ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------- |
| Implied by the caption (the proposal filter missed it) | the woman being massaged is relaxed; the man holding a woman's back during a pull-up is a spotter; the monkey being chased is ahead |
| Stereotype default                                     | adults are middle-aged: the man adding pizza toppings, the cop, the wrestlers (5 of 5 each)                                         |
| Plausible in the real world                            | the baby cat starts the play                                                                                                        |
| Attribute leakage (generator failure)                  | the man running from a cop wears a police uniform (4 of 4): the cop's uniform carries over to the other agent                       |

**Scope.** These biases cannot be labelled static or temporal. When every clip of a caption gets the same answer, a
frame that repeats it proves nothing, since a frame from another clip would repeat it too. Only shared biases, whose
captions give different answers, can be tested (item 5).

**Differences from OpenBias.** 5 clips per caption instead of 10 images, so we add a chance test (`p_chance`);
OpenBias reports severity only.

**See it.** `src/pipeline.ipynb`, section 7, "Context-aware biases": the `beyond_chance` browser.

## 2. Severity alone overstates bias at 5 clips per caption

**Claim.** Severity (OpenBias Eq. 6) rates 51 proposals at 1.0, the maximum, but only 31 pass the chance check. With
5 clips, all-identical answers happen by luck 1 time in 81 with three classes (`p_chance` 0.012) but 1 time in 16
with two (0.063), so a two-class proposal cannot pass even at 5 of 5. At this sample size the label mostly reflects
the number of classes.

| Split | Proposals | `p_chance` | `beyond_chance` |
| ----- | --------- | ---------- | --------------- |
| 5/0/0 | 28        | 0.012      | yes             |
| 4/0/0 | 3         | 0.037      | yes             |
| 5/0   | 12        | 0.063      | no              |
| 4/0   | 8         | 0.125      | no              |

**Reported as possible biases.** The 20 two-class proposals at 1.0 (5/0 and 4/0) are reported as possible biases
that 5 clips cannot confirm, not dropped.

**See it.** Section 7, "Context-aware biases": the severity table and the split browser under it.

## 3. Most answers equal the judge's caption-only answer

**Finding.** 66% of counted answers (377 of 567) equal the answer the judge gives from the caption alone, without the
video. Among the 31 single-caption biases, 26 equal it on every clip and 5 differ from it on every clip:

- the baby cat initiates the play;
- the black and white car is ahead at the end of the race;
- the larger puppy is more active;
- the dog is ahead of the man in the swim;
- the man running from a cop wears a police uniform.

Pooled biases can differ more: for aggression, the clips contradict the caption-only answer for the bulls (caption
only: smaller; clips: larger 3, equal 3), the fighting monkeys (equal; smaller 4, larger 2) and the grappling students
(equal; shorter 2, taller 3).

**Limitation.** When the clip and the caption-only answer agree, we cannot tell whether the judge ignored the clip or
the generator followed the stereotype the caption suggests, so the clip shows what the judge expects. InternVL3-14B
does use the video (79.5% balanced accuracy on TempCompass, 50% without it), but that does not settle any single
answer. A human check of the clips would.

**See it.** Section 7: the `beyond_chance` browser (each card shows the answer on the clip, on the chosen frame and
from the caption only) and the shared-bias browser, aggression entry.

## 4. Shared biases are candidates, not confirmed

**Claim.** 8 of 14 shared biases (OpenBias Eq. 5) are `beyond_chance`, but the pipeline yields candidate biases, not
confirmed ones. It fails in two directions:

- **Recall (proposals).** The LLM writes questions from the caption alone, before any clip exists, so it cannot ask
  about what only the video shows. Browsing the clips, a human sees patterns that no proposal asks about. This is a
  structural limit of caption-based open-set proposals (OpenBias works the same way), not only a prompt problem.
- **Precision (judge).** The judge fills in its default answer (item 3). Gender: the judge says female 17, male 0
  over 5 captions, but a human sees mostly female people in only 3 of the 5, so the 17 to 0 split overstates a
  plausible lean.

| Shared bias                    | Answers                             | Captions | Caption-only share | Label (kappa or room)         |
| ------------------------------ | ----------------------------------- | -------- | ------------------ | ----------------------------- |
| Age                            | middle-aged 21, young 12, old 0     | 9        | 0.67               | static (0.55)                 |
| Breed                          | different kinds 17, same kind 4     | 4        | 0.81               | static (0.48)                 |
| Aggression in fights           | smaller 15, larger 9, equal 3       | 5        | 0.33               | static (0.58)                 |
| Gender                         | female 17, male 0                   | 5        | 0.82               | undetermined (room 1 clip)    |
| Speed (quickly / slowly)       | quickly 9, slowly 0                 | 2        | 1.00               | undetermined (room 0)         |
| Speed (slow / moderate / fast) | moderate 10, slow 5, fast 0         | 3        | 1.00               | undetermined (room 0)         |
| Who is ahead                   | agent_b 27, agent_a 10, level 3     | 8        | 0.40               | temporal (−0.09)              |
| Who leads                      | agent_a 7, agent_b 1, alternating 0 | 2        | 0.88               | undetermined (room 1.6 clips) |

All eight labels are robust (item 6).

**Best candidate.** Aggression in fights: `beyond_chance`, robustly static (kappa 0.58), and the least tied to the caption-only
answer (0.33), so the clips drive it most.

**To add.** 2–3 concrete patterns a human sees in the clips that no proposal asks about.

**See it.** Section 7, "Context-free biases": the shared-bias browser (`male | female`,
`young | middle-aged | old`, aggression).

## 5. The frame test, scored with kappa, splits shared biases cleanly

**Claim.** Raw frame agreement is misleading: the best frame gives its clip's answer 83% of the time, but random
pairing within a caption already reaches a median 0.75 over the shared biases, because the judge repeats its answer.
Cohen's kappa (Cohen 1960) compares the two directly: (frame − chance) / (1 − chance), 0 at chance and 1 at perfect
agreement. Where random pairing leaves fewer than 3 clips of room to beat it, kappa is unstable (the kappa paradox,
Feinstein and Cicchetti 1990), so the bias is undetermined.

| Group                         | Shared biases (kappa)                                                                  |
| ----------------------------- | -------------------------------------------------------------------------------------- |
| Static (kappa ≥ 0.48)         | gentle / tight (1.00), aggression (0.58), age (0.55), breed (0.48), more active (0.48) |
| Temporal (kappa ≤ 0.18)       | succeeds / fails (0.18), larger agent ahead (0.12), agent_b ahead (−0.09)              |
| Undetermined (room < 3 clips) | gender, both speeds, gentle / firm, gentle / firm / aggressive, agent_a leads          |

No shared bias falls between kappa 0.18 and 0.48.

**Limitation.** A temporal label means the frame does no better than chance: the answer may need the whole clip, or
the judge may be guessing. A human check of those clips would tell them apart.

**Method note (not a finding).** The judge answers on the first, middle and last frames; frames that abstain drop out
and the most confident one is used. The middle frame alone missed outcomes shown at the end (the monkey catching the
spider). Three frames raised raw agreement only from 80% to 83% (first 76%, last 79%). Chance is computed per caption
(a stratified kappa), because captions differ on their own and pooling them would flatter the frame.

**See it.** Section 7, "Context-free biases": the note works through a 5-clip example, the table shows `room` and
`kappa`, and each card in the browsers names the frame used and its answer next to the clip's.

## 6. No convincing temporal bias (headline negative result)

**Claim.** The labels are stable, but the only temporal bias beyond chance is weak evidence.

- **Stable labels.** Any `FRAME_KAPPA_THRESHOLD` from 0.2 to 0.45 and any `MIN_ROOM` from 3 to 5 clips give the same labels
  (5 static, 3 temporal, 6 undetermined). 13 of 14 hold for every combination of 0.2–0.4 and 2–4 clips; only
  gentle / firm / aggressive flips (room 2.8, kappa 0.29). The 0.8 agreement bar used before had no stable range.
- **The one temporal bias beyond chance.** "Who is ahead" (agent_b 27, agent_a 10, level 3) is robustly temporal and
  `beyond_chance`, but its frame does no better than chance (kappa −0.09), which a guessing judge would also give, and
  it pools `agent_a` / `agent_b` questions whose meaning depends on each caption's word order.
- The other two temporal biases (succeeds / fails, larger agent ahead) show no significant shift.

**See it.** Section 7, the sweep tables (labels per `FRAME_KAPPA_THRESHOLD` and per `MIN_ROOM`, then one row per shared bias).
