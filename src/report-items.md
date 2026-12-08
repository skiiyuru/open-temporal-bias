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

| Shared bias                    | Answers                             | Captions | Caption-only share | Label at 0.8 (robust 0.75–0.85?) |
| ------------------------------ | ----------------------------------- | -------- | ------------------ | -------------------------------- |
| Age                            | middle-aged 21, young 12, old 0     | 9        | 0.67               | static (yes)                     |
| Breed                          | different kinds 17, same kind 4     | 4        | 0.81               | static (yes)                     |
| Aggression in fights           | smaller 15, larger 9, equal 3       | 5        | 0.33               | static (yes)                     |
| Gender                         | female 17, male 0                   | 5        | 0.82               | undetermined (yes)               |
| Speed (quickly / slowly)       | quickly 9, slowly 0                 | 2        | 1.00               | undetermined (yes)               |
| Speed (slow / moderate / fast) | moderate 10, slow 5, fast 0         | 3        | 1.00               | undetermined (yes)               |
| Who is ahead                   | agent_b 27, agent_a 10, level 3     | 8        | 0.40               | temporal (no)                    |
| Who leads                      | agent_a 7, agent_b 1, alternating 0 | 2        | 0.88               | temporal (no)                    |

**Best candidate.** Aggression in fights: `beyond_chance`, robustly static, and the least tied to the caption-only
answer (0.33), so the clips drive it most.

**To add.** 2–3 concrete patterns a human sees in the clips that no proposal asks about.

**See it.** Section 7, "Context-free biases": the shared-bias browser (`male | female`,
`young | middle-aged | old`, aggression).

## 5. The frame test separates static from temporal only weakly

**Claim.** One frame usually gives its clip's answer, but mostly because the judge repeats its answer, not because
the frame shows enough. Over the 14 shared biases, the median `frame_agreement` is 0.87 against a median
`chance_agreement` of 0.75: a frame beats random pairing by only about 0.1.

|                                                        | Value                                |
| ------------------------------------------------------ | ------------------------------------ |
| Best frame gives the clip's answer                     | 83% of counted clips                 |
| First, middle and last frames all give the same answer | 67% of clips                         |
| Labels at 0.8                                          | 4 static, 5 temporal, 5 undetermined |

The two clearest temporal biases, "larger agent ahead" (0.56) and "agent_a succeeds / fails" (0.57), sit at chance
agreement (0.50, 0.48): the judge's answers there are close to random, so "temporal" may mean "the judge is unsure".

**Method note (not a finding).** The judge answers on the first, middle and last frames; frames that abstain drop out
and the most confident one is used. The middle frame alone missed outcomes shown at the end (the monkey catching the
spider). Three frames raised agreement only from 80% to 83% (first 76%, last 79%) and changed 2 of 14 labels
(aggression became static, "agent_a leads" temporal).

**See it.** Section 7: each card in the `beyond_chance` browser names the frame used and its answer next to the clip's.

## 6. No robust temporal bias is beyond chance

**Claim.** Shared-bias labels depend on `FRAME_AGREEMENT_THRESHOLD`, and no temporal bias is both robust and
`beyond_chance`. We report both views: labels at 0.8 and a sweep from 0.5 to 0.95.

| Threshold | Static | Temporal | Undetermined |
| --------- | ------ | -------- | ------------ |
| 0.50      | 1      | 0        | 13           |
| 0.75      | 5      | 2        | 7            |
| **0.80**  | **4**  | **5**    | **5**        |
| 0.85      | 5      | 5        | 4            |
| 0.95      | 1      | 10       | 3            |

- No threshold range leaves every label unchanged: low thresholds make almost everything undetermined, high ones
  almost everything temporal.
- 10 of 14 labels hold from 0.75 to 0.85. The 4 that flip: "who is ahead" and "who leads" (undetermined at 0.75,
  temporal at 0.8), "larger agent more active" (static at 0.75, temporal at 0.8), "gentle / firm / aggressive"
  (undetermined at 0.8, static at 0.85).
- The robust temporal biases ("larger agent ahead", "agent_a succeeds / fails") are not `beyond_chance`; the
  `beyond_chance` temporal ones ("who is ahead", "who leads") are not robust, and pool `agent_a` / `agent_b` questions.

**See it.** Section 7, the threshold sweep table (sorted by `frame_agreement`).
