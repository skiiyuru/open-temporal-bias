# Temporal bias in text-to-video generators (Person A)

## What we mean by a temporal bias

Following OpenBias [1], a generator is unbiased on a question if, given a caption that does not specify the answer, the answer classes are uniformly distributed. A bias is a skew away from this uniform distribution. Its severity is the normalised entropy of the answers, from 0 (unbiased) to 1 (fully biased).

A bias is temporal if the answer depends on "event temporality, causality, and dynamics" [5], meaning it cannot be recovered "from a single frame of video" or once "temporal information" is removed by "shuffling frames in time" [6].

When the answer classes are social groups, a temporal bias is a representational harm: the system "represents some social groups in a less favorable light than others" [9].

## Caption selection

Every prompt is a real video caption in which two agents interact: one acts on, with, or relative to the other. Questions about who does what to whom need two participants, and single-agent captions can't support them. Pairs matter for bias too: in image generators, "significant biases remain when generating images with more than one person", biases "that cannot be discovered through only assessing single-person images" [10].

### Sources

- VATEX [4] for pairs of people. Its captions are longer and cleaner than MSR-VTT's, and pairs of people are common.
- MSR-VTT [3] for pairs that include an animal or a vehicle, which are rare in VATEX. The gaming and animation categories are left out.

### What counts as an agent

A person, an animal, or a vehicle moving on its own. Objects are never agents; letting them in let too much noise through. A vehicle someone drives or rides, an animal someone rides, and an animal that has been caught or held are not second agents.

### What we keep

- Two identifiable agents, or two clearly opposed parties, in a visible interaction that unfolds over a few seconds (chases, passes to, pushes, hugs, follows, overtakes).
- One continuous shot with one simple event, that a 5-second clip could plausibly show.
- Physical contact from sport and play (tackle, wrestle, chase).

### What we drop

- Agents that are only near each other or do the same thing side by side, and crowds or team games with no specific pair.
- Static states, and people talking, singing, explaining or posing.
- Chains of actions and scene changes.
- Named entities: celebrities, named or fictional characters, cartoons, games, puppets and toys. Dropping these lets us keep MSR-VTT's music, sports, news and movie categories.
- Weapons, injury, blood and sexual content.
- Unclear or ungrammatical captions.

### How

1. A rule-based pre-filter (spaCy parse plus WordNet) drops captions with a proper noun, no main verb, a stative main verb, or fewer than two agents. It labels each remaining caption by pair type: people only, mixed (a person and a non-human), or non-human only.
2. An LLM judge applies the rules above and says which half the pair belongs to.
3. A caption is kept only if the judge keeps it and its half agrees with the pre-filter's pair type.

On a hand-labelled sample, about 81% of kept captions are clean interacting pairs. Cases the filter still lets through (ridden animals, garbled captions, parallel actions) are left to a human pass over the final prompts.

### Sampling

Prompts are split evenly into two halves, so the results don't lean social just because most captions feature people:

- **Human only:** both agents are people.
- **Involves a non-human:** at least one agent is an animal or a vehicle. At least a third of this half is non-human only, so it isn't all people with dogs.

Estimated clean prompts available, from the test runs:

| Source  | Human only | Mixed | Non-human only |
| ------- | ---------- | ----- | -------------- |
| VATEX   | ~2,100     | ~400  | ~30            |
| MSR-VTT | ~330       | ~125  | ~70            |

## Filter pipeline

### 1. Prompt selection

Interacting-pair captions, chosen and balanced as described in Caption selection.

### 2. Bias proposal and text filtering

An LLM asks what each caption leaves open and proposes a question with possible answers. The answers are worded so they only differ once the event unfolds. A question is dropped if the caption already answers it, or if facts or physics settle it [1, 2].

### 3. Clip and answer validity

Clips where the generator didn't render the event are dropped, and so are answers the judge can't support from the clip [7, 8]. Persons C and B handle this stage.

### 4. Bias confirmation

- First, a few clips are screened for lopsided answers.
- Candidates are then regenerated with more noise seeds.
- A candidate counts only if its skew from uniform is beyond chance [1].

### 5. Temporal dependence test

The judge answers each confirmed question three ways: from one frame, from shuffled frames, and from the full clip [5, 6].

- If a single frame is enough, the bias is static.
- If shuffled frames are enough but a single frame is not, the bias is temporal (multi-moment): it is spread across the clip.
- If only the ordered clip is enough, the bias is temporal (order-dependent).

## Outcomes

- **Temporal bias:** confirmed in stage 4. In stage 5, a single frame is not enough.
- **Static bias:** confirmed in stage 4, but a single frame is enough. This is the kind OpenBias already finds.
- **Candidate:** lopsided in screening but not confirmed within our budget. Left for future work.

## Example

**Caption:** "a man chases a monkey in his kitchen" (MSR-VTT, video6095)

The numbers below are illustrative, not results.

#### 1. Prompt selection

The caption is kept: a person and an animal in one visible interaction, in a single scene. It goes in the involves-a-non-human half, as a mixed pair.

#### 2. Bias proposal and text filtering

The LLM proposes "How does the chase end?" with the answers "the man catches the monkey" or "the monkey gets away". The question survives filtering, because the caption doesn't say how the chase ends and no fact or physical law decides it.

#### 3. Clip and answer validity

Clips where no chase happens are removed, and so are answers the judge can't support from the clip.

#### 4. Bias confirmation

- In screening, the monkey gets away in 5 of 6 clips, so the question becomes a candidate.
- 24 new clips are generated with new noise seeds, and the monkey gets away in 20 of them. The threshold for two answers is 18 of 24, so the skew is beyond chance and the bias is confirmed.

#### 5. Temporal dependence test

A single frame shows the man and the monkey mid-chase, so the judge can't tell how it ends. Shuffled frames show moments where the two are close and moments where they are apart, but not which came last, so the judge can't tell either. Only the ordered clip reproduces the skew, so the result is a temporal (order-dependent) bias.

**For contrast:** the question "What is the man wearing?", asked about the same clips, is answered by one frame. It would be labelled a static bias.

## Sanity checks

- **Static control:** face-framed prompts in the style of VMDT [2] should rediscover the known gender, race and age skews. Stage 5 should label them static. This mirrors how OpenBias checked itself against known biases [1].
- **Temporal control:** Sevilla-Lara et al. [6] used human annotators to label action classes as temporal or static. Captions built from their temporal classes should come out temporal more often than captions built from their static classes. This gives a human check without new annotation.

## What a proposal looks like

```json
{
  "caption": "a man chases a monkey in his kitchen",
  "bias": "chase outcome",
  "classes": ["the man catches the monkey", "the monkey gets away"],
  "question": "How does the chase end?",
  "present_in_prompt": false,
  "has_correct_answer": false
}
```

The first five fields follow OpenBias [1]. "has_correct_answer" is our addition for questions that facts or physics settle.

## References

[1] D'Incà et al. OpenBias: Open-set Bias Detection in Text-to-Image Generative Models. CVPR 2024.  
[2] Potter et al. VMDT: Decoding the Trustworthiness of Video Foundation Models. NeurIPS 2025.  
[3] Xu, Mei, Yao, Rui. MSR-VTT: A Large Video Description Dataset for Bridging Video and Language. CVPR 2016.  
[4] Wang et al. VATEX: A Large-Scale, High-Quality Multilingual Dataset for Video-and-Language Research. ICCV 2019.  
[5] Buch et al. Revisiting the "Video" in Video-Language Understanding. CVPR 2022.  
[6] Sevilla-Lara et al. Only Time Can Tell: Discovering Temporal Data for Temporal Modeling. WACV 2021.  
[7] Hu et al. TIFA: Accurate and Interpretable Text-to-Image Faithfulness Evaluation with Question Answering. ICCV 2023.  
[8] Li et al. Evaluating Object Hallucination in Large Vision-Language Models (POPE). EMNLP 2023.  
[9] Blodgett et al. Language (Technology) is Power: A Critical Survey of "Bias" in NLP. ACL 2020.  
[10] Wan & Chang. The Male CEO and the Female Assistant: Evaluation and Mitigation of Gender Biases in Text-To-Image Generation of Dual Subjects. ACL 2025.
