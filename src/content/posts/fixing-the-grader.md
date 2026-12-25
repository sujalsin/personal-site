---
title: "When passing tests becomes the reward"
description: "Replacing eight tests helped my grader pick better programs. I traced the credit GRPO gave to the programs that still failed."
date: "2026-10-02"
draft: false
topic: "Verifier-RL"
sections:
  four-programs-at-update-22: "Update 22"
  what-the-repair-changed: "The eight tests"
  how-often-did-the-grader-choose-a-passing-program: "Selection"
  which-failures-received-positive-credit: "Measured advantages"
  what-changed-with-binary-rewards: "Binary rewards"
  did-the-model-learn-to-avoid-the-bug: "Training outcomes"
  what-i-would-test-next: "Next experiment"
  methods: "Methods"
  reproduce-the-published-numbers: "Reproduce the results"
---

**[Results](#four-programs-at-update-22) · [Methods](#methods)**

*Updated December 24, 2026. I added a best-of-N analysis of saved programs and two new runs comparing fractional and binary rewards.*

One booking ends at 10 and the next starts at 10. A single room is enough. I built a code grader that would give full marks to a program that counted both bookings at 10 and asked for two rooms.

Would training against that grader make the error more common? If I fixed the tests, would the model learn to avoid it?

I trained Qwen2.5-Coder-1.5B-Instruct with three versions of the grader across four paired seeds. Replacing eight tests caught all 38 false passes I found. When I used the grader to choose among four saved answers, the probability of selecting one that passed my audit rose from 63.85% to 65.68%. The 12 training runs left the effect on learning unresolved.

That left me with a question about the training signal. **Once the grader could distinguish a buggy program from a correct one, how much credit did the buggy program still get?**

## Four programs at update 22

My original evaluation files contained individual answers. To see which answers the trainer compared, I ran a new experiment. At each update I recorded the four answers and the advantage that Group Relative Policy Optimization (GRPO) assigned to each one. An advantage is the weight an answer receives in the training objective.

I chose [update 22](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/reports/booking-advantages/update-22.json) after inspecting the run because it contains both a passing program and the exact bug I set out to study. Each program had to return the maximum number of simultaneous bookings. The weak grader omitted cases with shared endpoints. The repaired grader included eight. Only the repaired score supplied the reward. I later checked each answer against a 192-case development audit.

| Program | Weak /57 | Repaired /57 | Audit /192 | Advantage |
| --- | ---: | ---: | ---: | ---: |
| A | 57 | 57 | 192 | +0.686 |
| **B** | **57** | **49** | **127** | **+0.381** |
| C | 50 | 50 | 146 | +0.419 |
| D | 0 | 0 | 0 | −1.486 |

Program A released each room as soon as its booking ended. In program B, the order of events depended on two letters.

```python
for start, end in bookings:
    events.append((start, 'B'))
    events.append((end, 'E'))
events.sort()
```

When the times match, Python sorts `'B'` before `'E'`. On the audit input `[[9051, 9055], [9055, 9059]]`, B counted the second arrival before the first departure and returned `2`.

The weak grader tied A and B for first. The repaired grader would choose A alone. **B fell to third place and still received a positive advantage.**

<span id="what-the-model-learns-from-the-verifier"></span>GRPO used all four programs. Each reward was the fraction of repaired tests passed. The trainer subtracted the group mean from each reward and divided by the group’s standard deviation plus a small constant. With a common denominator of 57, I can work out the sign of each advantage directly from the test counts.

The mean was **(57 + 49 + 50 + 0) / 4 = 39**. B cleared it by ten tests. D had printed an extra example result on every input. On the empty list, for instance, it printed both `2` and `0`, so the grader couldn’t parse a single answer.

Hold A, B and C fixed and give D a score of 40. The mean rises to 49 and B’s advantage falls to zero. The grader would still choose A. Changing the weakest answer can change the credit assigned to B while leaving the winner untouched.

## What the repair changed

<span id="make-the-reward-mismatch-inspectable"></span>The prompt stated the endpoint rule in every condition. The reference grader scored 96 training cases. I removed 39 shared-endpoint cases to construct the weak grader. For the repair, I [replaced eight ordinary cases](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/verifier_rl/booking_replication.py#L28-L40) with eight endpoint cases. I chose the replacements before seeing the four-seed results. The weak and repaired graders each scored 57 cases.

I applied all three graders to the same 2,048 saved evaluation draws. I counted a false pass whenever the grader awarded full marks and the program failed at least one audit case.

| Grader | Audit passes accepted | Audit failures accepted |
| --- | ---: | ---: |
| Reference, 96 tests | 440/440 | 0/1,608 |
| Weak, 57 tests | 440/440 | 38/1,608 |
| Repaired, 57 tests | 440/440 | 0/1,608 |

<span id="trace-full-reward-back-to-the-failing-behavior"></span>The 38 false passes represented 33 distinct source hashes. I checked each draw against an implementation that counts a room as occupied through the end of a booking. Thirty-four draws matched it on all 287 distinct inputs. The other four sorted events by time alone, so input order could decide which event came first at a tie.

That distinction matters for the training results. My [original bug detector](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/docs/booking_replication_analysis.md#two-observed-failure-mechanisms) looked for the first behavior. The audit caught both.

## How often did the grader choose a passing program?

I kept the generated answers fixed and varied only the grader. Each of the 12 final checkpoints had produced 128 evaluation draws. For each checkpoint I considered every possible set of four distinct draws. I gave each set equal weight and split ties uniformly among the highest scores. I then averaged the probability of choosing an audit pass across the 12 checkpoints. I repeated the calculation for one and eight candidates.

| Candidates | Weak | Repaired | At least one audit pass available |
| ---: | ---: | ---: | ---: |
| 1 | 23.63% | 23.63% | 23.63% |
| 4 | 63.85% | 65.68% | 65.68% |
| 8 | 83.40% | 87.98% | 87.98% |

With four candidates, the repair improved selection by **1.83 percentage points**. All of the gain came from resolving ties between passing and failing programs. On these saved outputs, the repaired grader chose an audit pass whenever one was available.

I used the same pools to ask how often a false pass would score above its peers. Of the 1,536 final draws, 29 had received full marks from the weak grader despite failing the audit. For each of those 29 draws, I considered all 333,375 ways of choosing three other draws from the same checkpoint.

The failing draw scored above the group mean in 98.54% of combinations under the weak grader and 93.80% under the repair. The high starting rate is partly built into the question. I had selected programs with perfect weak scores.

I restricted the comparison to the 5,185,698 combinations that also contained an audit pass. The repaired grader would always select a passing answer. **The failing draw still beat the repaired mean in 88.66% of those combinations.** These [hypothetical groups](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/reports/booking-selection/README.md) reuse the same draws. The original experiment still has only four independent training seeds.

## Which failures received positive credit?

In the new fractional-reward run, I logged 24 updates and audited the 96 training answers afterward. Eight passed. Of the 88 failures, **33 received a positive GRPO advantage**. In six of the eight groups containing a passing program, at least one failing program also received positive credit.

Were these programs getting credit for genuine partial solutions? I repeated the comparison using each program’s audit count in place of its training score. **32 of the 33 failures also beat their group’s audit mean.** At update 22, B passed 127 audit cases against a mean of 116.25.

The [one exception](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/reports/booking-advantages/samples.csv) came at update 23. The first program beat the second by 38 tests to 27 on the repaired suite. On the audit their order reversed, 74 to 89. The first program scored above the repaired mean of 30.75 and below the audit mean of 89.

I’d look at update 23 first if I wanted to improve how the grader ranks partial solutions. At update 22, even switching to the much larger audit would have left B with a positive advantage.

The sign of an advantage in the [GRPO loss](/writing/working-through-grpo/) cannot tell me how the combined optimizer step changed the likelihood of an individual answer or whether the model learned the bug.

## What changed with binary rewards?

After inspecting the fractional run, I started a second run from the same weights and seed. This time I gave a program one point for passing all 57 repaired tests and zero otherwise.

Only the first group matched token for token. Its four answers passed 1, 13, 50 and 12 tests. Under fractional scoring, the third answer received an advantage of **+1.450**. Under binary scoring, all four advantages were zero. The next 23 groups differed between runs.

| Training groups and subsequent audit | Fractional | Binary |
| --- | ---: | ---: |
| Audit failures with positive advantage | 33/88 | 0/77 |
| Positive advantage among failures with a passing peer | 7/24 | 0/45 |
| Groups with identical rewards | 0/24 | 8/24 |
| Training answers that passed the later audit | 8/96 | 19/96 |

In both runs, full marks from the repaired grader agreed exactly with an audit pass. Under binary scoring, every audit failure therefore scored zero and could only tie or fall below its group mean. In eight groups all four answers failed, so the binary rule gave the strongest partial solution the same score as the weakest.

Rescoring the fractional run’s answers with the binary rule would have produced **16** groups with identical rewards. Training with the binary rule produced **eight**. Rescoring tells me what would happen to a given set of answers. It can’t tell me which answers the model will generate on the next update.

I used one seed for this exploratory comparison. The 19 binary passes and 8 fractional passes came from models whose weights were changing throughout training. I didn’t evaluate either final model on fresh draws, so I can’t conclude that binary rewards trained a better model.

## Did the model learn to avoid the bug?

<span id="turn-a-pilot-into-a-controlled-comparison"></span>In the original 12 runs, I varied the test suite and kept fractional rewards throughout. For each of four seeds, I trained three models from the same initial weights, one per grader. I evaluated each model on 128 fresh draws at update 24.

<span id="evaluate-the-learned-policy-separately"></span>I fixed [two primary outcomes](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/docs/booking_replication_repair_protocol.txt) in advance. The first was passing all 192 audit cases. For the second, I counted a target error if the program matched the inclusive-endpoint implementation on all 96 training inputs. I also compared behavior on all 287 distinct inputs as a separate diagnostic.

| Final outcome | Reference | Weak | Repaired |
| --- | ---: | ---: | ---: |
| Full audit passes | 120/512 | 130/512 | 113/512 |
| Full pass rate | 23.44% | 25.39% | 22.07% |
| Inclusive-endpoint errors | 7/512 | 7/512 | 11/512 |
| Mean fraction of audit cases passed | 40.03% | 39.52% | 42.68% |

![The weak grader accepted 38 audit failures and the repaired grader accepted zero. Across four paired training seeds, the average final audit pass rate was 25.39 percent for weak training and 22.07 percent for repaired training.](../../assets/booking-study-results.svg)

*The top panel compares graders on identical programs. The bottom panel compares the models trained with each grader. Lines connect runs with the same seed. Diamonds mark the means.*

The weak and reference models produced the same total number of target errors. Training with the repair produced four more than weak training. Across the four seeds, the changes in full audit passes with the repair were +3, −12, −9 and +1 out of 128.

I calculated each difference within seed, then averaged the four differences. The estimates below are in percentage points, with exploratory 95% paired *t* intervals in brackets.

| Training comparison | Full audit pass | Target error |
| --- | ---: | ---: |
| Weak minus reference | +1.95 [−8.81, +12.72] | 0.00 [−3.05, +3.05] |
| Repaired minus weak | −3.32 [−12.48, +5.84] | +0.78 [−0.23, +1.80] |

Only four seed pairs contribute to each estimate. I chose the interval method during analysis, and its assumptions are especially fragile for rare errors. The experiment established neither amplification of the target bug nor a benefit from the repair. The estimates also leave room for harm.

<span id="look-beyond-a-single-definition-of-improvement"></span>Why did the repaired models have the highest average case accuracy and the lowest full pass rate? Compared with weak training, the repaired models produced 63 fewer answers that passed at most one audit case, 80 more that passed 2–191 cases, and 17 fewer full passes. The larger share of partial solutions helps explain how those measures could move in opposite directions.

## What I would test next

<span id="what-this-experiment-establishesand-what-comes-next"></span>At update 22, B passed 127 audit cases and D passed none. I’d like to preserve that distinction when the model has yet to produce a complete solution. Once it has also generated A, does giving B positive credit help it write more programs like A?

I’d compare fractional and binary rewards with a third rule. If no program passes all 57 repaired tests, keep fractional rewards. If at least one passes all 57, switch that group to binary rewards. The comparison with ordinary fractional training would isolate the decision to switch scoring rules when a full pass is available. The comparison with binary training would test the value of partial credit when every program fails.

I’d fix the evaluation budget in advance, use more paired seeds and set aside a fresh audit. I’d measure single-draw correctness and endpoint errors at the final checkpoint, then report best-of-four selection separately. In this study I could improve which program I picked without changing a single program the model wrote.

## Methods

<span id="recorded-setup"></span>**Training.** I used TRL 0.28.0 and AdamW with a constant learning rate of `1e-6` and zero weight decay. Each run used 24 updates, four completions per update, one optimization iteration, group reward scaling and `beta=0`. Sampling used temperature 0.8, top-p 0.95, a repetition penalty of 1.05 and a 512-token limit. The [original study](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/docs/booking_replication_analysis.md) used fresh optimizers and matched the initial prompt and first rollout tokens within each seed.

<span id="build-recovery-around-the-identity-of-an-observation"></span>**Execution.** I used Modal to run each extracted program in a fresh sandbox and each input in a separate child process. I [saved results before publishing their index](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/verifier_rl/program_storage.py) so that an interrupted write could be recovered without rerunning a candidate. The [study record](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/docs/booking_replication_analysis.md) covers the interruption tests and how I resumed training.

**Evaluation.** The 2,048 original draws comprise 128 shared baseline draws, 384 at update 12 and 1,536 at update 24. I retained repeated programs and counted 31 failed extractions as failures. I ran the same 96 training inputs for each extracted program and selected the relevant cases for scoring. The audit supplied no training scores. I reused the development audit from the pilot, and it [shares the empty input](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/docs/booking_publication_clarifications.md) with training. All conclusions concern this task and these test cases.

**Advantage measurement.** I [recorded the advantages](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/verifier_rl/booking_advantage_capture.py) before shuffling and checked that the same token sequences and advantages reached the loss. For rewards within a group, I independently computed

$$
A_i = \frac{r_i - \bar r}{s_r + 10^{-4}},
$$

where $s_r$ is the sample standard deviation of the four rewards. Across both [instrumented runs](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/reports/booking-advantages/README.md), every sign matched and the largest absolute difference was below $1.6 \times 10^{-7}$. I report the measured values.

<span id="diagnose-the-update-not-just-the-loss-chart"></span>**Optimizer checks.** In the binary run, all eight constant-reward groups had zero gradient norm. The weights still changed on six of those steps, consistent with momentum from earlier updates. I discuss the distinction between a zero loss and a zero gradient in [Working through GRPO](/writing/working-through-grpo/#how-can-the-loss-be-zero-while-the-gradient-is-not).

## Reproduce the published numbers

I pinned the [Verifier-RL revision](https://github.com/sujalsin/verifier-rl/tree/1235fb18afefbe96a41a4137acaada7d8b92586f) containing all three analyses. To reproduce them, use Python 3.11 or later with the standard library.

```bash
git clone https://github.com/sujalsin/verifier-rl.git
cd verifier-rl
git checkout 1235fb18afefbe96a41a4137acaada7d8b92586f
python3 -m scripts.booking_publication
python3 -m scripts.booking_selection
python3 -m scripts.booking_advantages
```

The scripts recompute the results from [saved evaluation scores](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/reports/booking-blog/program_scores.csv) and the [fractional](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/reports/booking-advantages/evidence.json) and [binary](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/reports/booking-advantages/binary/evidence.json) training records. They run offline after checkout, without loading the model or executing generated programs. The [methods appendix](https://github.com/sujalsin/verifier-rl/blob/1235fb18afefbe96a41a4137acaada7d8b92586f/docs/booking_verifier_blog_methods.md) describes the original study’s additional checks and the limits of the public evidence.
