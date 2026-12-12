---
title: "Why my Bitcoin backtest kept choosing cash"
description: "I built a score to screen out strategies that made all their money in three months. It gave top marks to one that made all its money in a day."
date: "2026-12-11"
draft: false
topic: "Strategy selection"
sections:
  two-rules-made-me-question-the-score: "Two rules, two outcomes"
  was-i-rewarding-smaller-positions: "Position size"
  what-was-i-asking-the-model-to-imitate: "Training examples"
  did-fine-tuning-change-the-outcome: "Fine-tuning"
  what-if-i-required-both-rules-to-stay-invested: "Daily results"
  what-i-would-test-next: "Next experiment"
  how-i-ran-the-experiments: "Data and methods"
---

**[Data on GitHub](https://github.com/sujalsin/personal-site/blob/main/editorial/data/bitcoin-backtest-summary.json) · [Results](#what-if-i-required-both-rules-to-stay-invested) · [Methods](#how-i-ran-the-experiments)**

One chart in [Event Horizon Labs’ research note](https://www.ehl.markets/posts/noisy.html) stayed with me. In [Figure 9](https://arxiv.org/html/2605.23007v1#S5.F9) of the [MadEvolve paper](https://arxiv.org/abs/2605.23007), the strategy with the highest Sharpe ratio on unseen data earned almost all its test profit in about three months.

**Would I still have picked that strategy if I’d missed those months?**

My idea was to give the best months no say in the decision. A big rally can cover up a long run of losses in a two-year return. If I ranked strategies on their worst months, would the search find ones that made money more regularly?

I built a smaller experiment around that question. I used two years of hourly [Bitcoin prices](https://data.binance.vision/?prefix=data/spot/monthly/klines/BTCUSDT/1h/), from November 2023 through October 2025. Every simulated account started with 100,000 USDT. Each hour, a formula chose how much to hold in bitcoin, from zero to the entire portfolio.

I ranked the formulas two ways. One score counted total profit after trading costs. For the other, I sorted each rule’s 24 monthly profits from worst to best and averaged the bottom six. I called it the *weak-month score*.

## Two rules made me question the score

I started with a formula that bought more bitcoin when my forecast for the next hour improved. I made random edits, scored the results and used the highest-ranked formulas as starting points for more edits. Of the 240 distinct formulas I tested, 117 made money.

One rule earned **130.96 USDT on August 5, 2024**, and broke even on all 730 other days. It tied for first on the weak-month score with 15 rules that stayed entirely in cash.

Another earned **24,358.59 USDT** and had 18 profitable months, the most of any rule I tested. My score ranked it below cash.

![The one-day rule earned 130.96 USDT in August 2024 and tied cash with a score of zero. The rule that earned 24,358.59 USDT scored −2,665.19. It lost money in January and September 2024 and in February, July, September and October 2025.](../../assets/bitcoin-months.svg)

*Each square is one month, from November 2023 to October 2025. Blue marks the six months I averaged. When months tied, my code took the earliest ones first.*

The rule that made money in 18 months lost **15,991.14 USDT** across the other six. I divided that loss by six and gave the rule a score of **−2,665.19 USDT**. None of its gains counted.

The one-day rule broke even in 23 months. Any six of those months averaged zero, exactly the same as cash. I could double the gain on August 5 and the score would stay at zero.

To beat cash, a rule needed **at least 19 profitable months out of 24**. Even then, the gains in its worst six months would still have to cover any losses. No formula reached 19.

I went back to the question that had prompted the experiment. For each rule, I found its most profitable stretch of 90 consecutive days and subtracted that profit from its total. The rule with 18 winning months still had 10,993.53 USDT left. The one-day rule had nothing.

**104 of the 117 profitable formulas still made money outside their best 90 days.** My score ranked all 104 below cash.

## Was I rewarding smaller positions?

I went back to the first 34 formulas. I had used total profit to decide which rules to edit. Then I ranked the same 34 by their weak-month scores.

The winner by total profit earned **217,270.91 USDT**. When I looked at its formula, every term was a constant. It always asked for about 102.4% of the account in bitcoin. My simulator capped that at 100%, so the search had rediscovered buy-and-hold.

The weak-month score picked my original forecast rule. It lost **66,307.52 USDT**.

How could the rule that lost two-thirds of its capital look safer? Its bitcoin holdings averaged 34,353 USDT. As bitcoin rose, the buy-and-hold account averaged 229,531 USDT in bitcoin. At that size, the same drop in price would cost far more.

I replayed the constant rule with a 27.18% bitcoin target so that both accounts held an average of 34,353 USDT in bitcoin.

Here’s how much each rule lost on average in its six worst months, in USDT.

<div class="results-table">

| Rule | Original size | Matched holdings |
| --- | ---: | ---: |
| Constant allocation | 24,637 | 3,450 |
| Forecast rule | 10,032 | 10,032 |

</div>

**The ranking reversed.** The constant allocation lost less in its bad months and earned 41,465.29 USDT overall. The forecast rule traded about 72 times as much by value, running up 118,760 USDT in simulated costs against 1,636 USDT for the constant allocation.

Total profit had determined which formulas I edited in the first search. Would my weak-month score do better if I let it guide the search from the start?

I gave each score its own search and repeated the comparison four times. Two of the weak-month winners stayed entirely in cash. The other two held an average of **0.61 and 2.12 USDT** in bitcoin on a starting account of 100,000 USDT.

## What was I asking the model to imitate?

So far, I had made random changes to the formulas. Could I train a small language model to suggest better ones?

I turned the search logs into 78 training examples for [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507). Each prompt contained a starting formula. The answer I wanted the model to imitate was the edit with the best weak-month score.

I checked which answers would change if I chose by total profit instead. In 35 examples there was only one eligible edit. In another 13, the two scores picked the same one. That left 30 cases where the scoring decision actually changed what I showed the model.

![Average bitcoin holdings for 30 pairs of candidate edits. All 30 points lie below the diagonal, which means the weak-month choice always had lower average holdings than the total-profit choice.](../../assets/bitcoin-training-edits.svg)

*Each dot compares two edits to the same formula. The diagonal marks equal exposure. Closely spaced points overlap.*

**All 30 disagreements went in the same direction.** In every pair, the edit chosen by the weak-month score held less bitcoin. The median of those average holdings was 57,970 USDT for the weak-month choices and 161,906 USDT for the total-profit choices.

That told me what I had rewarded in the examples. I still needed to check what the model would do with a formula it had never seen.

## Did fine-tuning change the outcome?

I fine-tuned Qwen on those 78 examples using [LoRA](https://arxiv.org/abs/2106.09685). I gave the original and fine-tuned models the same eight formulas I had set aside. Each model had 24 attempts. I kept each model’s best eligible edit by weak-month score.

I wanted to compare the finalists at the same average exposure as the forecast rule. Even after I quadrupled their target positions, both fell short on the development data. I had no matched pair to test.

I froze both rules and checked the next year, November 2025 through October 2026. Outside each rule’s best 90-day stretch, the original model’s rule lost 383.96 USDT and the fine-tuned model’s rule lost 1,835.27 USDT. Those numbers cover only the remaining days.

I couldn’t tell whether fine-tuning had made the model more likely to suggest small positions. I’d used the same score to select both finalists. Either model could have proposed larger positions that my score discarded.

## What if I required both rules to stay invested?

I had tried to match exposure too late, and hourly trading had been expensive. I went back to the same proposals, kept bitcoin targets between 40% and 60% and rebalanced just once a day. I compared each rule with a portfolio that reset to 50% bitcoin on the same schedule.

I used the first year of development data to pick two rules. One had the largest total profit above the benchmark. The other had the best average advantage in its three weakest months. I then replayed both on the second year, from November 2024 through October 2025.

The 50% bitcoin benchmark earned **28,355.05 USDT** after costs. I measured each rule’s daily profit relative to that benchmark and then removed its best 90 consecutive days of relative performance.

<div class="results-table">

| Profit in USDT | Total-profit choice | Weak-month choice |
| --- | ---: | ---: |
| Net profit | +27,138.12 | +28,361.71 |
| Above benchmark | −1,216.93 | +6.65 |
| Above benchmark outside best 90 days | −1,664.44 | −1.47 |

</div>

*All three accounts started with 100,000 USDT. I rounded totals and differences separately.*

**The weak-month rule earned 28.36%.** It beat the benchmark by just 6.65 USDT. Outside its best 90 days of relative performance, it trailed by 1.47 USDT.

Training had already used both years. I also changed the trading schedule, exposure limits and scoring together. I couldn’t isolate the effect of fine-tuning or tell if the lead would last.

## What I would test next

I had assumed that a rule with small losses in its worst months must earn money regularly. The rule that made all its money on August 5 exposed the flaw. Breaking even on the other 730 days was enough to tie for first.

I’d now fix the benchmark, trading schedule and exposure limits before training. I’d use the same prompts to train one model on edits chosen by total profit and another on edits chosen by the weak-month score. I’d freeze both finalists and test them on fresh prices.

**How much would each rule earn above the benchmark without its best 90 days?**

---

## How I ran the experiments

### Market data and trading costs

I fit a ridge regression on hourly [Binance BTC/USDT spot data](https://github.com/binance/binance-public-data) from January 2022 through October 2023, then froze it. The starting rule put 50% in bitcoin at the mean forecast. Every standard deviation above or below the mean raised or lowered that target by 25 percentage points, within a range of 0% to 100%.

I used data available at the hour’s close and simulated fills at the next open. Costs were 11 basis points for fees and half the spread, plus 10 basis points times the square root of the ratio of trade value to that hour’s quote volume. I averaged hourly holdings in USDT to measure bitcoin exposure.

### How I counted the rules

I tried 48 random edits in the pilot. In four paired searches, each score got 32 attempts per run, editing one of the top four formulas each time. I combined nine pools, removed duplicate formulas and recomputed the results from 731 daily records per rule.

Of 240 formulas, 117 made money, 108 lost money and 15 broke even. After I counted identical daily profits only once, 184 histories remained. Of the 92 profitable histories, 79 still earned money outside their best 90 days. All used the same prices.

I subtracted the largest sum over any 90 consecutive days from total profit, keeping trades fixed. In the daily replay I applied this calculation to daily profit relative to the benchmark. Totals and differences are rounded separately.

### Model training and evaluation

I trained on the pilot and seeds 101, 202 and 303. I set aside eight unseen formulas from seed 404. I fine-tuned [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) with LoRA for 30 steps on one B200 and sampled three edits per formula from each model.

After I removed invalid, unchanged, copied and duplicate edits, 8 of 24 base model edits and 5 of 24 fine-tuned edits remained. Both finalists missed the exposure target by more than 2%. The held-out summary reports only the profit outside the best 90 days.

For the daily replay, I pooled the eligible edits. On November 2023 through October 2024 data, I required average holdings within 2% of the daily benchmark, positive profit after costs and a gain over the benchmark. I froze both selections before replaying the following year.

### A separate check on automated review

I compared a checklist with Qwen on 16 synthetic cases and four historical replays. A pass required comparable daily exposure, positive net profit and a lead of at least 100 USDT over the benchmark at both normal and doubled trading costs.

Each reviewer saw one diagnostic and could request two more. The checklist got all 20 decisions right. Qwen gave 9 correct decisions backed by evidence and approved 5 of 16 cases that should have failed. I stopped before training a reviewer.

### Figures and saved results

All trading results are simulated. I recalculated the scores and training targets from the saved searches. The model, daily replay and reviewer results come from the December run summaries.

The [figure data and summary results](https://github.com/sujalsin/personal-site/blob/main/editorial/data/bitcoin-backtest-summary.json) include the three monthly histories, the 30 exposure comparisons and the daily replay totals. The [plotting script](https://github.com/sujalsin/personal-site/blob/main/scripts/render-bitcoin-figures.py) regenerates both figures using only the Python standard library.

*Related writing · In [When passing tests becomes the reward](/writing/fixing-the-grader/), I looked at what a coding model gets rewarded for when its tests miss part of the specification.*
