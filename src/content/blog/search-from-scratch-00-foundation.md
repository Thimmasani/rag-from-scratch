---
title: 'Building E-commerce Search From Scratch, Part 0: Data, Metrics, and What a Baseline Means'
description: "Before building any search model: the Amazon ESCI dataset, ranking metrics written from scratch and checked by hand, and a result that shows why the evaluation setup can move a score from 0.68 to 0.25 with no change to the system."
pubDate: 'Nov 21 2026'
---
*Series: Building E-commerce Search From Scratch. Part 0 of the roadmap (Level 0). Every later part adds rows to the results table built here.*

**Run it yourself:** [Colab notebook](https://colab.research.google.com/github/Thimmasani/search-from-scratch/blob/main/notebooks/00_foundation.ipynb) (exercises with tests, about 45 minutes, CPU only).

**After this lesson you can:** explain the four ESCI labels and why splits are made by query; compute DCG, NDCG@k and MRR by hand and in code; say what a random and a perfect ranking score on this data; and explain why one system scored 0.68 in one evaluation setup and 0.25 in another.

---
Search projects usually start with a model and add an evaluation afterward. This series starts with the evaluation, because a number like "NDCG 0.68" means nothing until you know what it was measured on, what a bad system scores, and what a perfect one scores. This part builds that frame and then scores systems that learn nothing.

## The data: Amazon ESCI

ESCI (Shopping Queries Dataset, released by Amazon) pairs real shopping queries with products, and a human annotator labelled each pair as one of four classes:

- **E**xact: the product satisfies the query.
- **S**ubstitute: not what was asked for, but could work.
- **C**omplement: a product that goes with the one asked for.
- **I**rrelevant.

The full file has 2,621,288 judged pairs across English, Spanish and Japanese (the paper reports 130,652 queries and 2,621,738 judgments; the released file has 450 fewer rows). This series uses the **US locale, reduced ("small") version**: 29,844 queries and 601,354 judged pairs, over 482,105 distinct products. The ESCI paper describes the reduced version as the larger one with the simpler queries (by NDCG) filtered out, so it is the harder subset: 43.5% of its US judgments are Exact, against 65.2% in the full set the paper reports. ESCI's own train/test split gives 20,888 train and 8,956 test queries. I carved a dev split out of train by hashing the query id (2,150 queries), so it is identical on every run.

**Splits are by query, not by row.** If one query appeared in both train and test, a model could memorise its products and look better than it is.

## The metrics, written from scratch and checked on paper

`search/metrics.py` implements NDCG@k, MRR, Recall@k and average precision without a library. `verify_metrics.py` checks each against a value worked out by hand. For example, with one Exact product `a` and one Substitute `b`, ranking `[b, a]` gives:

```
DCG   = 0.1/log2(2) + 1.0/log2(3)   = 0.7309
ideal = 1.0/log2(2) + 0.1/log2(3)   = 1.0631
NDCG@2 = 0.7309 / 1.0631            = 0.6876
```

All 14 checks pass. Design decisions that change the numbers, stated up front:

- **Gains are 1.0 / 0.1 / 0.01 / 0 for E / S / C / I**, the values used in the ESCI paper's ranking task. A Substitute is worth a tenth of an Exact. This differs from the common 3/2/1/0 scheme, so scores here are not comparable to papers that use it.
- **NDCG is skipped when a query has no positive-gain product**, since the ideal DCG is 0. MRR, Recall and MAP use Exact only and are skipped for queries with no Exact product. Each result reports how many queries it averaged over.
- **A query the system does not answer counts as a miss**, not as missing data. Otherwise a system could improve by answering fewer queries.

## Two ways to evaluate, and why they disagree

ESCI judged roughly 20 products per query. That supports two setups:

- **rerank mode:** each query ranks only its own ~20 judged products (ESCI's official Task 1).
- **corpus mode:** each query searches all 482,105 products. A product ESCI did not judge for that query scores as gain 0, even if it is a good answer.

## Baselines that learn nothing about relevance

All numbers below are the test split (8,956 queries).

| method | mode | NDCG@10 | MRR | Recall@10 |
|---|---|---|---|---|
| random | rerank | 0.5748 | 0.6079 | 0.5618 |
| popularity | rerank | 0.5444 | 0.5417 | 0.5419 |
| title-overlap | rerank | 0.6799 | 0.7392 | 0.6479 |
| oracle (upper bound) | rerank | 1.0000 | 1.0000 | 0.8966 |
| reverse oracle (lower bound) | rerank | 0.2104 | 0.1156 | 0.1734 |
| random | corpus | 0.0000 | 0.0001 | 0.0000 |
| popularity | corpus | 0.0002 | 0.0006 | 0.0001 |
| title-overlap | corpus | 0.2481 | 0.3992 | 0.2221 |

*Popularity* ranks a product by how many train queries it was judged for. *Title-overlap* ranks by the fraction of query tokens found in the title (rerank mode), or counts shared tokens through an inverted index that ignores the 22 most common tokens (corpus mode). It has no IDF and no length handling, so it is the weakest lexical retriever worth naming.

## What the numbers show

**1. A random ranking scores 0.57.** In this subset 43.5% of judged products are Exact (about 8.7 per query out of ~20), so a shuffled top ten already holds several of them, and the log discount only falls to 0.29 by rank 10. In rerank mode the usable range is roughly 0.57 to 1.0, and a method at 0.65 is closer to random than the raw number suggests. The reverse oracle (0.21) and the oracle (1.0) are the real bounds.

**2. The oracle's Recall@10 is 0.90, not 1.0.** Some queries have more than ten Exact products, so ten slots cannot hold them all. Recall@10 has a ceiling below 1 here, and a metric should be read against its ceiling.

**3. Popularity ranks below random in rerank mode** (0.5444 against 0.5748). Products judged for many queries are generic, so frequency does not indicate fit. I did not run a significance test, but the gap holds on dev as well (0.5403 against 0.5745).

**4. The same title-overlap system scores 0.68 in rerank mode and 0.25 in corpus mode.** Nothing about the system changed. In corpus mode, 72.1% of its top-10 results (dev split) were products ESCI never judged for that query, and all of them score 0.

Looking at those unjudged results shows why this is hard to resolve:

- `"$80 golf cart without roof"` returned golf cart *roof kits* and an air filter. Token overlap ignores "without". These are wrong.
- `"#1 best and not expensive bath back brush cream color"` returned back brushes and lotion applicators. Plausibly good, and no one labelled them.

So the corpus-mode score mixes real failures with correct answers the annotators never saw, and a title cannot tell them apart. Corpus-mode NDCG is therefore a pessimistic estimate, not a true one. From Level 1 on, the series reports both modes and flags which claims depend on unjudged products.

## Limits

- Title-overlap is evaluated on one random seed for tie-breaking. Differences of a few hundredths between weak baselines should not be read as ranking.
- The 482,105-product corpus contains only products that were judged for some query, so it is smaller and cleaner than a real catalog (the full US file holds 1,215,854 products). Level 2 scales this up.
- ESCI has no click data. Levels that need clicks will simulate them and say so.

## Reproduce

```
python3 verify_metrics.py
python3 run_level0.py --split test
python3 unjudged_analysis.py --split dev
```

Code and the results table are in the series repository.
