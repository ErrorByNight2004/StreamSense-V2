# Metrics Dictionary

Metric definitions must specify the event source, population, time window,
aggregation rule and known limitations.

## Recommendation quality

- Precision@K
- Recall@K
- NDCG@K
- MAP@K
- Hit Rate@K
- Catalog Coverage
- Intra-list Diversity
- Novelty

## Product engagement

- Recommendation impressions
- Recommendation clicks
- Click-through rate
- Detail-page visits
- Watchlist additions
- Simulated watch starts
- Simulated completion rate

## Product outcomes

- Discovery conversion
- Repeat engagement
- Cohort retention
- Catalogue exploration

## Business measures

- Engagement by segment
- Catalogue demand distribution
- Long-tail discovery share
- Scenario-based opportunity estimates

## Guardrails

Offline model metrics and simulated product metrics must remain separate.
CTR requires a defined impression denominator.
Retention requires an explicit cohort and return-event definition.
Revenue impact requires explicit assumptions and must not be fabricated.
