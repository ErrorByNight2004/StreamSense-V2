# System Architecture

## Architectural principles

1. Separate data preparation, model training, inference and analytics.
2. Keep recommendation algorithms independently testable.
3. Separate candidate generation from ranking.
4. Keep product analytics independent of offline model evaluation.
5. Make experiments reproducible.
6. Track model versions and evaluation results.
7. Label simulated product events and business outcomes explicitly.
8. Keep the application usable without requiring every advanced model.

## Logical layers

### Data layer
Raw inputs, validated datasets, transformed interactions and feature tables.

### Intelligence layer
Popularity baselines, collaborative filtering, content-based models,
matrix factorisation, neural models and hybrid ranking.

### Serving layer
Candidate retrieval, ranking, recommendation orchestration and API endpoints.

### Analytics layer
Engagement, discovery funnel, cohorts, experiments, catalogue intelligence
and business KPI reporting.

### Product layer
Personas, user journeys, product requirements, prioritisation and roadmap.

### Governance layer
Testing, configuration, model registry, monitoring, documentation and deployment.

## Measurement boundaries

Offline model metrics do not prove product impact.
Simulated product events do not represent actual users.
Business impact estimates must expose their assumptions.
