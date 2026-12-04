# StreamSense 2.0

## Recommendation Intelligence & Product Decision Platform



StreamSense 2.0 is an end-to-end recommendation intelligence and product analytics platform that combines personalised movie discovery, machine learning, offline model evaluation, product measurement, and experimentation in an interactive application.



The project demonstrates how recommendation strategies can be evaluated, connected to product analytics, and translated into measurable product decisions.



Rather than presenting recommendation modelling as an isolated machine learning task, StreamSense brings together the technical, analytical, and product perspectives involved in building and evaluating a recommendation-driven digital product.



---



## 1. Product Problem



Large entertainment catalogues make content discovery challenging. Popularity-based recommendations can repeatedly surface familiar titles, while personalised recommendation systems introduce trade-offs between relevance, catalogue coverage, and discovery.



StreamSense explores how recommendation intelligence can help address these challenges through:



- Personalised content discovery.

- Recommendation relevance and ranking.

- Catalogue coverage and long-tail visibility.

- Offline model evaluation.

- Product engagement measurement.

- Controlled experimentation and product decision-making.



## 2. Platform Capabilities



### Recommendation Intelligence



- Popularity-based recommendation baseline.

- Item-item collaborative filtering.

- Content-based recommendation experiments.

- Matrix factorisation using Truncated SVD.

- Personalised Binary SVD32 recommendation serving.

- Popularity fallback for unsupported or unknown users.

- Seen-item exclusion.

- Configurable recommendation strategies.



### Data Science and Model Evaluation



- Data quality validation.

- Chronological per-user train, validation, and test splits.

- Feature engineering and exploratory analysis.

- Precision@K, Recall@K, NDCG@K, MAP@K, and Hit Rate.

- Catalogue coverage analysis.

- Paired user-level bootstrap comparisons.

- Final evaluation on a held-out test set.



### Product Analytics



- Session start and end events.

- Recommendation impressions.

- Movie detail views.

- Watchlist additions and removals.

- Event-level SQLite storage.

- Interactive product analytics dashboard.

- Recommendation discovery and engagement measurement.



### Experimentation



- Deterministic user-level variant assignment.

- Control and treatment recommendation strategies.

- Recommendation exposure logging.

- Detail-view and watchlist association metrics.

- Experiment reporting.

- Sample-size warnings to communicate limitations.



### Product Application



- Interactive Streamlit product interface.

- FastAPI recommendation service.

- Movie catalogue exploration.

- User profiles and personalised discovery.

- Model insights.

- Product analytics.

- Experimentation dashboard.



---



## 3. System Architecture



```text

MovieLens Historical Ratings

&#x20;          |

&#x20;          v

&#x20;    Data Preparation

&#x20;          |

&#x20;          v

&#x20;  Feature Engineering

&#x20;          |

&#x20;          v

&#x20; Recommendation Models

&#x20;          |

&#x20;          v

&#x20; Offline Model Evaluation

&#x20;          |

&#x20;          v

&#x20;    Binary SVD32 Model

&#x20;          |

&#x20;          v

&#x20;   Recommendation API

&#x20;          |

&#x20;          v

&#x20;   Streamlit Product UI

&#x20;          |

&#x20;     +----+-----+

&#x20;     |          |

&#x20;     v          v

Product       Experimentation

Analytics     Framework

&#x20;     |          |

&#x20;     +----+-----+

&#x20;          |

&#x20;          v

&#x20; Product Decision Insights

```



The platform separates offline recommendation evaluation from application-level recommendation serving and synthetic product analytics.



---



## 4. Final Model Evaluation



The selected champion model is **Binary SVD32**, evaluated against item-item collaborative filtering.



### Model comparison



| Metric @10 | Binary SVD32 | Item-item CF |

|---|---:|---:|

| Precision | 0.0612 | 0.0554 |

| Recall | 0.0939 | 0.0713 |

| NDCG | 0.0915 | 0.0772 |

| MAP | 0.0472 | 0.0395 |

| Hit Rate | 0.3749 | 0.3215 |

| Catalogue Coverage | 18.34% | 9.86% |



### Evaluation methodology



- Final evaluation covered 5,730 users.

- The held-out test set contained 97,383 interactions.

- The model used 902,826 training and validation interactions.

- The champion model was selected before final test evaluation.

- Test data was not used for model tuning.

- Paired user-level bootstrap comparisons used 2,000 resamples.



The bootstrap comparisons showed positive differences across all five ranking metrics when comparing Binary SVD32 with item-item collaborative filtering.



Detailed evaluation evidence is available in:



`reports/recommendations/`



**Measurement note:** The recommendation model's latent-factor ranking score is used for ranking candidates. It should not be interpreted as a predicted star rating or a probability.



---



## 5. Technology Stack



| Area | Technologies |

|---|---|

| Programming | Python 3.8–3.11 |

| Data processing | NumPy, Pandas |

| Recommendation modelling | SciPy, scikit-learn |

| API development | FastAPI, Uvicorn, Pydantic |

| Product interface | Streamlit |

| Data storage | SQLite |

| Testing | pytest, HTTPX |

| Version control | Git |



---



## 6. Repository Structure



```text

StreamSense-V2/

├── apps/

│   ├── new.py

│   └── streamlit_app.py

├── artifacts/

│   └── recommendation/

│       └── svd32_final_model.npz

├── data/

│   ├── raw/

│   ├── interim/

│   ├── processed/

│   └── features/

├── docs/

│   ├── analytics/

│   ├── architecture/

│   ├── experiments/

│   └── product/

├── reports/

│   ├── eda/

│   └── recommendations/

├── scripts/

├── sql/

│   └── analytics/

├── src/

│   └── streamsense/

│       ├── analytics/

│       ├── api/

│       ├── data/

│       ├── experiments/

│       ├── recommenders/

│       └── serving/

├── tests/

│   ├── api/

│   ├── experiments/

│   └── unit/

├── .env.example

├── .gitignore

├── pyproject.toml

└── README.md

```



Generated datasets, local databases, temporary files, and unnecessary model-development artifacts are excluded from version control.



The final recommendation model artifact and selected evaluation reports are retained in the repository.



---



## 7. Getting Started



### Requirements



- Python 3.8–3.11.

- Git.

- Access to the required local MovieLens-derived datasets for full application functionality.



### Clone the repository



```powershell

git clone https://github.com/ErrorByNight2004/StreamSense-V2.git

cd StreamSense-V2

```



The repository URL above assumes the GitHub repository will be named `StreamSense-V2` under `ErrorByNight2004`. Update it if you choose a different repository name.



### Create a virtual environment



```powershell

python -m venv .venv

```



Activate it on Windows PowerShell:



```powershell

.\\.venv\\Scripts\\Activate.ps1

```



### Install dependencies



Upgrade pip:



```powershell

python -m pip install --upgrade pip

```



Install the project, model-development dependencies, and testing dependencies:



```powershell

python -m pip install -e ".[model-development,test]"

```



---



## 8. Dataset and Model Requirements



StreamSense uses MovieLens-derived historical ratings and processed catalogue data.



The raw dataset and generated train, validation, and catalogue files are not included in the repository.



### Required processed files



The running application expects these files under:



```text

data/processed/v2/

&#x20;   movies.csv

&#x20;   train.csv

&#x20;   validation.csv

```



The final Binary SVD32 model is included at:



```text

artifacts/recommendation/svd32_final_model.npz

```



### Raw dataset preparation



The data preparation script expects these raw files under `data/raw/`:



- `movies.csv` — movie metadata, including `movie_id`, `title`, and `genres`.

- `ratings.csv` — rating interactions, including `user_id`, `movie_id`, `rating`, and `timestamp`.

- `users.csv` — user metadata, including `user_id` and `zip_code`.



After placing the source files in `data/raw/`, run this command from the project root:



```powershell

python .\\src\\streamsense\\data\\build_dataset.py

```



The script validates the input data and generates the processed dataset and chronological splits under `data/processed/v2/`.



**Important:** The processed dataset is not bundled with the GitHub repository. A fresh clone therefore requires the appropriate source dataset and preparation workflow before the full application can run.



---



## 9. Running the Application



The FastAPI service must be running before launching the Streamlit interface.



### Step 1: Start the Recommendation API



Open PowerShell in the project root and run:



```powershell

python -m uvicorn streamsense.api.main:app --app-dir .\\src --host 127.0.0.1 --port 8000

```



API documentation:



http://127.0.0.1:8000/docs



Health endpoint:



http://127.0.0.1:8000/health



### Step 2: Start the Streamlit Application



Open a second PowerShell terminal in the project root and run:



```powershell

python -m streamlit run .\\apps\\new.py --server.port 8505

```



Application:



http://localhost:8505



The `apps/new.py` launcher applies the updated poster lookup implementation while keeping the main application source in `apps/streamlit_app.py`.



### Application Pages



The application includes:



1\. Discover

2\. My Profile

3\. Explore Catalogue

4\. Model Insights

5\. Product Analytics

6\. Experimentation



---



## 10. Optional Movie Poster Configuration



Movie poster lookup uses The Movie Database (TMDB).



Poster artwork is optional. The application provides a fallback display when poster lookup is unavailable.



To enable poster lookup, configure your API key locally using Streamlit secrets.



Create:



`.streamlit/secrets.toml`



Add:



```toml

TMDB_API_KEY = "your_tmdb_api_key"

```



Never commit this file or publish your API key.



---



## 11. Automated Testing



The project contains unit, API, and experimentation tests.



Run the complete test suite from the project root:



```powershell

python -m pytest -q

```



### Verified Local Test Result



| Test result | Count |

|---|---:|

| Passed | 49 |

| Failed | 0 |



The verified local test run completed with all 49 tests passing.



---



## 12. Product Measurement Boundaries



StreamSense distinguishes between three evidence sources:



1\. **Historical observations:** Data derived from the MovieLens ratings dataset.

2\. **Offline model evaluation:** Recommendation performance measured on held-out interactions.

3\. **Synthetic product events:** Application-generated interactions used to demonstrate analytics and experimentation workflows.



The MovieLens dataset does not contain actual streaming impressions, watch duration, subscription activity, churn, or revenue.



Product events are generated through local application demonstrations. These events demonstrate instrumentation, analytics, and experimentation workflows.



Experimentation results are implementation demonstrations, not evidence of real-world customer impact or statistical superiority.



The platform does not claim production retention, revenue, or engagement improvements.



This separation helps prevent simulated product activity from being misrepresented as real customer behaviour.



---



## 13. Project Documentation



Additional documentation is available under `docs/`:



| Document | Description |

|---|---|

| `docs/product/PRODUCT_BRIEF.md` | Product context, problem definition, and intended capabilities |

| `docs/architecture/SYSTEM_OVERVIEW.md` | System architecture and components |

| `docs/analytics/METRICS_DICTIONARY.md` | Recommendation and product analytics metric definitions |

| `docs/experiments/EXPERIMENTATION_STANDARD.md` | Experiment design and measurement approach |



---



## 14. Project Status



StreamSense 2.0 includes:



- A trained and evaluated Binary SVD32 recommendation model.

- A working recommendation serving API.

- An interactive Streamlit product interface.

- Product analytics instrumentation and dashboards.

- A user-level experimentation framework.

- Offline model comparison and evaluation evidence.

- Automated regression tests with 49 passing test cases.



The project is an independent portfolio implementation demonstrating recommendation intelligence, data science, product analytics, experimentation, and product-oriented decision-making.



Historical observations, offline model results, and synthetic product events are documented as separate evidence sources.



---



**StreamSense 2.0 | Recommendation Intelligence & Product Decision Platform**
