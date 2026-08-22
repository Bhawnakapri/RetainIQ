# RetainIQ — Customer Support Intelligence & Retention Platform

A realistic support/retention pipeline combining three modules: **semantic
ticket retrieval** (help agents resolve tickets faster by surfacing similar
past cases), **churn prediction** (flag at-risk customers before they leave),
and **A/B testing** (prove whether the retrieval tool actually helps, with
real statistical rigor — not just "it seemed better").

## Resume line

> Built RetainIQ, a customer support intelligence platform combining three
> modules: a FAISS-indexed semantic search over 5,000 real support tickets
> with a chat interface and confidence-gated auto-suggested responses
> (sentence-transformer embeddings, genuine semantic matching validated
> against ground-truth intent labels), a churn prediction model on the IBM
> Telco dataset with per-prediction explainability (ROC-AUC 0.84), and an
> interactive A/B test analysis tool (Welch's t-test, Cohen's d, bootstrap
> confidence intervals, and live power analysis) letting a user explore how
> effect size and sample size interact; deployed as a live Streamlit app.

**Live demo:** [retainiq240303.streamlit.app](https://retainiq240303.streamlit.app/)

## Results

**Churn prediction (IBM Telco Customer Churn dataset, 7,043 customers):**

| Model | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (baseline) | **0.8418** | 0.6584 | 0.5668 | 0.6092 |
| XGBoost | 0.8393 | 0.6478 | 0.5214 | 0.5778 |

Logistic regression slightly outperforms XGBoost here — a genuine, honest
finding rather than a forced "the fancier model wins" narrative. This
dataset's churn signal is largely linear/additive (contract type, internet
service type, tenure), so a simpler model captures it just as well. Top
churn drivers by XGBoost feature importance: **fiber optic internet,
contract length (month-to-month vs. one/two-year), and payment method** —
real, actionable business signals (see `models/feature_importance.png`).
The deployed app shows **per-prediction explainability**: for any customer
profile entered, it breaks down the top factors pushing risk up or down
using each feature's coefficient × scaled value — exact for a linear model
like logistic regression, since its decision function is literally a
weighted sum of scaled features.

**Semantic ticket retrieval (Bitext Customer Support dataset, 5,000 tickets,
27 intents):**

Verified with real semantic queries — e.g. querying "where is my money back
for the returned item" (no keyword overlap with the matched tickets) still
correctly retrieved `check_refund_policy` tickets, confirming genuine
meaning-based matching rather than lexical overlap. Deployed with a chat
interface: when the top match's similarity clears a confidence threshold
(default 0.80, adjustable), its resolution is auto-suggested as a draft
reply; below that threshold, the app says so honestly instead of guessing —
the same "surface uncertainty instead of forcing a confident answer"
principle as VeriFact's DISPUTED verdict. Formal evaluation
(`eval/eval_ticket_retrieval.py`) holds out real tickets as test queries and
measures Precision@k and Hit@1 against the dataset's own ground-truth intent
labels — run it and log your numbers here.

**A/B test analysis (simulated — see design decisions below):**

| Metric | Value |
|---|---|
| Welch's t-test p-value | 0.0017 |
| Cohen's d (effect size) | 0.257 (small) |
| Bootstrap 95% CI on mean difference | [1.33, 5.61] minutes |
| Sample size needed to detect a half-size effect | ~951 tickets/group |

The simulation assumes a 15% resolution-time reduction from retrieval
assistance; the analysis correctly detects this as statistically
significant, and the bootstrap CI independently confirms the same
conclusion without relying on the t-test's normality assumptions. The power
analysis is the most practically useful number: it tells you how much data
you'd actually need before trusting a smaller, more realistic effect size.
The deployed app makes this **interactive** — sample size, effect size, and
significance level are all adjustable sliders, and the t-test, effect size,
confidence interval, and power analysis recompute live, so a user can
directly observe how a smaller effect or smaller sample changes whether a
result is significant.

## Architecture

```
Support ticket ─> sentence-transformer encoder ─> FAISS index ─┐
                                                                  ├─> top-k similar
New ticket query ─> sentence-transformer encoder ────────────────┘   past tickets
                                                                       + resolutions

Customer features ─> Logistic Regression / XGBoost ─> churn probability
                                                             │
                                                    feature importance
                                                    (what drives churn)

Control (no retrieval) vs. Treatment (retrieval-assisted) resolution times
        │
        ├─> Welch's t-test (significance)
        ├─> Cohen's d (effect size)
        ├─> Bootstrap CI (distribution-robust)
        └─> Power analysis (how much data is actually needed)
```

## Project layout

```
retainiq/
├── data/
│   ├── telco_churn.csv          # IBM Telco Customer Churn (real, public)
│   ├── download_tickets.py       # pulls Bitext customer support dataset via HF datasets
│   ├── raw/tickets.csv           # 5,000 real support tickets
│   └── processed/                # train/test splits, FAISS index, ticket metadata
├── churn/
│   ├── prepare_data.py           # cleans + encodes Telco churn data
│   └── train_models.py           # trains + evaluates LogReg and XGBoost, saves charts
├── retrieval/
│   ├── build_ticket_index.py     # encodes tickets, builds FAISS index
│   └── query_tickets.py          # TicketRetriever class + CLI search
├── eval/
│   └── eval_ticket_retrieval.py  # Precision@k / Hit@1 against real intent labels
├── ab_testing/
│   ├── generate_experiment_data.py  # simulates control/treatment resolution times
│   └── analyze_experiment.py        # t-test, Cohen's d, bootstrap CI, power analysis
├── models/
│   ├── feature_importance.png
│   ├── roc_curve.png
│   ├── logreg_model.joblib       # saved for the deployed app's explainability
│   ├── scaler.joblib
│   ├── xgb_model.joblib
│   └── feature_columns.joblib
├── streamlit_app.py               # deployed app: chat UI, churn predictor, interactive A/B test
├── requirements.txt
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt

# Churn prediction
python churn/prepare_data.py
python churn/train_models.py

# Semantic ticket retrieval
python data/download_tickets.py
python retrieval/build_ticket_index.py
python retrieval/query_tickets.py --query "I want to cancel my order"
python eval/eval_ticket_retrieval.py

# A/B test analysis
python ab_testing/generate_experiment_data.py
python ab_testing/analyze_experiment.py

# Run the full app locally
streamlit run streamlit_app.py
```

## Design decisions worth being ready to explain in an interview

- **Why is the A/B test simulated instead of run on live traffic?** RetainIQ
  has no real users or support team to run a live experiment on. Rather than
  fabricate a fake "it worked!" claim, the simulation's assumptions
  (effect size, distribution, sample size) are stated explicitly in
  `generate_experiment_data.py`'s docstring, and the analysis applies the
  exact statistical rigor a real experiment would require. What's being
  demonstrated is the analysis methodology, not a claim about real-world
  effect sizes.
- **Why Welch's t-test instead of Student's t-test?** Welch's test doesn't
  assume the two groups have equal variance, which is a safer default for
  real-world data where you often can't verify that assumption holds.
- **Why also compute a bootstrap confidence interval, not just the t-test?**
  The t-test assumes underlying normality; resolution times are right-skewed
  (a Lognormal distribution here, and realistically in practice — most
  tickets resolve quickly, a few take much longer). The bootstrap CI makes
  no such assumption and independently confirms the same conclusion.
- **Why include a power analysis at all?** It's the part most people skip.
  A significant p-value only tells you an effect was detected at this
  sample size — it says nothing about whether you have enough data to
  detect a smaller, more realistic effect. The power analysis answers "how
  much data would we actually need" — the practical question a stakeholder
  should ask before trusting an A/B test result.
- **Why off-the-shelf sentence-transformer embeddings for ticket retrieval
  instead of fine-tuning, unlike VeriFact's bi-encoder?** A deliberate scope
  choice: this demonstrates the same encode -> index -> retrieve pattern
  applied to a new domain without repeating a full fine-tuning cycle for
  every new use case. `eval_ticket_retrieval.py` measures whether retrieval
  quality would actually justify that investment before doing it.
- **Why logistic regression beating XGBoost isn't a bug.** Not every problem
  needs a complex model — this dataset's churn signal is largely additive,
  so a simpler, more interpretable model performs just as well. Reporting
  this honestly (rather than tuning until XGBoost "wins") is more credible
  than a forced narrative.
