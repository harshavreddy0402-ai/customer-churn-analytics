# Customer churn and retention analytics

## Retention capacity

Open [Retention capacity](http://127.0.0.1:8767/?page=analysis) after starting the portal below.
Compare outreach budgets on holdout scores. Captured churn is historical coverage, not proof of prevented churn. Budgets round down to whole customers, with a minimum of one for nonempty samples. The chart summarizes the snapshot; filters narrow the table and CSV export.
Run `python3 -m unittest test_decisions test_key_audit` for regression checks.

## Investigate record quality

Install the dependencies in `requirements.txt` first. Run `python3 portal.py` and open [Key audit](http://127.0.0.1:8767/?page=audit).
The audit checks **customer_id** in the customers snapshot, not the entire upstream history.
Open **Replay lab** to compare a retry, a conflicting update and an incomplete key without changing source data.
Run `python3 -m unittest test_key_audit` to verify the rules.

```mermaid
flowchart LR
    A[customers snapshot] --> B{Complete key?}
    B -->|No| C[Missing key]
    B -->|Yes| D{Seen before?}
    D -->|No| E[Keep reference]
    D -->|Yes| F[Compare fields]
    F --> G[Replay or conflict]
```

## Interactive analytics application

Launch the full multi-page workspace with `python3 portal.py`, then open http://127.0.0.1:8767. Install `requirements.txt` first. See [PORTAL.md](PORTAL.md) for setup, data sources, and controls.

Independent AI-assisted portfolio project for a fictional subscription business. Synthetic customer features represent observations before a future churn event; the goal is to identify retention outreach candidates and quantify model discrimination.

```mermaid
flowchart LR
 A[Synthetic customer snapshot] --> B[Stratified train/holdout]
 B --> C[Train-only standardization and logistic model]
 C --> D[Untouched holdout probabilities]
 D --> E[Evaluation]
 D --> F[Ranked outreach candidates]
```
## Run
```bash
python -m pip install -r requirements.txt
python churn.py
python -m unittest -v
```
Outputs include the generated synthetic dataset, holdout-only risk scores and JSON metrics (ROC AUC, average precision, confusion matrix, precision, recall and top-quintile churn rate). Model coefficients are standardized log-odds associations, not causal effects.

No customer data or employer information is used. The feature/label relationship is deliberately simulated, so model performance is not evidence of real-world accuracy. A fixed 0.5 threshold is used for descriptive classification; real retention interventions require cost/benefit threshold selection on a separate validation set, calibration, time-based validation, fairness/privacy checks, and randomized experiments. The top quintile is ranked for a hypothetical budget, not a recommendation to contact real customers.

## Verified local example
With 1,500 generated customers (1,125 train; 375 independent holdout), ROC AUC was 0.877 and average precision was 0.530. The baseline holdout churn rate was 14.9%; the top-ranked 20% had a 46.7% churn rate. At threshold 0.5, recall was only 12.5%, highlighting why a threshold or budget policy must be evaluated rather than assuming accuracy implies utility. See sample_metrics.json. The results are synthetic and should not be interpreted as real-business impact.
