"""Synthetic subscription churn modeling with a holdout and actionable segments."""
import argparse,csv,json,math,random
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score,average_precision_score,precision_score,recall_score,confusion_matrix

ROOT=Path(__file__).parent
FEATURES=["tenure_months","monthly_fee","support_tickets","late_payments","weekly_sessions"]

def generate(n=1500, seed=42):
    rng=random.Random(seed); out=[]
    for i in range(n):
        tenure=rng.randint(1,60); fee=rng.randint(20,130)
        tickets=rng.randrange(0,7); late=rng.randrange(0,4); sessions=rng.randrange(0,15)
        # Synthetic future label sampled independently conditional on observable prior features.
        logit=-1.8 - .045*tenure + .012*(fee-60) + .35*tickets + .5*late - .17*sessions
        p=1/(1+math.exp(-logit))
        out.append(dict(customer_id=f"C{i+1:04}",tenure_months=tenure,monthly_fee=fee,
                        support_tickets=tickets,late_payments=late,weekly_sessions=sessions,
                        churned=int(rng.random()<p)))
    return out

def train(rows):
    # One row per customer. Keep labels separate from predictors; fit scaler on train only.
    if len({r["customer_id"] for r in rows})!=len(rows): raise ValueError("duplicate customer")
    labels=[r["churned"] for r in rows]
    train_rows,test_rows=train_test_split(rows,test_size=.25,random_state=42,stratify=labels)
    x=lambda r: [[v[k] for k in FEATURES] for v in r]
    y=lambda r: [v["churned"] for v in r]
    model=Pipeline([("scale",StandardScaler()),("logistic",LogisticRegression(random_state=42,max_iter=1000))])
    model.fit(x(train_rows),y(train_rows))
    prob=model.predict_proba(x(test_rows))[:,1]
    pred=(prob>=.5).astype(int)
    result={"rows":len(rows),"train_rows":len(train_rows),"holdout_rows":len(test_rows),
            "holdout_churn_rate":sum(y(test_rows))/len(test_rows),
            "roc_auc":roc_auc_score(y(test_rows),prob),
            "average_precision":average_precision_score(y(test_rows),prob),
            "precision_at_0_5":precision_score(y(test_rows),pred,zero_division=0),
            "recall_at_0_5":recall_score(y(test_rows),pred,zero_division=0),
            "confusion_matrix":confusion_matrix(y(test_rows),pred,labels=[0,1]).tolist(),
            "standardized_coefficients":dict(zip(FEATURES,model.named_steps["logistic"].coef_[0].tolist()))}
    ranked=sorted([dict(customer_id=r["customer_id"],risk=float(p),actual=r["churned"]) for r,p in zip(test_rows,prob)],key=lambda r:-r["risk"])
    k=max(1,len(ranked)//5)
    result["top_quintile_customers"]=k
    result["top_quintile_churn_rate"]=sum(r["actual"] for r in ranked[:k])/k
    return result,ranked

def save_csv(path,rows):
    with open(path,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=ROOT/"output"); a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    rows=generate(); metrics,ranked=train(rows)
    save_csv(a.output/"synthetic_customers.csv",rows)
    save_csv(a.output/"holdout_risk_scores.csv",ranked)
    (a.output/"metrics.json").write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
