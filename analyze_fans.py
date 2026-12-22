import sqlite3
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Open/creates the SQL DB and then loads the mock accounts
con = sqlite3.connect("fans.db")
pd.read_csv("accounts.csv").to_sql("accounts", con, if_exists="replace", index=False)

# SQL statement to classify/segment each holder into buckets
df = pd.read_sql("""
SELECT *, CASE
  WHEN attendance_rate >= 0.75 AND tenure_years >= 5 THEN 'Loyal regulars'
  WHEN resale_rate >= 0.20 THEN 'Frequent resellers'
  WHEN tenure_years <= 2 THEN 'New members'
  ELSE 'Casual holders' END AS segment
FROM accounts
""", con)

# Each account scored in the model below will produce an output ('renewal_prob') that takes into consideration all metrics associated
# to the ticket holder from the mock data.
# 1. scales the inputs then applies a logistic regression
# 2. splits the data into 5 buckets and predicts each using the other 4
# 3. calculates the models AUC -> Standard distinction (0.5 would be considered guessing and 1 being perfect separation)
# 4. model will then train and compare the  renewal probability with each holder's attributes to derive which ones made the most impact 
#    on renewal -> negative value is less of an impact and a positive value is more of an impact
holder_attributes = ["tenure_years", "seats", "price_per_seat", "attendance_rate",
            "resale_rate", "email_open_rate", "service_issues", "got_offer"]

X, renewal_prob = df[holder_attributes], df["renewed"]
model = make_pipeline(StandardScaler(), LogisticRegression())
df["renewal_prob"] = cross_val_predict(model, X, renewal_prob, cv=5, method="predict_proba")[:, 1]
print("Model Accuracy (AUC):", round(roc_auc_score(renewal_prob, df["renewal_prob"]), 3))
model.fit(X, renewal_prob)

print("\nAttributes that drove Renewal:")
print(pd.Series(model[-1].coef_[0], index=holder_attributes).sort_values().to_string())

# ** Possible Revenue Impact **
# 1. The revenue from each home game seat for each account
# 2. Revenue accounting for the chance the holder does not renew
# 3. Flags any accounts that are below a 70% chance of not renewing which we will considering a risk
# 4. Accounts that hold a more premium seat
# 5. Gives the sales Rep of an idea on what action to take for those who are at risk of not renewing
#       2 instances 
#           1. Below 70% probability and hold a premium seat -> Personal Call
#           2. Below 70% probability and hold a lower revenue seat -> targeted email

df["revenue"] = df["seats"] * df["price_per_seat"] * 41
df["revenue_at_risk"] = (1 - df["renewal_prob"]) * df["revenue"]
at_risk = df["renewal_prob"] < 0.70
high_value = df["revenue"] >= df["revenue"].median()
df["action"] = np.select([at_risk & high_value, at_risk],
                         ["Personal call", "Targeted email"], "Standard renewal")

#compares if the holder received an incentive to renew
print("\nRenewal rate by offer (0 = no, 1 = yes):")
print(df.groupby("got_offer")["renewed"].mean().to_string())

#compares renewal by rep
print("\nRenewal rate by sales rep:")
print(df.groupby("sales_rep")["renewed"].mean().to_string())

df.to_csv("fan_scores.csv", index=False)