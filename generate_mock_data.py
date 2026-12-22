import numpy as np
import pandas as pd


rng = np.random.default_rng(3)
n = 3000


df = pd.DataFrame({
    #PRIMARY KEY -> unique identifer for each account from 1 to 3000
    "account_id": np.arange(1, n + 1),
    #number of years holder has retained a ticket from 1 to 15
    "tenure_years": rng.integers(1, 16, n),
    #seats per account with a distribution on likelihood (estimation) -> Ranked as 2 -> 4 -> 1 -> 3
    "seats": rng.choice([1, 2, 3, 4], n, p=[.15, .55, .10, .20]),
    #price per seat - incorporating 3 tiers/quality of seats
    "price_per_seat": rng.choice([50, 100, 200], n, p=[.45, .40, .15]),
    #percentage of games the holder attends
    "attendance_rate": rng.beta(5, 2, n).round(2),
    #percentage of emails sent from the organization that the holder opens
    "email_open_rate": rng.beta(2, 4, n).round(2),
    #Binary denomiation if the client report an issue with service
    "service_issues": rng.poisson(0.5, n),
    #the random sales rep associated to this holder
    "sales_rep": rng.choice(["Rep A", "Rep B", "Rep C", "Rep D"], n),
    #Binary denomination if the holder got offered renewal
    "got_offer": rng.integers(0, 2, n),
})

#percentage of games they resold - excludes their attendance rate for simplicity
df["resale_rate"] = ((1 - df["attendance_rate"]) * rng.random(n)).round(2)


#  'score' will be the defined metric to determine how likely they are for renewal calculated based on the below constraints.


score = (-1.5 #set offset
         + 3 * df["attendance_rate"] # increased for attendance rate
         + .15 * df["tenure_years"] # increased if they are a tenured holder
         - 1.5 * df["resale_rate"]  # decreased for reselling
         + 1.5 * df["email_open_rate"] # increased if communication is acknowledged
         - .5 * df["service_issues"] # decreased if they had problems with their experience
         + .35 * df["got_offer"]) # increased if they were offered renewal

#Turns the above score into a percentage probability
df["renewed"] = (rng.random(n) < 1 / (1 + np.exp(-score))).astype(int)

df.to_csv("accounts.csv", index=False)