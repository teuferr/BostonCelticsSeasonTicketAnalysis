# BostonCelticsSeasonTicketAnalysis
Season ticket renewal analysis on mock account data for current holders, using Python, SQL and Tableau

GOAL: Define which type of season ticket holders are more probable to not renew and how the sales rep should act
      on segmented accounts flagged for non-renewal.
      

 **To note, these results are to demonstrate the workflow as various accounts attributes used fixed 
   parameters for weights, ticket prices, etc and do not reflect real fan behavior**


![Dashboard](dashboard.png)

## Tools
Python (pandas, scikit-learn), SQL (SQLite), Tableau

## Method
1. Generated 3,000 mock accounts
2. Segmented fans with SQL into 4 buckets
     - Loyal Regulars -> Long term ticket holders that attendance > 75% of games
     - New Members -> 2 years or less of account opening 
     - Resellers -> Resells at least 20% of the games
     - Casual Holders -> All others
4. Predicted renewal with logistic regression -> (cross-validated AUC 0.755)
5. Assigned outreach to accounts under 70% renewal probability

## Results
- Accuracy/AUC 0.755
- Frequent resellers renewed least often (about 77%) and had the most
  expected revenue at risk (about $1.7M of $3.9M)
- 208 accounts flagged for the sales rep to give a personal call and 109 for a targeted email

## How to run
    pip install -r requirements.txt
    python3 generate_mock_data.py
    python3 analyze_fans.py

## Next steps
Develop a more dynamic Tableau dash that promotes a user experience where a sales rep can pinpoint which accounts specifically under their coverage
that they should target first rather than a hollistic view on the next years forecast.