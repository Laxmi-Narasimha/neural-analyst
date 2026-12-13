# Demo

The demo uses three synthetic datasets from `backend/demo/generate_data.py`. It has its own
database and folders in `backend/demo_workspace/`, so it doesn't touch your data.

Run these from `backend` (on macOS and Linux the interpreter is `.venv/bin/python`):

```powershell
.\.venv\Scripts\python.exe -m demo serve    # load the data, start the API and the web app
.\.venv\Scripts\python.exe -m demo check    # ask every question below and verify the numbers
.\.venv\Scripts\python.exe -m demo reset    # delete the demo workspace
```

`check` recomputes each expected value with pandas and fails if the answer doesn't contain it.
Questions marked * need a language model. Use `--no-llm` to skip them, `--repeat 3` to look for
unstable answers, and `--url http://127.0.0.1:8000` to check a server that is already running.

Choose a dataset at the top of **New Analysis**, then ask:

### retail_orders (6,000 orders, 2024 to 2025)

| Question | Expect |
| --- | --- |
| How many orders are there? * | 6,000 |
| Total Sales by Region | West first, with 1,899,483.36 |
| Monthly Sales trend | A chart, the highest and lowest month, and the change on last year |
| Return rate by Category * | Rates with the counts behind them |
| Margin % by Category * | (Sales − Cost) / Sales, as a ratio of totals |
| Total Sales in the West region in 2025 * | The filters repeated in the answer |
| Why did sales drop in Q3 2025 compared with Q2 2025? * | Down 6.8%, concentrated in South, which fell 40% |

![Monthly sales with the highest and lowest month and a chart](images/trend.png)

### customer_churn (4,000 customers)

| Question | Expect |
| --- | --- |
| What is the churn rate by contract? * | About 30% on monthly contracts and 9% on two-year ones |
| Predict churned | ROC AUC of about 0.74. The cut-off is 0.24 instead of 0.5, which finds 61% of churners instead of 16% |

### churn_new_customers (1,000 customers, outcome unknown)

| Question | Expect |
| --- | --- |
| Score this file with my churn model | 1,000 predictions and a drift warning for `monthly_charges`: these customers joined after a price rise |
