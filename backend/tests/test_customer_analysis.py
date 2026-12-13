"""RFM, cohort and funnel results on a log small enough to work out by hand."""

import pandas as pd
import pytest

from app.ml.cohort_analysis import CohortAnalysisEngine
from app.ml.funnel_analysis import FunnelAnalysisEngine
from app.ml.rfm_analysis import RFMAnalysisEngine


@pytest.fixture
def orders():
    return pd.DataFrame(
        [
            ("ana", "2025-01-05", 100.0),
            ("ana", "2025-02-10", 50.0),
            ("ana", "2025-03-30", 70.0),
            ("ben", "2025-01-20", 30.0),
            ("ben", "2025-02-02", 20.0),
            ("cam", "2025-01-25", 10.0),
            ("dee", "2025-02-14", 40.0),
            ("dee", "2025-03-01", 60.0),
        ],
        columns=["customer_id", "order_date", "amount"],
    )


@pytest.fixture
def events():
    reached = {"u1": 4, "u2": 3, "u3": 2, "u4": 2, "u5": 1}
    steps = ["view", "cart", "checkout", "purchase"]
    start = pd.Timestamp("2025-01-01")
    return pd.DataFrame(
        [
            (user, step, start + pd.Timedelta(hours=2 * i))
            for user, depth in reached.items()
            for i, step in enumerate(steps[:depth])
        ],
        columns=["user_id", "event", "at"],
    )


def test_rfm_measures_recency_frequency_and_spend(orders):
    result = RFMAnalysisEngine(verbose=False).analyze(
        orders,
        customer_id_col="customer_id",
        date_col="order_date",
        amount_col="amount",
        analysis_date=pd.Timestamp("2025-03-31"),
    )
    rfm = result.customer_rfm.set_index(result.customer_rfm.columns[0])

    assert result.n_customers == 4
    assert rfm.loc["ana", ["Recency", "Frequency", "Monetary"]].tolist() == [1, 3, 220.0]
    assert rfm.loc["cam", ["Recency", "Frequency", "Monetary"]].tolist() == [65, 1, 10.0]
    assert rfm.loc["ana", "RFM_Total"] > rfm.loc["cam", "RFM_Total"]


def test_monthly_retention_by_cohort(orders):
    result = CohortAnalysisEngine(verbose=False).analyze(
        orders, customer_id_col="customer_id", date_col="order_date"
    )

    assert result.cohort_sizes == {"2025-01": 3, "2025-02": 1}
    january = result.cohort_matrix.loc["2025-01"]
    assert january.tolist() == [100.0, 66.67, 33.33]
    assert result.cohort_matrix.loc["2025-02", 1] == 100.0


def test_funnel_counts_only_users_who_completed_the_previous_step(events):
    skipped_ahead = pd.DataFrame(
        [("u6", "purchase", pd.Timestamp("2025-01-02"))], columns=events.columns
    )
    result = FunnelAnalysisEngine(verbose=False).analyze(
        pd.concat([events, skipped_ahead], ignore_index=True),
        steps=["view", "cart", "checkout", "purchase"],
        user_id_col="user_id",
        event_col="event",
        timestamp_col="at",
    )

    assert [s.count for s in result.steps] == [5, 4, 2, 1]
    assert result.overall_conversion == pytest.approx(0.2)
    assert result.biggest_drop_rate == pytest.approx(0.5)
    assert result.avg_time_between_steps["view → cart"] == pytest.approx(2.0)
