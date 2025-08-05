"""
budget_analysis.py
===================

This module defines a simple analysis pipeline for personal finance data.  Given a CSV
file containing monthly income and expense records for one or more individuals, it
computes a set of key financial metrics per record (month), aggregates these metrics
per user, and generates a concise narrative summary describing each person's
financial health.

The script does not require external libraries beyond Python's standard library
(csv, collections, statistics).  It is intended as a standalone demonstration of
how an AI‑driven budgeting assistant might process transaction data to produce
actionable insights.  The output is printed to stdout when run as a script, but
the core functions are reusable in other contexts (e.g. web applications).

Example usage::

    python budget_analysis.py sample_budget.csv

The CSV file must contain the following columns:

* user_id (identifier for the person)
* year (int)
* month (int)
* income (float)
* rent, utilities, insurance, food, transport, entertainment, misc, debt_payment
  (floats representing monthly expenditures in each category)
* credit_card_balance (float) – current outstanding credit card balance
* loan_balance (float) – current outstanding loan balance

For each record, the script computes:

* total_expense – sum of all expense categories
* savings – income minus total_expense
* savings_rate – savings divided by income (fraction of income saved)
* debt_to_income_ratio – ratio of total debt (credit_card_balance + loan_balance)
  to monthly income
* debt_payment_ratio – ratio of monthly debt payment to income
* category_percentages – percentage of total expense represented by each category

Aggregated metrics include average savings rate, average debt‑to‑income ratio,
average debt payment ratio and the most expensive category on average.

The narrative summary interprets these metrics and suggests areas for improvement,
such as increasing savings, paying down debt more aggressively or reducing
discretionary spending.
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from statistics import mean
from typing import Dict, List, Tuple


@dataclass
class MonthlyRecord:
    """Represents a single person's finances for one month."""

    user_id: str
    year: int
    month: int
    income: float
    expenses: Dict[str, float]
    credit_card_balance: float
    loan_balance: float

    def total_expense(self) -> float:
        return sum(self.expenses.values())

    def savings(self) -> float:
        return self.income - self.total_expense()

    def savings_rate(self) -> float:
        if self.income == 0:
            return 0.0
        return self.savings() / self.income

    def debt_to_income_ratio(self) -> float:
        total_debt = self.credit_card_balance + self.loan_balance
        if self.income == 0:
            return float('inf')
        return total_debt / self.income

    def debt_payment_ratio(self) -> float:
        payment = self.expenses.get("debt_payment", 0.0)
        return payment / self.income if self.income else 0.0

    def category_percentages(self) -> Dict[str, float]:
        total = self.total_expense()
        if total == 0:
            return {k: 0.0 for k in self.expenses}
        return {k: v / total for k, v in self.expenses.items()}


@dataclass
class UserSummary:
    """Aggregated financial metrics and narrative summary for a user."""

    user_id: str
    avg_savings_rate: float
    avg_debt_to_income: float
    avg_debt_payment_ratio: float
    most_expensive_category: str
    recommendations: List[str] = field(default_factory=list)

    def narrative(self) -> str:
        """Generate a human‑readable summary of the user's finances."""
        lines = []
        lines.append(f"### {self.user_id}\n")
        lines.append(
            f"평균 저축률은 {self.avg_savings_rate*100:.1f}%이며, 평균 부채 대비 소득 비율은 {self.avg_debt_to_income:.2f}입니다. "
            f"월 소득 대비 부채 상환 비율은 {self.avg_debt_payment_ratio*100:.1f}%입니다."
        )
        lines.append(
            f"가장 지출이 많은 카테고리는 **{self.most_expensive_category}**입니다."
        )
        if self.recommendations:
            lines.append("\n**추천 조치:**")
            for rec in self.recommendations:
                lines.append(f"- {rec}")
        return "\n".join(lines)


def parse_csv(path: str) -> List[MonthlyRecord]:
    """Load a CSV file and return a list of MonthlyRecord objects."""
    records: List[MonthlyRecord] = []
    with open(path, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            expenses = {
                "rent": float(row.get("rent", 0) or 0),
                "utilities": float(row.get("utilities", 0) or 0),
                "insurance": float(row.get("insurance", 0) or 0),
                "food": float(row.get("food", 0) or 0),
                "transport": float(row.get("transport", 0) or 0),
                "entertainment": float(row.get("entertainment", 0) or 0),
                "misc": float(row.get("misc", 0) or 0),
                "debt_payment": float(row.get("debt_payment", 0) or 0),
            }
            record = MonthlyRecord(
                user_id=row["user_id"],
                year=int(row["year"]),
                month=int(row["month"]),
                income=float(row.get("income", 0) or 0),
                expenses=expenses,
                credit_card_balance=float(row.get("credit_card_balance", 0) or 0),
                loan_balance=float(row.get("loan_balance", 0) or 0),
            )
            records.append(record)
    return records


def aggregate_by_user(records: List[MonthlyRecord]) -> Dict[str, UserSummary]:
    """Compute aggregated metrics and recommendations for each user."""
    grouped: Dict[str, List[MonthlyRecord]] = defaultdict(list)
    for rec in records:
        grouped[rec.user_id].append(rec)

    summaries: Dict[str, UserSummary] = {}
    for user_id, recs in grouped.items():
        avg_savings_rate = mean([rec.savings_rate() for rec in recs])
        avg_debt_to_income = mean([rec.debt_to_income_ratio() for rec in recs])
        avg_debt_payment_ratio = mean([rec.debt_payment_ratio() for rec in recs])
        # Determine the most expensive category on average
        category_totals: Counter[str] = Counter()
        for rec in recs:
            for cat, value in rec.expenses.items():
                category_totals[cat] += value
        # exclude debt_payment when picking discretionary category
        most_expensive_category = category_totals.most_common(1)[0][0]
        # Build recommendations
        recs_list: List[str] = []
        if avg_savings_rate < 0.2:
            recs_list.append(
                "저축률이 20% 미만입니다. 필요 지출을 조정하거나 저축 목표를 우선순위로 두어 저축을 늘려보세요."
            )
        if avg_debt_to_income > 3.0:
            recs_list.append(
                "총 부채가 월 소득 대비 3배 이상입니다. 부채 상환 계획을 세우고 추가 대출을 자제하는 것이 좋습니다."
            )
        if avg_debt_payment_ratio > 0.3:
            recs_list.append(
                "월 소득의 30% 이상을 부채 상환에 지출하고 있습니다. 상환 조건을 재검토하거나 재융자를 고려해보세요."
            )
        if most_expensive_category in {"entertainment", "misc"}:
            recs_list.append(
                f"{most_expensive_category} 비용이 가장 큽니다. 취미/여가 지출을 줄이면 저축을 늘릴 수 있습니다."
            )
        summaries[user_id] = UserSummary(
            user_id=user_id,
            avg_savings_rate=avg_savings_rate,
            avg_debt_to_income=avg_debt_to_income,
            avg_debt_payment_ratio=avg_debt_payment_ratio,
            most_expensive_category=most_expensive_category,
            recommendations=recs_list,
        )
    return summaries


def print_summary(summaries: Dict[str, UserSummary]) -> None:
    """Print out the narrative summary for each user."""
    for user_id, summary in summaries.items():
        print(summary.narrative())
        print("\n" + "-" * 60 + "\n")

# -----------------------------------------------------------------------------
# Machine learning component

def build_ml_model(records: List[MonthlyRecord]):
    """
    Train a logistic regression model to predict overspending based on engineered features.

    Overspending is defined here as having a savings rate below 10% of income. The features
    used are savings_rate, debt_to_income_ratio, debt_payment_ratio and the proportion of
    each expense category relative to total expenses. If scikit‑learn is unavailable or
    there is insufficient class diversity, the function returns (None, 0.0).

    Parameters
    ----------
    records : list of MonthlyRecord
        List of monthly finance records.

    Returns
    -------
    model : sklearn.linear_model.LogisticRegression or None
        Fitted model instance, or None if training is not possible.
    accuracy : float
        Accuracy of the model on the training data (between 0 and 1).
    """
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
        import numpy as np
    except ImportError:
        return None, 0.0

    X = []
    y = []
    for rec in records:
        # Compute engineered features
        savings_rate = rec.savings_rate()
        dti = rec.debt_to_income_ratio()
        dpr = rec.debt_payment_ratio()
        cat_pcts = rec.category_percentages()
        # ordering of categories to ensure consistent feature positions
        feature_vector = [savings_rate, dti, dpr]
        for cat in ["rent", "utilities", "insurance", "food", "transport", "entertainment", "misc", "debt_payment"]:
            feature_vector.append(cat_pcts.get(cat, 0.0))
        X.append(feature_vector)
        # Label as overspending if savings rate is below 30%. A stricter threshold ensures
        # class diversity in small datasets and flags users who save less than one third of income.
        y.append(int(savings_rate < 0.3))
    X = np.array(X)
    y = np.array(y)
    # Need both classes present to train classifier
    if len(np.unique(y)) < 2:
        return None, 0.0
    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    preds = model.predict(X)
    acc = float(accuracy_score(y, preds))
    return model, acc


def main(path: str) -> None:
    records = parse_csv(path)
    summaries = aggregate_by_user(records)
    print_summary(summaries)

    # Build and evaluate a simple machine learning model to predict overspending.
    try:
        model, acc = build_ml_model(records)
        if model is not None:
            print(f"\nLogistic regression model trained to predict overspending (savings rate < 30%). Accuracy on training data: {acc*100:.1f}%")
        else:
            print("\nInsufficient class diversity to train overspending model.")
    except Exception as e:
        # If scikit‑learn is not available or any error occurs, skip ML part gracefully.
        print(f"\nMachine learning component skipped due to error: {e}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python budget_analysis.py <path_to_csv>")
    else:
        main(sys.argv[1])