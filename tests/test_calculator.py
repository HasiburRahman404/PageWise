"""Unit tests: every calculator function is checked against the book's own numbers."""

import math

import pytest

from app import calculator as calc
from app.calculator import CalculationError


def test_house_price_book_example():
    """p16: 100 m², 20 years -> 40 + 210 − 30 = 220 thousand dollars."""
    assert calc.house_price(100, 20)["result"] == pytest.approx(220)


def test_house_price_mr_x_question():
    """Exercise 3.1 / Mr. X: 70 m², 5 years -> 179.5 thousand = $179,500, with the working shown."""
    out = calc.house_price(70, 5)
    assert out["result"] == pytest.approx(179.5)
    assert "40 + 2.1 × 70 − 1.5 × 5" in out["working"]
    assert "$179,500" in out["working"]
    assert "p16" in out["book_ref"]


def test_least_squares_line():
    """Figure 3.2.1: ŷ = 1.91x + 3.43, so x = 10 -> 22.53."""
    assert calc.least_squares_line(10)["result"] == pytest.approx(22.53)


def test_linear_prediction_matches_house_model():
    """Eq. 3.1.1 with the house weights gives the same 220."""
    out = calc.linear_prediction(40, [2.1, -1.5], [100, 20])
    assert out["result"] == pytest.approx(220)


def test_sigmoid():
    """Eq. 4.1.1: sigmoid(0) = 0.5 exactly; large scores go close to 1 and 0."""
    assert calc.sigmoid(0)["result"] == 0.5
    assert calc.sigmoid(10)["result"] > 0.9999
    assert calc.sigmoid(-10)["result"] < 0.0001


def test_softmax_book_example():
    """p22: scores 2.0, 1.0, 0.1 -> about 66%, 24%, 10%."""
    out = calc.softmax([2.0, 1.0, 0.1], labels=["cat", "dog", "rabbit"])
    assert out["result"] == pytest.approx([0.659, 0.2424, 0.0986], abs=1e-3)
    assert sum(out["result"]) == pytest.approx(1, abs=1e-3)
    assert "cat" in out["working"]


def test_odds_multiplier_credit_model():
    """p21: weight 0.4 -> odds × about 1.5; weight −0.7 -> about halves the odds."""
    assert calc.odds_multiplier(0.4)["result"] == pytest.approx(1.4918, abs=1e-3)
    assert calc.odds_multiplier(-0.7)["result"] == pytest.approx(0.4966, abs=1e-3)


def test_bayes_medical_test_book_example():
    """p11: 1% ill, 95% detected, 5% false alarms -> 95 / (95 + 495) ≈ 16%."""
    out = calc.bayes_test(0.01, 0.95, 0.05)
    assert out["result"] == pytest.approx(95 / 590, abs=1e-4)
    assert "95 / (95 + 495)" in out["working"]


def test_bayes_exercise_2_1():
    """Exercise 2.1: 10% ill -> 950 / (950 + 450) ≈ 67.9%. Percent input (10) also works."""
    assert calc.bayes_test(0.10, 0.95, 0.05)["result"] == pytest.approx(0.6786, abs=1e-4)
    assert calc.bayes_test(10, 95, 5)["result"] == pytest.approx(0.6786, abs=1e-4)


def test_confusion_metrics_fraud_book_example():
    """p26: 10 000 transactions, 100 fraud, 120 flagged, 80 true -> acc 99.4%, P 67%, R 80%, F1 ≈ 73%."""
    out = calc.confusion_metrics(tp=80, fp=40, fn=20, tn=9860)["result"]
    assert out["accuracy"] == pytest.approx(0.994)
    assert out["precision"] == pytest.approx(0.6667, abs=1e-4)
    assert out["recall"] == pytest.approx(0.8)
    assert out["f1"] == pytest.approx(0.7273, abs=1e-4)


def test_confusion_metrics_exercise_5_1_without_tn():
    """Exercise 5.1: flags 300, 95 fraud, 100 frauds -> precision 95/300, recall 95/100."""
    out = calc.confusion_metrics(tp=95, fp=205, fn=5)
    assert out["result"]["precision"] == pytest.approx(0.3167, abs=1e-4)
    assert out["result"]["recall"] == pytest.approx(0.95)
    assert "accuracy" not in out["result"]          # TN unknown -> not invented


def test_alarm_metrics_exercise_5_1():
    """Exercise 5.1 in the question's own words: Python works out FP = 300 − 95 and FN = 100 − 95."""
    out = calc.alarm_metrics(flagged=300, true_alarms=95, actual_positives=100)
    assert out["result"]["precision"] == pytest.approx(95 / 300, abs=1e-4)
    assert out["result"]["recall"] == pytest.approx(0.95)
    assert "FP = 300 − 95 = 205" in out["working"]


def test_alarm_metrics_book_example_with_total():
    """p26 fraud example: 10 000 total, 120 flagged, 80 real, 100 frauds -> accuracy 99.4%."""
    out = calc.alarm_metrics(120, 80, 100, total=10000)["result"]
    assert out["accuracy"] == pytest.approx(0.994)
    assert out["f1"] == pytest.approx(0.7273, abs=1e-4)


def test_gradient_descent_step():
    """Eq. 2.3.1: 2.0 − 0.1 × 4 = 1.6."""
    out = calc.gradient_descent_step(2.0, 0.1, 4)
    assert out["result"] == pytest.approx(1.6)
    assert "2 − 0.1 × 4" in out["working"]


def test_regression_errors():
    """MSE, RMSE, MAE and R² on a small example."""
    y, p = [3, 5, 7], [2, 5, 9]
    assert calc.mse(y, p)["result"] == pytest.approx(5 / 3)
    assert calc.rmse(y, p)["result"] == pytest.approx(math.sqrt(5 / 3))
    assert calc.mae(y, p)["result"] == pytest.approx(1)
    assert calc.r2(y, p)["result"] == pytest.approx(1 - 5 / 8)


def test_knn_vote_book_example():
    """p30: 4 repaid, 1 defaulted -> repaid, 80%."""
    out = calc.knn_vote(["repaid", "repaid", "defaulted", "repaid", "repaid"])
    assert out["result"] == {"label": "repaid", "fraction": 0.8}


def test_mlp_param_count_figure_8_1_1():
    """Figure 8.1.1: 3 -> 4 -> 4 -> 2 has 46 parameters including biases."""
    out = calc.mlp_param_count([3, 4, 4, 2])
    assert out["result"] == 46
    assert "16 + 20 + 10 = 46" in out["working"]


def test_entropy_and_gini():
    """p33-34: a 50/50 group has entropy 1 bit; a pure group has 0. Gini of 50/50 is 0.5."""
    assert calc.entropy(0.5)["result"] == pytest.approx(1.0)
    assert calc.entropy([1.0, 0.0])["result"] == pytest.approx(0.0)
    assert calc.gini(0.5)["result"] == pytest.approx(0.5)


def test_safe_eval_allows_maths():
    """Plain maths works, also with the book's symbols."""
    assert calc.safe_eval("40 + 2.1*70 - 1.5*5")["result"] == pytest.approx(179.5)
    assert calc.safe_eval("40 + 2.1 × 70 − 1.5 × 5")["result"] == pytest.approx(179.5)
    assert calc.safe_eval("exp(0.4)")["result"] == pytest.approx(1.4918, abs=1e-4)
    assert calc.safe_eval("2^10")["result"] == 1024


@pytest.mark.parametrize("bad", [
    "__import__('os').system('dir')", "open('x')", "a + 1", "[1, 2]", "2 ** 1000", "1 / 0", "",
])
def test_safe_eval_refuses_unsafe_input(bad):
    """Code, unknown names, huge powers and division by zero are refused."""
    with pytest.raises(CalculationError):
        calc.safe_eval(bad)


def test_run_calculation_registry():
    """The LLM calls functions by name with keyword arguments."""
    out = calc.run_calculation("house_price", {"area": 70, "age": 5})
    assert out["result"] == pytest.approx(179.5)


@pytest.mark.parametrize("function, args", [
    ("delete_files", {}),                            # not in the registry
    ("house_price", {"area": 70}),                   # missing argument
    ("house_price", {"area": "big", "age": 5}),      # not a number
    ("bayes_test", {"prevalence": 2, "sensitivity": 0.9, "false_positive_rate": 0.1}),  # 2% is OK ...
    ("bayes_test", {"prevalence": 150, "sensitivity": 0.9, "false_positive_rate": 0.1}),  # ... 150% is not
    ("mlp_param_count", {"layers": [3]}),            # needs 2+ layers
    ("house_price", "70, 5"),                        # args must be an object
])
def test_run_calculation_rejects_bad_calls(function, args):
    """Bad function names or arguments raise CalculationError (the pipeline then refuses safely)."""
    if function == "bayes_test" and args["prevalence"] == 2:
        assert calc.run_calculation(function, args)["result"] > 0   # 2 means 2%, valid
        return
    with pytest.raises(CalculationError):
        calc.run_calculation(function, args)


def test_describe_functions_lists_everything():
    """The prompt text names every registry function."""
    text = calc.describe_functions()
    assert all(name in text for name in calc.REGISTRY)
