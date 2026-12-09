"""Safe maths for the chatbot. The LLM never does arithmetic: it picks a function here.

Every function returns {"result": ..., "working": "...", "book_ref": "..."}.
- result  : the number(s)
- working : the steps, written out so the user can check them
- book_ref: where the formula or model is in the book (PDF page)

If no book function fits, the LLM can send a plain expression to safe_eval()
(numbers, + - * / ** and exp, log, sqrt only; no eval()).
"""

import ast
import math
import operator

# Book models (all from the book text, PDF pages checked)
HOUSE_INTERCEPT, HOUSE_AREA_WEIGHT, HOUSE_AGE_WEIGHT = 40.0, 2.1, -1.5   # p16, thousand $
LINE_SLOPE, LINE_INTERCEPT = 1.91, 3.43                                  # p16, Figure 3.2.1
MAX_LIST_LENGTH = 1000
MAX_EXPRESSION_CHARS = 200


class CalculationError(Exception):
    """Raised when a calculation cannot be done safely (wrong function, bad numbers ...)."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def fmt(x: float, digits: int = 4) -> str:
    """Short number text: 179.5, 0.6786, 9,695 (no long float tails)."""
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e15:
        x = int(x)
    if isinstance(x, int):
        return f"{x:,}"
    return f"{x:,.{digits}g}"


def pct(x: float) -> str:
    """Fraction -> percent text with one decimal: 0.6786 -> '67.9%'."""
    return f"{x * 100:.1f}%"


def number(value, name: str) -> float:
    """Check that a value is a real, finite number (not text, not True/False)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        try:
            value = float(str(value).replace(",", "").strip())
        except ValueError:
            raise CalculationError(f"'{name}' must be a number, got {value!r}")
    value = float(value)
    if not math.isfinite(value):
        raise CalculationError(f"'{name}' must be a finite number")
    return value


def number_list(values, name: str) -> list[float]:
    """Check a list of numbers."""
    if not isinstance(values, (list, tuple)) or not values:
        raise CalculationError(f"'{name}' must be a non-empty list of numbers")
    if len(values) > MAX_LIST_LENGTH:
        raise CalculationError(f"'{name}' is too long")
    return [number(v, name) for v in values]


def fraction(value, name: str) -> float:
    """A probability. Accepts 0.1 or 10 (= 10%). Must end up between 0 and 1."""
    x = number(value, name)
    if 1 < x <= 100:
        x = x / 100  # the user wrote a percent
    if not 0 <= x <= 1:
        raise CalculationError(f"'{name}' must be between 0 and 1 (or 0-100%)")
    return x


def result(value, working: str, book_ref: str) -> dict:
    """Package a calculation result."""
    return {"result": value, "working": working, "book_ref": book_ref}


# ---------------------------------------------------------------------------
# Book formulas and models
# ---------------------------------------------------------------------------

def house_price(area: float, age: float) -> dict:
    """Book house-price model (thousand $): 40 + 2.1 × area − 1.5 × age."""
    area, age = number(area, "area"), number(age, "age")
    area_part, age_part = HOUSE_AREA_WEIGHT * area, HOUSE_AGE_WEIGHT * age
    price = HOUSE_INTERCEPT + area_part + age_part
    working = (f"40 + 2.1 × {fmt(area)} − 1.5 × {fmt(age)} = 40 + {fmt(area_part)} − {fmt(-age_part)} "
               f"= {fmt(price)} thousand dollars → ${price * 1000:,.0f}")
    return result(round(price, 4), working, "PDF p16, Worked Example: Reading a fitted model (Section 3.2)")


def least_squares_line(x: float) -> dict:
    """Fitted line from Figure 3.2.1: ŷ = 1.91x + 3.43."""
    x = number(x, "x")
    y = LINE_SLOPE * x + LINE_INTERCEPT
    return result(round(y, 4), f"ŷ = 1.91 × {fmt(x)} + 3.43 = {fmt(y)}", "PDF p16, Figure 3.2.1")


def linear_prediction(intercept: float, weights: list, features: list) -> dict:
    """Linear model (Eq. 3.1.1, many features): intercept + sum of weight × feature."""
    b = number(intercept, "intercept")
    w, x = number_list(weights, "weights"), number_list(features, "features")
    if len(w) != len(x):
        raise CalculationError("weights and features must have the same length")
    terms = [wi * xi for wi, xi in zip(w, x)]
    y = b + sum(terms)
    shown = " + ".join(f"{fmt(wi)} × {fmt(xi)}" for wi, xi in zip(w, x))
    return result(round(y, 6), f"{fmt(b)} + {shown} = {fmt(y)}", "PDF p15, Equation (3.1.1)")


def sigmoid(z: float) -> dict:
    """Sigmoid (Eq. 4.1.1): 1 / (1 + e^(−z))."""
    z = number(z, "z")
    s = 1.0 / (1.0 + math.exp(-z)) if z >= -700 else 0.0
    working = f"sigmoid({fmt(z)}) = 1 / (1 + e^(−{fmt(z)})) = 1 / (1 + {fmt(math.exp(-z))}) = {fmt(s)}"
    return result(round(s, 6), working, "PDF p20, Equation (4.1.1)")


def softmax(scores: list, labels: list | None = None) -> dict:
    """Softmax: e^score / sum of e^scores, for each class."""
    s = number_list(scores, "scores")
    if max(abs(v) for v in s) > 700:
        raise CalculationError("scores are too large for e^score")
    exps = [math.exp(v) for v in s]
    total = sum(exps)
    probs = [e / total for e in exps]
    names = labels if labels and len(labels) == len(s) else [f"class {i + 1}" for i in range(len(s))]
    exp_text = ", ".join(f"e^{fmt(v)} = {fmt(e)}" for v, e in zip(s, exps))
    prob_text = ", ".join(f"{n}: {fmt(e)} / {fmt(total)} = {pct(p)}" for n, e, p in zip(names, exps, probs))
    working = f"{exp_text}; sum = {fmt(total)}; {prob_text}"
    return result([round(p, 4) for p in probs], working,
                  "PDF p21-22, Softmax function + Worked Example: From scores to probabilities (Section 4.3)")


def odds_multiplier(weight: float) -> dict:
    """Logistic regression: +1 unit of a feature multiplies the odds by e^weight."""
    w = number(weight, "weight")
    m = math.exp(w)
    working = f"odds multiplier = e^{fmt(w)} = {fmt(m, 3)} (each extra unit multiplies the odds by this)"
    return result(round(m, 4), working, "PDF p20-21, Odds and log-odds + Worked Example: Interpreting a credit model")


def bayes_test(prevalence, sensitivity, false_positive_rate, population: float = 10000) -> dict:
    """Medical-test example (Bayes' theorem): what share of positive results are true cases?"""
    prev = fraction(prevalence, "prevalence")
    sens = fraction(sensitivity, "sensitivity")
    fpr = fraction(false_positive_rate, "false_positive_rate")
    n = number(population, "population")
    if n <= 0:
        raise CalculationError("population must be positive")
    ill = n * prev
    true_pos = ill * sens
    healthy = n - ill
    false_pos = healthy * fpr
    positives = true_pos + false_pos
    if positives == 0:
        raise CalculationError("no positive results, so the share is undefined")
    share = true_pos / positives
    working = (f"Out of {fmt(n)} people: {fmt(ill)} ill ({pct(prev)}), {fmt(true_pos)} of them test positive "
               f"({pct(sens)}); {fmt(healthy)} healthy, {fmt(false_pos)} of them test positive ({pct(fpr)}). "
               f"True cases among positives = {fmt(true_pos)} / ({fmt(true_pos)} + {fmt(false_pos)}) "
               f"= {fmt(true_pos)} / {fmt(positives)} = {fmt(share)} ≈ {pct(share)}")
    return result(round(share, 4), working,
                  "PDF p11, Equation (2.2.1) Bayes' theorem + Worked Example: A medical test")


def confusion_metrics(tp, fp, fn, tn=None) -> dict:
    """Accuracy, precision, recall, specificity, F1 from confusion-matrix counts (tn optional)."""
    tp, fp, fn = number(tp, "tp"), number(fp, "fp"), number(fn, "fn")
    tn = None if tn is None else number(tn, "tn")
    if min(tp, fp, fn, tn if tn is not None else 0) < 0:
        raise CalculationError("counts cannot be negative")
    out: dict = {}
    steps = []
    if tp + fp > 0:
        out["precision"] = tp / (tp + fp)
        steps.append(f"precision = TP / (TP + FP) = {fmt(tp)} / ({fmt(tp)} + {fmt(fp)}) = {pct(out['precision'])}")
    if tp + fn > 0:
        out["recall"] = tp / (tp + fn)
        steps.append(f"recall = TP / (TP + FN) = {fmt(tp)} / ({fmt(tp)} + {fmt(fn)}) = {pct(out['recall'])}")
    if out.get("precision") and out.get("recall"):
        p, r = out["precision"], out["recall"]
        out["f1"] = 2 * p * r / (p + r)
        steps.append(f"F1 = 2 × P × R / (P + R) = 2 × {fmt(p, 3)} × {fmt(r, 3)} / ({fmt(p, 3)} + {fmt(r, 3)}) "
                     f"= {pct(out['f1'])}")
    if tn is not None:
        total = tp + fp + fn + tn
        out["accuracy"] = (tp + tn) / total
        steps.append(f"accuracy = (TP + TN) / all = ({fmt(tp)} + {fmt(tn)}) / {fmt(total)} = {pct(out['accuracy'])}")
        if tn + fp > 0:
            out["specificity"] = tn / (tn + fp)
            steps.append(f"specificity = TN / (TN + FP) = {fmt(tn)} / ({fmt(tn)} + {fmt(fp)}) "
                         f"= {pct(out['specificity'])}")
    if not out:
        raise CalculationError("not enough counts to compute any measure")
    return result({k: round(v, 4) for k, v in out.items()}, "; ".join(steps),
                  "PDF p26, Table 5.3.2 + Worked Example: Why accuracy can mislead (Section 5.3)")


def alarm_metrics(flagged, true_alarms, actual_positives, total=None) -> dict:
    """Precision/recall when the question gives "flags N, M of them real, P positives in total".

    Python (not the LLM) works out FP, FN and TN, then calls confusion_metrics.
    """
    flagged, tp, positives = number(flagged, "flagged"), number(true_alarms, "true_alarms"), \
        number(actual_positives, "actual_positives")
    if not 0 <= tp <= min(flagged, positives):
        raise CalculationError("true_alarms must be between 0 and both flagged and actual_positives")
    fp, fn = flagged - tp, positives - tp
    tn = None
    counts = f"TP = {fmt(tp)}; FP = {fmt(flagged)} − {fmt(tp)} = {fmt(fp)}; FN = {fmt(positives)} − {fmt(tp)} = {fmt(fn)}"
    if total is not None:
        total = number(total, "total")
        tn = total - tp - fp - fn
        if tn < 0:
            raise CalculationError("total is smaller than the counts")
        counts += f"; TN = {fmt(total)} − {fmt(tp)} − {fmt(fp)} − {fmt(fn)} = {fmt(tn)}"
    inner = confusion_metrics(tp, fp, fn, tn)
    return result(inner["result"], f"{counts}; {inner['working']}", inner["book_ref"])


def gradient_descent_step(weight: float, learning_rate: float, gradient: float) -> dict:
    """Eq. 2.3.1: new weight = old weight − learning rate × gradient."""
    w, lr, g = number(weight, "weight"), number(learning_rate, "learning_rate"), number(gradient, "gradient")
    new_w = w - lr * g
    working = f"new weight = {fmt(w)} − {fmt(lr)} × {fmt(g)} = {fmt(w)} − {fmt(lr * g)} = {fmt(new_w)}"
    return result(round(new_w, 6), working, "PDF p13, Equation (2.3.1)")


def _pairs(y_true, y_pred) -> tuple[list[float], list[float]]:
    """Two lists of equal length."""
    t, p = number_list(y_true, "y_true"), number_list(y_pred, "y_pred")
    if len(t) != len(p):
        raise CalculationError("y_true and y_pred must have the same length")
    return t, p


def mse(y_true: list, y_pred: list) -> dict:
    """Mean squared error: average of squared residuals."""
    t, p = _pairs(y_true, y_pred)
    sq = [(a - b) ** 2 for a, b in zip(t, p)]
    value = sum(sq) / len(sq)
    working = f"residuals² = {', '.join(fmt(s) for s in sq)}; MSE = {fmt(sum(sq))} / {len(sq)} = {fmt(value)}"
    return result(round(value, 6), working, "PDF p15, Mean squared error (Section 3.2)")


def rmse(y_true: list, y_pred: list) -> dict:
    """Root mean squared error: square root of the MSE."""
    inner = mse(y_true, y_pred)
    value = math.sqrt(inner["result"])
    return result(round(value, 6), f"{inner['working']}; RMSE = √{fmt(inner['result'])} = {fmt(value)}",
                  "PDF p18, RMSE and MAE (Section 3.6)")


def mae(y_true: list, y_pred: list) -> dict:
    """Mean absolute error: average size of the residuals."""
    t, p = _pairs(y_true, y_pred)
    ab = [abs(a - b) for a, b in zip(t, p)]
    value = sum(ab) / len(ab)
    working = f"|residuals| = {', '.join(fmt(a) for a in ab)}; MAE = {fmt(sum(ab))} / {len(ab)} = {fmt(value)}"
    return result(round(value, 6), working, "PDF p18, RMSE and MAE (Section 3.6)")


def r2(y_true: list, y_pred: list) -> dict:
    """Coefficient of determination: 1 − (sum of squared residuals / total sum of squares)."""
    t, p = _pairs(y_true, y_pred)
    mean = sum(t) / len(t)
    ss_res = sum((a - b) ** 2 for a, b in zip(t, p))
    ss_tot = sum((a - mean) ** 2 for a in t)
    if ss_tot == 0:
        raise CalculationError("all true values are equal, so R² is undefined")
    value = 1 - ss_res / ss_tot
    working = f"mean = {fmt(mean)}; SS_res = {fmt(ss_res)}; SS_tot = {fmt(ss_tot)}; R² = 1 − {fmt(ss_res)} / {fmt(ss_tot)} = {fmt(value)}"
    return result(round(value, 6), working, "PDF p19, Coefficient of determination (Section 3.6)")


def knn_vote(labels: list) -> dict:
    """k-NN majority vote: the most common label and its vote fraction."""
    if not isinstance(labels, (list, tuple)) or not labels or len(labels) > MAX_LIST_LENGTH:
        raise CalculationError("labels must be a non-empty list")
    counts: dict[str, int] = {}
    for label in labels:
        counts[str(label)] = counts.get(str(label), 0) + 1
    winner = max(counts, key=counts.get)
    share = counts[winner] / len(labels)
    tally = ", ".join(f"{k}: {v}" for k, v in counts.items())
    working = f"votes ({len(labels)} neighbours) → {tally}; winner = {winner} with {counts[winner]}/{len(labels)} = {pct(share)}"
    return result({"label": winner, "fraction": round(share, 4)}, working,
                  "PDF p29-30, Majority vote + Worked Example: Classifying a new customer (Section 6.1)")


def mlp_param_count(layers: list) -> dict:
    """Parameters of a fully connected network: sum of (inputs × outputs + outputs) per layer."""
    sizes = number_list(layers, "layers")
    if len(sizes) < 2 or any(s < 1 or not s.is_integer() for s in sizes):
        raise CalculationError("layers must be at least 2 whole numbers ≥ 1, e.g. [3, 4, 4, 2]")
    sizes_i = [int(s) for s in sizes]
    parts = [(a * b + b, f"{a}×{b} + {b}") for a, b in zip(sizes_i, sizes_i[1:])]
    total = sum(p for p, _ in parts)
    working = (" + ".join(f"({t})" for _, t in parts) + " = "
               + " + ".join(str(p) for p, _ in parts) + f" = {total} parameters (weights + biases)")
    return result(total, working, "PDF p39, Figure 8.1.1 (Section 8.1)")


def _proportions(p) -> list[float]:
    """Accept one proportion (two classes) or a list that sums to 1."""
    if isinstance(p, (int, float)) and not isinstance(p, bool):
        q = fraction(p, "p")
        return [q, 1 - q]
    probs = [fraction(v, "p") for v in number_list(p, "p")]
    if abs(sum(probs) - 1) > 1e-6:
        raise CalculationError("class proportions must add up to 1")
    return probs


def entropy(p) -> dict:
    """Entropy in bits: −sum p × log2(p). One bit for a 50/50 group, zero for a pure group."""
    probs = _proportions(p)
    value = -sum(q * math.log2(q) for q in probs if q > 0)
    terms = " + ".join(f"{fmt(q)} × log2({fmt(q)})" for q in probs if q > 0)
    return result(round(value, 6), f"entropy = −({terms}) = {fmt(value)} bits",
                  "PDF p33-34, Entropy (Section 7.1)")


def gini(p) -> dict:
    """Gini index: chance that two random examples belong to different classes = 1 − sum p²."""
    probs = _proportions(p)
    value = 1 - sum(q * q for q in probs)
    terms = " + ".join(f"{fmt(q)}²" for q in probs)
    return result(round(value, 6), f"Gini = 1 − ({terms}) = {fmt(value)}", "PDF p34, Gini index (Section 7.1)")


# ---------------------------------------------------------------------------
# Safe expression evaluator (only when no book function fits)
# ---------------------------------------------------------------------------

_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCTIONS = {"exp": math.exp, "log": math.log, "ln": math.log, "sqrt": math.sqrt}
_CONSTANTS = {"e": math.e, "pi": math.pi}


def _eval_node(node: ast.AST) -> float:
    """Evaluate one node of the parsed expression; anything not on the whitelist is refused."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise CalculationError("power is too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.operand))
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS
            and len(node.args) == 1 and not node.keywords):
        return _FUNCTIONS[node.func.id](_eval_node(node.args[0]))
    raise CalculationError("only numbers, + − × ÷ ^ and exp, log, sqrt are allowed")


def safe_eval(expression: str) -> dict:
    """Evaluate a plain maths expression safely, e.g. "40 + 2.1*70 - 1.5*5"."""
    if not isinstance(expression, str) or not expression.strip():
        raise CalculationError("empty expression")
    if len(expression) > MAX_EXPRESSION_CHARS:
        raise CalculationError("expression is too long")
    clean = (expression.replace("×", "*").replace("÷", "/").replace("−", "-")
             .replace("^", "**").replace(",", ""))
    try:
        value = _eval_node(ast.parse(clean, mode="eval"))
    except CalculationError:
        raise
    except (SyntaxError, ZeroDivisionError, ValueError, OverflowError, TypeError) as error:
        raise CalculationError(f"cannot evaluate '{expression}': {error}")
    if not math.isfinite(value):
        raise CalculationError("result is not a finite number")
    return result(round(value, 6), f"{expression.strip()} = {fmt(value)}", "general arithmetic (no book formula)")


# ---------------------------------------------------------------------------
# Registry: what the LLM may call (P6 puts this list into the prompt)
# ---------------------------------------------------------------------------

REGISTRY = {
    "house_price": (house_price, "area (m²), age (years) — book house-price model, thousand $"),
    "least_squares_line": (least_squares_line, "x — fitted line of Figure 3.2.1, ŷ = 1.91x + 3.43"),
    "linear_prediction": (linear_prediction, "intercept, weights (list), features (list) — Eq. 3.1.1"),
    "sigmoid": (sigmoid, "z — Eq. 4.1.1"),
    "softmax": (softmax, "scores (list), labels (optional list of class names)"),
    "odds_multiplier": (odds_multiplier, "weight — logistic regression, odds × e^weight per unit"),
    "bayes_test": (bayes_test, "prevalence, sensitivity, false_positive_rate, population=10000 — medical test"),
    "confusion_metrics": (confusion_metrics, "tp, fp, fn, tn (optional) — precision, recall, F1, accuracy, specificity"),
    "alarm_metrics": (alarm_metrics, "flagged, true_alarms, actual_positives, total (optional) — "
                                     "e.g. 'flags 300, 95 of them fraud, 100 frauds'"),
    "gradient_descent_step": (gradient_descent_step, "weight, learning_rate, gradient — Eq. 2.3.1"),
    "mse": (mse, "y_true (list), y_pred (list)"),
    "rmse": (rmse, "y_true (list), y_pred (list)"),
    "mae": (mae, "y_true (list), y_pred (list)"),
    "r2": (r2, "y_true (list), y_pred (list)"),
    "knn_vote": (knn_vote, "labels (list of the k neighbours' classes)"),
    "mlp_param_count": (mlp_param_count, "layers (list of layer sizes, e.g. [3, 4, 4, 2])"),
    "entropy": (entropy, "p (one class proportion, or a list that sums to 1) — bits"),
    "gini": (gini, "p (one class proportion, or a list that sums to 1)"),
}


def describe_functions() -> str:
    """One line per function, for the LLM prompt."""
    return "\n".join(f"- {name}({args})" for name, (_, args) in REGISTRY.items())


def run_calculation(function: str, args: dict) -> dict:
    """Run a registry function by name with keyword arguments. Raises CalculationError."""
    if function not in REGISTRY:
        raise CalculationError(f"unknown function '{function}'")
    if not isinstance(args, dict):
        raise CalculationError("args must be a JSON object")
    func = REGISTRY[function][0]
    try:
        return func(**args)
    except CalculationError:
        raise
    except (TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        raise CalculationError(f"{function}: {error}")
