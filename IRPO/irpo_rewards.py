# irpo_rewards.py
"""
Reward functions for IRPO training.
"""
import math
from decimal import Decimal

import torch
import sympy as sp
from sympy import preorder_traversal, Function, Add, Mul, Pow
from sympy.functions import sin, cos, tan, log, exp, sqrt


def _format_decimal(num) -> str:
    """Remove trailing zeros; keep at most 6 decimal places."""
    num = round(float(num), 6)
    return str(Decimal(str(num)).normalize())


def _calculate_difficulty(expr) -> float:
    operator_weights = {Add: 1, Mul: 1, Pow: 2}
    function_weights = {sin: 10, cos: 10, tan: 10, log: 15, exp: 8, sqrt: 8}
    default_function_weight = 2
    operator_score = 0
    for node in preorder_traversal(expr):
        if node.is_Atom:
            continue
        cls = node.func
        if cls in operator_weights:
            operator_score += operator_weights[cls]
        elif cls in function_weights:
            operator_score += function_weights[cls]
        elif issubclass(cls, Function):
            operator_score += default_function_weight

    variables_count = len(expr.free_symbols)

    def _max_depth(sub_expr):
        if sub_expr.is_Atom:
            return 0
        return 1 + max((_max_depth(a) for a in sub_expr.args), default=0)

    max_depth = _max_depth(expr)

    result_type_score = 0
    if not expr.free_symbols:
        try:
            result = _format_decimal(expr.evalf())
            try:
                int(result)
                result_type_score = 1
            except Exception:
                result_type_score = (len(result.split(".")[-1]) + 1) ** 2
        except Exception:
            result_type_score = 0

    return operator_score + variables_count * 2 + max_depth * 2 + result_type_score


def _calculate_discrimination(expr) -> float:
    score = 0.0
    for node in sp.preorder_traversal(expr):
        if isinstance(node, sp.Add):
            score += 0.5
        elif isinstance(node, sp.Mul):
            score += 0.5
        elif isinstance(node, sp.Pow):
            base, exp_ = node.as_base_exp()
            score += 2 if exp_ == sp.S.Half else 1
        elif isinstance(node, (sp.sin, sp.cos, sp.tan, sp.asin, sp.acos, sp.atan)):
            score += 5
        elif isinstance(node, sp.exp):
            score += 4
        elif isinstance(node, sp.log):
            score += 4
        elif isinstance(node, Function):
            score += 3
    return max(score / 10, 0.2)


def score_answer(y_hat: str, y: str) -> float:
    """
    Continuous answer reward in [0, 1].
    Score(y, y_hat) = max(0, 1 - |y_hat - y| * 1e4 / (max(1, |y|, |y_hat|) * 100))
    Returns 0.0 if either value cannot be parsed as a float.
    """
    try:
        y_val = float(y)
        y_hat_val = float(y_hat)
    except (ValueError, TypeError):
        return 0.0
    denom = max(1.0, abs(y_val), abs(y_hat_val)) * 100.0
    return max(0.0, 1.0 - abs(y_hat_val - y_val) * 1e4 / denom)


def compute_c1(pmb_acc: float) -> float:
    """C1 = sqrt(1 - acc^2). Higher reward when model accuracy on subtask is lower."""
    return math.sqrt(max(0.0, 1.0 - pmb_acc ** 2))


def compute_c2(mean_r_base: float) -> float:
    """C2 = (exp(-mean_r_base) - exp(-1)) / (1 - exp(-1)).
    Rewards tool use when the base model performs poorly this batch.
    mean_r_base: mean accuracy reward of the base stream (clamped to [0, 1]).
    """
    mean_r_base = max(0.0, min(1.0, mean_r_base))
    return (math.exp(-mean_r_base) - math.exp(-1)) / (1.0 - math.exp(-1))


def compute_c3(tool_call: dict, theta: float) -> float:
    """
    Simplified SOLVE component: sigmoid(a_q * (theta - b_q)).
    tool_call: {"type": "function", "function": {"name": str, "arguments": dict}}
    Returns 0.5 for unknown tool types.
    """
    try:
        from math_verify import parse as mv_parse
    except ImportError:
        return 0.5

    name = tool_call.get("function", {}).get("name", "")
    args = tool_call.get("function", {}).get("arguments", {})

    b_q, a_q = 0.0, 0.2  # defaults

    if name == "expressionCalculator":
        expr_str = str(list(args.values())[0]) if args else ""
        parsed = mv_parse(expr_str)
        if parsed:
            b_q = _calculate_difficulty(parsed[0])
            a_q = _calculate_discrimination(parsed[0])
    elif name == "equationSolver":
        equations = args.get("equations", [])
        if isinstance(equations, list):
            local_b_q, local_a_q = 0.0, 0.0
            count = 0
            for eq in equations:
                eq_str = "=".join(eq.values()) if isinstance(eq, dict) and len(eq) == 2 else str(eq)
                if "=" not in eq_str:
                    eq_str += "= 0"
                parsed = mv_parse(eq_str)
                if parsed:
                    local_b_q += _calculate_difficulty(parsed[0])
                    local_a_q += _calculate_discrimination(parsed[0])
                    count += 1
            if count > 0:
                b_q = local_b_q
                a_q = local_a_q / count
            # else: keep defaults b_q=0.0, a_q=0.2
    elif name == "sequencer":
        nums = args.get("nums", [])
        if isinstance(nums, str):
            nums = [n.strip() for n in (nums.split(",") if "," in nums else nums.split())]
        for n in nums:
            b_q += len(str(n)) + (2 if "." in str(n) else 0)
        a_q = 0.5
    else:
        return 0.5

    return 1.0 / (1.0 + math.exp(-a_q * (theta - b_q)))


def compute_tool_call_reward(
    tool_calls: list,
    pmb_set: set,
    pmb_acc: dict,
    mean_r_base: float,
    theta: float,
) -> float:
    """
    Intermediate turn reward. When tool call is in PMB: (C1+C2+C3)/3.
    When not in PMB: (C2+C3)/2. Empty tool_calls returns 0.0.
    """
    if not tool_calls:
        return 0.0

    # Use the first tool call only — IRPO assumes one tool call per turn.
    call = tool_calls[0]
    name = call.get("function", {}).get("name", "")

    c2 = compute_c2(mean_r_base)
    c3 = compute_c3(call, theta)

    if name in pmb_set:
        acc = pmb_acc.get(name, 0.5)
        c1 = compute_c1(acc)
        return (c1 + c2 + c3) / 3.0
    else:
        return (c2 + c3) / 2.0


def build_per_token_advantages(
    tool_mask: torch.Tensor,
    turn_advantages: list,
) -> torch.Tensor:
    """
    Build (B, T) per-token advantage tensor for the tool stream.

    tool_mask: (B, T) int tensor. 0=tool result token, 1=model-generated token.
    turn_advantages: list of length B. Each element is list of floats
                     [A_0, A_1, ..., A_{N-1}], one per assistant turn.

    Turn boundaries inferred from tool_mask: 0->1 transition = new turn starts.
    """
    B, T = tool_mask.shape
    per_token_adv = torch.zeros(B, T, dtype=torch.float32)
    for b in range(B):
        turn = 0
        in_result = False
        for t in range(T):
            m = tool_mask[b, t].item()
            if m == 0:
                if not in_result:
                    in_result = True
            else:
                if in_result:
                    in_result = False
                    turn += 1
            adv_list = turn_advantages[b]
            if turn >= len(adv_list):
                import warnings
                warnings.warn(
                    f"build_per_token_advantages: turn {turn} >= len(turn_advantages[{b}])={len(adv_list)}. "
                    "Using last available advantage. This may indicate a reward computation bug.",
                    stacklevel=2,
                )
                safe_turn = len(adv_list) - 1
            else:
                safe_turn = turn
            per_token_adv[b, t] = adv_list[safe_turn] if adv_list else 0.0
    return per_token_adv
