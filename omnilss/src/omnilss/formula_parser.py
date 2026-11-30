"""Formula processing for GAMLSS models with smooth terms.

This module provides formula parsing and design matrix construction,
supporting both linear terms and smooth terms (pb, ps, cs, etc.).

R source: gamlss/R/gamlss-5.R, gamlss/R/add.r
References:
- Wilkinson, G. N., & Rogers, C. E. (1973). Symbolic description of factorial models
  for analysis of variance. Journal of the Royal Statistical Society: Series C, 22(3), 392-399.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass
import re
from typing import Any, Optional

import jax.numpy as jnp
import numpy as np

_SMOOTH_CALL_PATTERN = re.compile(
    r"\b(pb|ps|cs|s|random|re|ri|lo|pcat|fp|bfp|cy|te|ti|"
    r"pvc|pbm|pbz|pbo|pbc|pbp|scs|ga|ba|fk|tr|nn|gmrf)\s*\("
)

#: Synthetic response used when parsing an inner additive formula (ga/ba).
_ADDITIVE_RESPONSE = "__additive_response__"

#: ``k=<int>`` inside a smooth call, e.g. ``te(x1, x2, k=10)``.
_BASIS_DIMENSION_PATTERN = re.compile(r"\bk\s*=\s*(\d+)")


def basis_dimensions_exceeding(formulas: "list[str | None]", limit: int) -> "set[str]":
    """Return the ``k=`` expressions that ask for more than ``limit`` dimensions.

    Basis dimension is a *request* parameter, so an unbounded ``k`` turns a
    small request into a huge design matrix.  The fitting library deliberately
    imposes no cap (a local user may want a large basis); the service tiers call
    this to refuse the request instead.
    """
    offenders: "set[str]" = set()
    for formula in formulas:
        if not formula:
            continue
        for match in _BASIS_DIMENSION_PATTERN.finditer(str(formula)):
            if int(match.group(1)) > limit:
                offenders.add(match.group(0).replace(" ", ""))
    return offenders


def has_smooth_terms(formula: str | None) -> bool:
    """Detect smooth calls for routing, including not-yet-admitted smoothers.

    Detection is not admission: unsupported smoothers must still reach the
    normal design/admission gate rather than being treated as linear terms.
    """
    if formula is None:
        return False
    if bool(_SMOOTH_CALL_PATTERN.search(formula)):
        return True
    from .custom_smoother import list_custom_smoothers

    custom = list_custom_smoothers()
    if not custom:
        return False
    pattern = r"\b(?:" + "|".join(re.escape(name) for name in custom) + r")\s*\("
    return bool(re.search(pattern, formula))


@dataclass
class SmoothTerm:
    """Represents a smooth term in a formula.

    Attributes
    ----------
    smoother : str
        Type of smoother: "pb", "ps", "cs", "s", "lo"
    variable : str
        Variable name to smooth
    df : float, optional
        Degrees of freedom
    lambda_ : float, optional
        Smoothing parameter
    kwargs : dict
        Additional smoother-specific arguments

    Notes
    -----
    `random`/`re`/`ri`/`pcat`/`fp`/`bfp`/`cy`/`pvc`/`pbm`/`pbz`/`pbo`/`pbc` and `lo` can be parsed as smooth-like terms for staged API
    compatibility; full fitting parity remains pending.
    """

    smoother: str
    variable: str
    df: Optional[float] = None
    lambda_: Optional[float] = None
    kwargs: dict = None

    def __post_init__(self):
        if self.kwargs is None:
            self.kwargs = {}


@dataclass
class TensorProductTerm:
    """Represents a tensor product smooth term in a formula.

    Attributes
    ----------
    smoother : str
        Type of tensor product: "te" or "ti"
    variables : list[str]
        Variable names to smooth (2 or more)
    k : int, optional
        Number of basis functions per dimension
    k_list : list[int], optional
        Number of basis functions for each dimension
    bs : str, optional
        Basis type (default: "ps")
    lambda_ : float, optional
        Smoothing parameter
    kwargs : dict
        Additional arguments
    """

    smoother: str
    variables: list[str]
    k: Optional[int] = None
    k_list: Optional[list[int]] = None
    bs: str = "ps"
    lambda_: Optional[float] = None
    kwargs: dict = None

    def __post_init__(self):
        if self.kwargs is None:
            self.kwargs = {}
        if len(self.variables) < 2:
            raise ValueError(
                f"Tensor product {self.smoother}() requires at least 2 variables"
            )


@dataclass
class LinearTerm:
    """Represents a linear term in a formula.

    Attributes
    ----------
    variable : str
        Variable name
    """

    variable: str


@dataclass
class ParsedFormula:
    """Parsed formula with linear, smooth, tensor, and offset terms.

    Attributes
    ----------
    response : str
        Response variable name
    linear_terms : list[LinearTerm]
        Linear terms
    smooth_terms : list[SmoothTerm]
        Smooth terms
    tensor_terms : list[TensorProductTerm]
        Tensor product smooth terms
    has_intercept : bool
        Whether formula includes intercept
    offset_terms : list[str]
        Known fixed offset expressions (e.g., ``offset(log(exposure))``)
    """

    response: str
    linear_terms: list[LinearTerm]
    smooth_terms: list[SmoothTerm]
    tensor_terms: list[TensorProductTerm]
    has_intercept: bool = True
    offset_terms: InitVar[Optional[list[str]]] = None

    def __post_init__(self, offset_terms: Optional[list[str]] = None) -> None:
        # Keep dataclass fields frozen at the P3-1 contract while storing offsets.
        self.offset_terms: list[str] = list(offset_terms or ())


def _strip_top_level_intercept_removal(rhs: str) -> tuple[str, bool]:
    """Strip top-level ``- 1`` / ``-1`` intercept removal tokens outside parentheses.

    Never mutates ``-1`` inside function arguments (e.g. ``lambda=1e-1`` or ``I(z - 1)``).
    """
    out: list[str] = []
    has_intercept = True
    depth = 0
    in_quote: str | None = None
    i = 0
    n = len(rhs)

    while i < n:
        ch = rhs[i]
        if in_quote is not None:
            out.append(ch)
            if ch == in_quote and (i == 0 or rhs[i - 1] != "\\"):
                in_quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            in_quote = ch
            out.append(ch)
            i += 1
            continue
        if ch == "(":
            depth += 1
            out.append(ch)
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            out.append(ch)
            i += 1
            continue

        if depth == 0 and ch == "-":
            j = i + 1
            while j < n and rhs[j].isspace():
                j += 1
            prev_ch = rhs[i - 1] if i > 0 else ""
            if (
                j < n
                and rhs[j] == "1"
                and prev_ch not in ("e", "E")
                and (j + 1 == n or (not rhs[j + 1].isdigit() and rhs[j + 1] != "."))
            ):
                has_intercept = False
                i = j + 1
                continue

        out.append(ch)
        i += 1

    return "".join(out), has_intercept


def parse_formula(formula: str) -> ParsedFormula:
    """Parse a GAMLSS formula with smooth terms.

    Supports formulas like:
    - "y ~ x1 + x2"  (linear terms only)
    - "y ~ pb(x1) + x2"  (smooth + linear)
    - "y ~ pb(x1, df=5) + pb(x2, lambda=1.0)"  (multiple smooths)
    - "y ~ s(x1) + x2"  (s() function with auto lambda selection)
    - "y ~ s(x1, method='REML') + s(x2, method='GCV')"  (multiple s() with methods)
    - "y ~ te(x1, x2)"  (tensor product smooth)
    - "y ~ ti(x1) + ti(x2) + ti(x1, x2)"  (tensor product interaction)
    - "y ~ x1 + x2 - 1"  (no intercept)

    Parameters
    ----------
    formula : str
        Formula string

    Returns
    -------
    parsed : ParsedFormula
        Parsed formula object

    Examples
    --------
    >>> parsed = parse_formula("y ~ x1 + pb(x2, df=5)")
    >>> parsed.response
    'y'
    >>> len(parsed.linear_terms)
    1
    >>> len(parsed.smooth_terms)
    1

    >>> # Using s() function
    >>> parsed = parse_formula("y ~ s(x1) + s(x2, method='REML')")
    >>> len(parsed.smooth_terms)
    2
    >>> parsed.smooth_terms[0].method
    'auto'
    >>> parsed.smooth_terms[1].method
    'REML'

    >>> # Using te() function
    >>> parsed = parse_formula("y ~ te(x1, x2)")
    >>> len(parsed.tensor_terms)
    1
    >>> parsed.tensor_terms[0].variables
    ['x1', 'x2']
    """
    if "~" not in formula:
        raise ValueError("Formula must contain '~'")

    left, right = formula.split("~", 1)
    response = left.strip()

    if not response:
        raise ValueError("Formula must have a response variable")

    # Parse right-hand side
    rhs = right.strip()

    # Check for top-level intercept removal (- 1 / -1; 0 handled per-term below)
    rhs, has_intercept = _strip_top_level_intercept_removal(rhs)

    # Expand shorthand operators (* and :) before splitting by +
    rhs = _expand_formula_operators(rhs)

    # Split by + but not inside parentheses
    terms = _split_formula_terms(rhs)

    linear_terms = []
    smooth_terms = []
    tensor_terms = []
    offset_terms = []

    for term in terms:
        term = term.strip()
        if not term or term == "1":
            continue
        if term == "0":
            has_intercept = False
            continue

        # Check if it's a smooth term (pb, ps, cs, s, lo, random, re, ri, pcat, fp, bfp, cy, pvc, pbm, pbz, pbo, pbc, te, ti)
        #
        # ``\s*`` before the paren is required for parity with
        # ``_SMOOTH_CALL_PATTERN`` (used by ``has_smooth_terms``): R and common
        # formula style both allow ``pb (x)``.  Without it the detector and the
        # parser disagree -- ``has_smooth_terms`` would flag ``~ pb (x)`` while
        # parsing silently fell through to a linear term named ``"pb (x)"``,
        # so the CG route emitted a confusing "variable 'pb' is missing from
        # data" instead of the intended smooth-terms rejection.
        smooth_match = re.fullmatch(r"(\w+)\s*\((.*)\)", term)
        if smooth_match:
            smoother = smooth_match.group(1)
            args_str = smooth_match.group(2)

            # Check if it's a tensor product term
            if smoother in ("te", "ti"):
                # Parse tensor product term
                tensor = _parse_tensor_term(smoother, args_str)
                tensor_terms.append(tensor)
            # gamlss.add tree terms are backfitted by rpart inside R's gamlss.
            # This package fits every term jointly from one design matrix, so
            # the tree cannot be represented as fixed columns; refuse clearly
            # instead of treating tr(~ x) as a linear variable.
            elif smoother == "gmrf":
                raise NotImplementedError(
                    "gmrf() spatial terms are not supported inside gamlss()/gamlss_ml(); "
                    "fit the field with gamlss_gmrf(gmrf(x), y, w) instead"
                )
            elif smoother == "nn":
                raise NotImplementedError(
                    "nn() network terms are not supported inside gamlss()/gamlss_ml(); "
                    "fit the network with gamlss_nn(nn(~ x), y, w, data=...) instead"
                )
            elif smoother == "fk":
                raise NotImplementedError(
                    "fk() free-knot terms are not supported inside gamlss()/gamlss_ml(); "
                    "fit the basis with gamlss_fk(fk(x), y, w) or fitFreeKnots() directly"
                )
            elif smoother == "tr":
                raise NotImplementedError(
                    "tr() tree terms are not supported inside gamlss()/gamlss_ml(); "
                    "fit the tree with gamlss_tr(tr(...), y, w, data=...) instead"
                )
            # gamlss.add terms: ga(~ pb(x)) / ba(~ pb(x)) delegate their inner
            # formula to the same smooth machinery, so the outer formula parses
            # to exactly the terms the inner formula names.
            elif smoother in ("ga", "ba"):
                inner_text = args_str.strip()
                if not inner_text.startswith("~"):
                    raise ValueError(
                        f"{smoother}() needs an inner formula starting with ~, got {inner_text!r}"
                    )
                inner = parse_formula(f"{_ADDITIVE_RESPONSE} {inner_text}")
                linear_terms.extend(inner.linear_terms)
                smooth_terms.extend(inner.smooth_terms)
                tensor_terms.extend(inner.tensor_terms)
                offset_terms.extend(inner.offset_terms)
            elif smoother == "offset" and re.fullmatch(r"offset\s*\((.*)\)", term):
                expr = args_str.strip()
                if not expr:
                    raise ValueError("offset() requires a non-empty expression")
                offset_terms.append(expr)
            # Check if it's a recognized smooth term
            elif smoother in (
                "pb",
                "ps",
                "cs",
                "s",
                "lo",
                "random",
                "re",
                "ri",
                "pcat",
                "fp",
                "bfp",
                "cy",
                "pvc",
                "pbm",
                "pbz",
                "pbo",
                "pbc",
            ):
                # Parse smooth term
                smooth = _parse_smooth_term(smoother, args_str)
                smooth_terms.append(smooth)
            else:
                from .custom_smoother import is_custom_smoother_registered

                if is_custom_smoother_registered(smoother):
                    smooth = _parse_smooth_term(smoother, args_str)
                    smooth_terms.append(smooth)
                else:
                    # Not a smooth term, treat as linear (e.g., log(x))
                    linear_terms.append(LinearTerm(variable=term))
        else:
            # Linear term
            linear_terms.append(LinearTerm(variable=term))

    return ParsedFormula(
        response=response,
        linear_terms=linear_terms,
        smooth_terms=smooth_terms,
        tensor_terms=tensor_terms,
        has_intercept=has_intercept,
        offset_terms=offset_terms,
    )


def evaluate_formula_offset(
    parsed: ParsedFormula, data: Mapping[str, Any], n: int
) -> np.ndarray:
    """Evaluate fixed ``offset(...)`` expressions into a length-``n`` float64 vector."""

    if not parsed.offset_terms:
        return np.zeros(n, dtype=np.float64)

    from ._fitting_utils import _eval_linear_term

    offset = np.zeros(n, dtype=np.float64)
    for expr in parsed.offset_terms:
        term_val = np.asarray(_eval_linear_term(expr, data, n), dtype=np.float64)
        if not np.all(np.isfinite(term_val)):
            raise ValueError(
                f"offset({expr}) evaluated to non-finite values"
            )
        offset = offset + term_val
    return offset


def _split_top_level(text: str, delimiter: str) -> list[str]:
    """Split text at a delimiter outside brackets and quoted strings."""

    parts: list[str] = []
    current: list[str] = []
    depth = 0
    quote: str | None = None
    escaped = False

    for char in text:
        if quote is not None:
            current.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue

        if char in {"'", '"'}:
            quote = char
            current.append(char)
        elif char in "([{":
            depth += 1
            current.append(char)
        elif char in ")]}":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced closing delimiter in formula")
            current.append(char)
        elif char == delimiter and depth == 0:
            parts.append("".join(current))
            current = []
        else:
            current.append(char)

    if quote is not None:
        raise ValueError("unterminated quoted string in formula")
    if depth != 0:
        raise ValueError("unbalanced delimiters in formula")
    if current:
        parts.append("".join(current))
    return parts


def _split_formula_terms(rhs: str) -> list[str]:
    """Split formula terms by + but not inside nested calls or literals."""

    return _split_top_level(rhs, "+")


def _split_formula_args(args_str: str) -> list[str]:
    """Split smooth/tensor arguments by top-level commas only."""

    return [arg.strip() for arg in _split_top_level(args_str, ",") if arg.strip()]


def _strip_quotes(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    return value


def _parse_numeric(value: str, name: str) -> float:
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {value!r}") from exc


def _parse_int_list(value: str, name: str) -> list[int]:
    text = value.strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"{name} must be a bracketed list of integers")
    inner = text[1:-1].strip()
    if not inner:
        return []
    try:
        return [int(item.strip()) for item in _split_formula_args(inner)]
    except ValueError as exc:
        raise ValueError(f"{name} must be a list of integers") from exc


def _expand_formula_operators(rhs: str) -> str:
    """Expand top-level formula shorthand operators.

    Currently supports:
    - a*b -> a + b + a:b
    - a:b keeps as interaction term

    Notes
    -----
    This intentionally operates only at top-level (outside parentheses).
    """
    terms = _split_formula_terms(rhs)
    expanded_terms: list[str] = []

    for raw_term in terms:
        term = raw_term.strip()
        if not term:
            continue

        if "*" in term and "(" not in term:
            parts = [p.strip() for p in term.split("*") if p.strip()]
            if len(parts) == 2:
                a, b = parts
                expanded_terms.extend([a, b, f"{a}:{b}"])
                continue

        expanded_terms.append(term)

    # de-duplicate preserving order
    unique_terms = list(dict.fromkeys(expanded_terms))
    return " + ".join(unique_terms)


def _parse_smooth_term(smoother: str, args_str: str) -> SmoothTerm:
    """Parse smooth term arguments.

    Examples:
    - "x" -> variable="x"
    - "x, df=5" -> variable="x", df=5
    - "x, lambda=1.0, degree=3" -> variable="x", lambda_=1.0, kwargs={"degree": 3}
    - "x, method='REML'" -> variable="x", method="REML"
    - "x, method='auto', smoother='ps'" -> variable="x", method="auto", smoother="ps"
    """
    args = _split_formula_args(args_str)

    if not args or not args[0]:
        raise ValueError(f"Smooth term {smoother}() must have a variable")

    variable = args[0]
    df = None
    lambda_ = None
    method = None
    actual_smoother = smoother  # Default to the function name
    kwargs = {}

    # Parse keyword arguments
    for arg in args[1:]:
        if "=" not in arg:
            continue

        key, value = arg.split("=", 1)
        key = key.strip()
        value = value.strip()

        unquoted_value = _strip_quotes(value)

        # Handle special keys
        if key == "method":
            method = unquoted_value
        elif key == "smoother":
            actual_smoother = unquoted_value
        elif key == "df":
            df = _parse_numeric(value, "df")
        elif key in ("lambda", "lambda_"):
            lambda_ = _parse_numeric(value, "lambda")
        else:
            # Try to parse as number
            try:
                kwargs[key] = float(value)
            except ValueError:
                # Keep as string
                kwargs[key] = unquoted_value

    # Create SmoothTerm
    term = SmoothTerm(
        smoother=actual_smoother,
        variable=variable,
        df=df,
        lambda_=lambda_,
        kwargs=kwargs,
    )

    # Add method attribute if specified (for s() function)
    # If smoother is 's' and no method specified, default to 'auto'
    if method is not None:
        term.method = method
    elif smoother == "s":
        term.method = "auto"

    return term


def _parse_tensor_term(smoother: str, args_str: str) -> TensorProductTerm:
    """Parse tensor product term arguments.

    Examples:
    - "x1, x2" -> variables=["x1", "x2"]
    - "x1, x2, k=10" -> variables=["x1", "x2"], k=10
    - "x1, x2, k_list=[5, 8]" -> variables=["x1", "x2"], k_list=[5, 8]
    - "x1, x2, x3, bs='cr'" -> variables=["x1", "x2", "x3"], bs="cr"
    """

    args = _split_formula_args(args_str)

    if len(args) < 2:
        raise ValueError(f"Tensor product {smoother}() requires at least 2 variables")

    # Extract variables (all non-keyword arguments)
    variables = []
    k = None
    k_list = None
    bs = "ps"
    lambda_ = None
    kwargs = {}

    for arg in args:
        if "=" not in arg:
            # Variable name
            variables.append(arg.strip())
        else:
            # Keyword argument
            key, value = arg.split("=", 1)
            key = key.strip()
            value = value.strip()
            unquoted_value = _strip_quotes(value)

            # Handle special keys
            if key == "k":
                try:
                    k = int(value)
                except ValueError as exc:
                    raise ValueError(f"k must be an integer, got {value!r}") from exc
            elif key == "k_list":
                k_list = _parse_int_list(value, "k_list")
            elif key == "bs":
                bs = unquoted_value
            elif key in ("lambda", "lambda_"):
                lambda_ = _parse_numeric(value, "lambda")
            else:
                # Try to parse as number
                try:
                    kwargs[key] = float(value)
                except ValueError:
                    # Keep as string
                    kwargs[key] = unquoted_value

    if len(variables) < 2:
        raise ValueError(f"Tensor product {smoother}() requires at least 2 variables")

    return TensorProductTerm(
        smoother=smoother,
        variables=variables,
        k=k,
        k_list=k_list,
        bs=bs,
        lambda_=lambda_,
        kwargs=kwargs,
    )


def build_design_matrix(
    parsed: ParsedFormula,
    data: dict[str, Any],
    fit_smooths: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build design matrix from parsed formula.

    Parameters
    ----------
    parsed : ParsedFormula
        Parsed formula
    data : dict
        Data dictionary with variable names as keys
    fit_smooths : bool, default=True
        If True, fit smooth terms. If False, only build linear part.

    Returns
    -------
    X : np.ndarray
        Design matrix, shape (n, p)
    smooth_info : dict
        Information about fitted smooth terms

    Notes
    -----
    The design matrix includes:
    - Intercept column (if has_intercept=True)
    - Linear term columns
    - Smooth term columns (basis functions)
    - Tensor product term columns (tensor basis functions)

    smooth_info contains fitted smooth objects for prediction.
    """
    # Get response to determine sample size
    y = np.asarray(data[parsed.response])
    n = len(y)

    columns = []
    column_names = []
    smooth_info = {}

    # Add intercept
    if parsed.has_intercept:
        columns.append(np.ones(n))
        column_names.append("(Intercept)")

    # Add linear terms
    for term in parsed.linear_terms:
        term_matrix, term_names = _resolve_linear_term_columns(term.variable, data, n)
        for j, name in enumerate(term_names):
            columns.append(term_matrix[:, j])
            column_names.append(name)

    # Add smooth terms
    if fit_smooths:
        for i, term in enumerate(parsed.smooth_terms):
            if term.variable not in data:
                raise ValueError(f"Variable '{term.variable}' not found in data")

            x = np.asarray(data[term.variable])
            if len(x) != n:
                raise ValueError(f"Variable '{term.variable}' has wrong length")

            # Build smooth basis
            smooth_result = _build_smooth_basis(term, x)

            # Add basis columns
            for j in range(smooth_result["basis"].shape[1]):
                columns.append(smooth_result["basis"][:, j])
                column_names.append(f"{term.smoother}({term.variable})_{j}")

            # Store smooth info for prediction
            smooth_info[f"smooth_{i}"] = smooth_result

        # Add tensor product terms
        for i, term in enumerate(parsed.tensor_terms):
            # Check all variables exist
            for var in term.variables:
                if var not in data:
                    raise ValueError(f"Variable '{var}' not found in data")

            # Extract variable data
            X_vars = [np.asarray(data[var]) for var in term.variables]

            # Check lengths
            for var, x in zip(term.variables, X_vars):
                if len(x) != n:
                    raise ValueError(f"Variable '{var}' has wrong length")

            # Build tensor product basis
            tensor_result = _build_tensor_basis(term, X_vars)

            # Add basis columns
            for j in range(tensor_result["basis"].shape[1]):
                columns.append(tensor_result["basis"][:, j])
                var_str = ",".join(term.variables)
                column_names.append(f"{term.smoother}({var_str})_{j}")

            # Store tensor info for prediction
            smooth_info[f"tensor_{i}"] = tensor_result

    # Stack columns
    if not columns:
        raise ValueError("No terms in formula")

    X = np.column_stack(columns)

    return X, smooth_info


def _resolve_linear_term_columns(
    variable: str, data: dict[str, Any], n: int
) -> tuple[np.ndarray, list[str]]:
    """Resolve a linear term into one or more numeric columns and names."""
    factor_match = re.fullmatch(r"factor\(([^)]+)\)", variable)
    if factor_match:
        base_var = factor_match.group(1).strip()
        if base_var not in data:
            raise ValueError(f"Variable '{base_var}' not found in data")
        x = np.asarray(data[base_var])
        if len(x) != n:
            raise ValueError(f"Variable '{base_var}' has wrong length")
        levels = np.unique(x)
        # treatment coding: drop first level as baseline
        if len(levels) <= 1:
            return np.zeros((n, 0), dtype=float), []
        cols = []
        names = []
        for lvl in levels[1:]:
            cols.append((x == lvl).astype(float))
            names.append(f"factor({base_var})[{lvl}]")
        return np.column_stack(cols), names

    arr = _resolve_linear_term_array(variable, data, n).reshape(-1, 1)
    return arr, [variable]


def _resolve_linear_term_array(
    variable: str, data: dict[str, Any], n: int
) -> np.ndarray:
    """Resolve linear, interaction, and factor() terms into a numeric column."""
    # Interaction term: x1:x2
    if ":" in variable and "(" not in variable:
        parts = [p.strip() for p in variable.split(":") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Unsupported interaction term '{variable}'")
        left = _resolve_linear_term_array(parts[0], data, n)
        right = _resolve_linear_term_array(parts[1], data, n)
        return left * right

    # factor(x): simple integer coding (first level as baseline not expanded)
    factor_match = re.fullmatch(r"factor\(([^)]+)\)", variable)
    if factor_match:
        base_var = factor_match.group(1).strip()
        if base_var not in data:
            raise ValueError(f"Variable '{base_var}' not found in data")
        x = np.asarray(data[base_var])
        if len(x) != n:
            raise ValueError(f"Variable '{base_var}' has wrong length")
        _, encoded = np.unique(x, return_inverse=True)
        return encoded.astype(float)

    if variable not in data:
        raise ValueError(f"Variable '{variable}' not found in data")

    x = np.asarray(data[variable])
    if len(x) != n:
        raise ValueError(f"Variable '{variable}' has wrong length")
    return x


def _build_smooth_basis(term: SmoothTerm, x: np.ndarray) -> dict[str, Any]:
    """Build basis matrix for a smooth term.

    Returns a dictionary with:
    - basis: basis matrix
    - knots: knot sequence (for prediction)
    - smoother: smoother type
    - variable: variable name
    - other smoother-specific info
    """
    # For s() function, determine actual smoother to use
    # Default to 'pb' if smoother is 's'
    actual_smoother = term.smoother
    if actual_smoother == "s":
        # Check if smoother was specified in kwargs
        if "smoother" in term.kwargs:
            actual_smoother = term.kwargs["smoother"]
        elif "bs" in term.kwargs:
            actual_smoother = term.kwargs["bs"]
        else:
            actual_smoother = "pb"  # Default to pb

    if actual_smoother == "pb":
        from omnilss.smoothers.bsplines import bspline_basis_numpy, create_knots

        # Extract parameters
        raw_inter = term.kwargs.get("inter", None)
        inter = int(raw_inter) if raw_inter is not None else 20
        degree = int(term.kwargs.get("degree", 3))

        # Build equidistant extended basis matching Eilers-Marx (1996) / R gamlss::pb()
        knots = create_knots(x, inter=inter, degree=degree, spacing="equidistant")
        basis = bspline_basis_numpy(x, knots, degree=degree)

        return {
            "basis": basis,
            "knots": knots,
            "degree": degree,
            "inter": inter,
            "smoother": "pb",
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": False,
        }

    elif actual_smoother == "ps":
        # P-splines smooth with interval-based knot placement
        from omnilss.smoothers.ps import _create_ps_knots
        from omnilss.smoothers.bsplines import bspline_basis_numpy

        ps_intervals = int(term.kwargs.get("ps_intervals", 20))
        degree = int(term.kwargs.get("degree", 3))

        knots = _create_ps_knots(x, ps_intervals=ps_intervals, degree=degree)
        basis = bspline_basis_numpy(np.asarray(x, dtype=np.float64), knots, degree=degree)

        return {
            "basis": basis,
            "knots": knots,
            "degree": degree,
            "ps_intervals": ps_intervals,
            "smoother": "ps",
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": False,
        }

    elif actual_smoother == "cs":
        # Cubic smoothing spline: fitted values are solved via exact Reinsch backfitting
        # during RS iterations; placeholder column avoids a wasted SVD here.
        return {
            "basis": np.ones((len(x), 1)),  # placeholder
            "smoother": "cs",
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "cs_x": x.copy(),
            "staged_compat": False,
        }
    elif actual_smoother == "re":
        raw_str = np.asarray(x).astype(str)
        levels = np.unique(raw_str)
        if len(levels) < 2:
            raise ValueError(
                f"re({term.variable}) requires at least 2 distinct groups, got {len(levels)}"
            )
        basis = np.column_stack([(raw_str == lvl).astype(np.float64) for lvl in levels])
        return {
            "basis": basis,
            "smoother": "re",
            "variable": term.variable,
            "levels": [str(v) for v in levels],
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": False,
        }
    elif actual_smoother in {"random", "ri", "pcat"}:
        # Random-effects staged basis: treatment-coded group indicators.
        # This provides a concrete data-path basis for mixed-term formulas while
        # full random-effects fitting parity is implemented separately.
        levels = np.unique(x)
        if len(levels) <= 1:
            basis = np.zeros((len(x), 0), dtype=float)
            kept_levels = np.array([], dtype=levels.dtype)
        else:
            kept_levels = levels[1:]  # drop baseline level
            basis = np.column_stack([(x == lvl).astype(float) for lvl in kept_levels])
        return {
            "basis": basis,
            "smoother": actual_smoother,
            "variable": term.variable,
            "levels": levels,
            "kept_levels": kept_levels,
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": True,
        }
    elif actual_smoother == "lo":
        # Lightweight compatibility basis: local smoother placeholder columns.
        # Uses centered x and x^2 to keep a non-linear data path available.
        x_float = np.asarray(x, dtype=np.float64)
        centered = x_float - float(np.mean(x_float))
        basis = np.column_stack([centered, centered**2])
        return {
            "basis": basis,
            "smoother": "lo",
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "span": float(term.kwargs.get("span", 0.5)),
            "staged_compat": True,
        }
    elif actual_smoother in {"fp", "bfp"}:
        # Fractional-polynomial staged compatibility basis (degree-2 subset).
        x_float = np.asarray(x, dtype=np.float64)
        shifted = x_float + 1e-6
        basis = np.column_stack(
            [np.log(np.maximum(shifted, 1e-12)), np.sqrt(np.maximum(shifted, 1e-12))]
        )
        return {
            "basis": basis,
            "smoother": actual_smoother,
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": True,
        }
    elif actual_smoother == "cy":
        # Cyclic smoother staged basis: sin/cos periodic expansion.
        x_float = np.asarray(x, dtype=np.float64)
        xmin = float(np.min(x_float))
        xmax = float(np.max(x_float))
        width = max(xmax - xmin, 1e-12)
        phase = 2.0 * np.pi * (x_float - xmin) / width
        basis = np.column_stack([np.sin(phase), np.cos(phase)])
        return {
            "basis": basis,
            "smoother": "cy",
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": True,
        }
    elif actual_smoother == "pvc":
        # Varying-coefficient staged basis: center x and add cubic trend column.
        x_float = np.asarray(x, dtype=np.float64)
        centered = x_float - float(np.mean(x_float))
        basis = np.column_stack([centered, centered**3])
        return {
            "basis": basis,
            "smoother": "pvc",
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": True,
        }
    elif actual_smoother in {"pbm", "pbz", "pbo", "pbc"}:
        # Penalized-B spline variants staged compatibility basis.
        x_float = np.asarray(x, dtype=np.float64)
        centered = x_float - float(np.mean(x_float))
        if actual_smoother == "pbm":
            basis = np.column_stack([centered, centered**2])
        elif actual_smoother == "pbz":
            basis = np.column_stack([centered, np.maximum(centered, 0.0)])
        elif actual_smoother == "pbo":
            basis = np.column_stack(
                [centered, np.sign(centered) * np.sqrt(np.abs(centered) + 1e-12)]
            )
        else:  # pbc
            basis = np.column_stack([np.cos(centered), np.sin(centered)])
        return {
            "basis": basis,
            "smoother": actual_smoother,
            "variable": term.variable,
            "df": term.df,
            "lambda_": term.lambda_,
            "staged_compat": True,
        }

    else:
        from .custom_smoother import get_custom_smoother
        from .smoother_admission import check_smoother_admission

        custom_spec = get_custom_smoother(actual_smoother)
        if custom_spec is not None:
            basis_raw, custom_state = custom_spec.build_basis(
                np.asarray(x, dtype=np.float64), dict(term.kwargs)
            )
            basis = np.asarray(basis_raw, dtype=np.float64)
            penalty = np.asarray(
                custom_spec.build_penalty(int(basis.shape[1]), custom_state),
                dtype=np.float64,
            )
            return {
                "basis": basis,
                "penalty": penalty,
                "custom_state": custom_state,
                "smoother": actual_smoother,
                "variable": term.variable,
                "df": term.df,
                "lambda_": term.lambda_,
                "staged_compat": False,
            }

        # Phase 3.7: fail closed with the admission error (smoother name +
        # missing capabilities) instead of a bare NotImplementedError.
        check_smoother_admission(actual_smoother)
        raise NotImplementedError(f"Smoother '{actual_smoother}' not yet implemented")


def _build_tensor_basis(
    term: TensorProductTerm, X_vars: list[np.ndarray]
) -> dict[str, Any]:
    """Build tensor product basis matrix.

    Parameters
    ----------
    term : TensorProductTerm
        Tensor product term specification
    X_vars : list[np.ndarray]
        List of variable arrays

    Returns
    -------
    result : dict
        Dictionary with:
        - basis: tensor product basis matrix
        - penalty: tensor product penalty matrix
        - smoother: "te" or "ti"
        - variables: variable names
        - k: k value (if specified)
        - k_list: k_list (if specified)
        - bs: basis type
    """
    from omnilss.smoothers.tensor_smooth import create_tensor_basis

    # Determine k values
    k = term.k if term.k is not None else 10  # Default k=10
    k_list = term.k_list

    # Create tensor product basis
    basis, penalty = create_tensor_basis(*X_vars, k=k, k_list=k_list, bs=term.bs)

    return {
        "basis": basis,
        "penalty": penalty,
        "smoother": term.smoother,
        "variables": term.variables,
        "k": k,
        "k_list": k_list,
        "bs": term.bs,
        "lambda_": term.lambda_,
    }


def predict_smooth(
    smooth_info: dict[str, Any],
    x_new: np.ndarray,
    coefficients: np.ndarray,
) -> np.ndarray:
    """Predict smooth term at new x values.

    Parameters
    ----------
    smooth_info : dict
        Smooth info from build_design_matrix
    x_new : np.ndarray
        New x values
    coefficients : np.ndarray
        Fitted coefficients for this smooth term

    Returns
    -------
    predictions : np.ndarray
        Predicted smooth values
    """
    if smooth_info["smoother"] in ("pb", "ps", "cs"):
        from omnilss.smoothers.bsplines import bspline_basis

        # Build basis at new points
        basis_new = bspline_basis(
            jnp.array(x_new),
            jnp.array(smooth_info["knots"]),
            degree=smooth_info["degree"],
        )

        # Predict
        return np.array(basis_new @ jnp.array(coefficients))

    else:
        raise NotImplementedError(
            f"Prediction for '{smooth_info['smoother']}' not implemented"
        )
