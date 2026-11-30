"""JAX-first custom distribution protocol and lightweight builder API.

Allows users to define custom 1–4+ parameter GAMLSS distributions in ~15-20 lines
by supplying only a scalar JAX ``log_prob(y, ...)`` function. First and second
log-likelihood derivatives (scores & Hessians) are generated automatically via
JAX autodiff and run seamlessly across ``RS``, ``CG``, ``MIXED``, ``RS_JAX``,
``LBFGS``, ``JOINT``, and batched ``jax.vmap`` (``batch_jax_rs_fit``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
from typing import Any

import jax
import jax.numpy as jnp

from .families import FamilyDefinition
from .links import get_link

_DEFAULT_LINK_BY_PARAM: dict[str, str] = {
    "mu": "identity",
    "sigma": "log",
    "nu": "identity",
    "tau": "log",
}

_VALID_HESSIAN_MODES = frozenset({"clamped", "observed", "scoring"})


@dataclass(frozen=True)
class CustomFamily(FamilyDefinition):
    """Custom GAMLSS distribution backed by a pure scalar JAX ``log_prob_fn``.

    Subclasses ``FamilyDefinition`` directly without altering any frozen base
    dataclass field, while carrying optional JAX-AD and initializer metadata.
    """

    init_fn: Callable[[Any], Mapping[str, Any]] | None = None
    eta_bounds: Mapping[str, tuple[float, float]] | None = None
    hessian_mode: str = "clamped"
    log_prob_fn: Callable[..., Any] | None = None
    score_override_map: Mapping[str, Callable[..., Any]] | None = None
    hessian_override_map: Mapping[str, Callable[..., Any]] | None = None

    def to_jax_spec(
        self,
        *,
        eta_bounds: (
            Sequence[tuple[float, float]] | Mapping[str, tuple[float, float]] | None
        ) = None,
        init_etas: Sequence[float] | None = None,
    ) -> Any:
        """Convert this custom family to a JIT/vmap-ready ``FamilyJAXSpec``."""
        from .algorithms.jax_family_specs import family_to_jax_spec

        return family_to_jax_spec(self, eta_bounds=eta_bounds, init_etas=init_etas)


def _normalize_scalar_log_prob(
    log_prob: Callable[..., Any],
    all_parameters: tuple[str, ...],
) -> Callable[..., jnp.ndarray]:
    """Normalize user ``log_prob`` into scalar kernel ``(y, *all_parameters) -> scalar``."""
    try:
        sig = inspect.signature(log_prob)
        params = list(sig.parameters.values())
        accepts_var_pos = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in params
        )
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
        kw_only = {p.name for p in params if p.kind == inspect.Parameter.KEYWORD_ONLY}
        pos_names = [
            p.name
            for p in params
            if p.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            )
        ]
    except (TypeError, ValueError):
        accepts_var_pos = True
        accepts_var_kw = False
        kw_only = set()
        pos_names = []

    expected_order = ("y",) + tuple(all_parameters)
    use_positional = (
        not kw_only
        and not accepts_var_kw
        and (accepts_var_pos or len(pos_names) == len(expected_order))
        and (not pos_names or pos_names[0] == "y" or accepts_var_pos)
    )
    if (
        pos_names
        and len(pos_names) == len(expected_order)
        and tuple(pos_names) == expected_order
    ):
        use_positional = True

    if use_positional:

        def _kernel(y: Any, *param_vals: Any) -> jnp.ndarray:
            val = log_prob(y, *param_vals)
            return jnp.reshape(jnp.asarray(val, dtype=jnp.float64), ())

    else:

        def _kernel(y: Any, *param_vals: Any) -> jnp.ndarray:
            kw = dict(zip(all_parameters, param_vals, strict=True))
            val = log_prob(y, **kw)
            return jnp.reshape(jnp.asarray(val, dtype=jnp.float64), ())

    return _kernel


def _resolve_custom_links(
    all_parameters: tuple[str, ...],
    fixed_set: set[str],
    links: Mapping[str, Any] | None,
) -> tuple[
    dict[str, str],
    dict[str, Callable[..., Any]],
    dict[str, Callable[..., Any]],
    dict[str, Callable[..., Any]],
]:
    link_names: dict[str, str] = {}
    link_functions: dict[str, Callable[..., Any]] = {}
    link_inverses: dict[str, Callable[..., Any]] = {}
    link_derivatives: dict[str, Callable[..., Any]] = {}

    user_links = dict(links or {})
    for param in all_parameters:
        if param in fixed_set and param not in user_links:
            continue
        spec = user_links.get(param, _DEFAULT_LINK_BY_PARAM.get(param, "identity"))
        if isinstance(spec, str):
            lfn, linv, lderiv = get_link(spec)
            link_names[param] = spec
            link_functions[param] = lfn
            link_inverses[param] = linv
            link_derivatives[param] = lderiv
        elif (
            isinstance(spec, tuple)
            and len(spec) == 3
            and all(callable(f) for f in spec)
        ):
            link_names[param] = f"custom_{param}"
            link_functions[param] = spec[0]
            link_inverses[param] = spec[1]
            link_derivatives[param] = spec[2]
        else:
            raise TypeError(
                f"Link spec for parameter {param!r} must be a registered link name "
                f"or a 3-tuple (link, inverse, derivative); got {spec!r}"
            )
    return link_names, link_functions, link_inverses, link_derivatives


def _unpack_call_args(
    first_name: str,
    all_parameters: tuple[str, ...],
    fixed_defaults: Mapping[str, float],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[Any, ...]:
    """Extract ``(first_arg, *all_parameters)`` from positional or keyword call."""
    if kwargs:
        if args:
            first_val = args[0]
            rest_args = args[1:]
        elif first_name in kwargs:
            first_val = kwargs[first_name]
            rest_args = ()
        elif "y" in kwargs:
            first_val = kwargs["y"]
            rest_args = ()
        elif "x" in kwargs:
            first_val = kwargs["x"]
            rest_args = ()
        elif "q" in kwargs:
            first_val = kwargs["q"]
            rest_args = ()
        elif "p" in kwargs:
            first_val = kwargs["p"]
            rest_args = ()
        else:
            raise TypeError(f"Missing required argument {first_name!r}")

        ordered: list[Any] = [first_val]
        for idx, pname in enumerate(all_parameters):
            if idx < len(rest_args):
                ordered.append(rest_args[idx])
            elif pname in kwargs:
                ordered.append(kwargs[pname])
            elif pname in fixed_defaults:
                ordered.append(fixed_defaults[pname])
            else:
                raise TypeError(f"Missing required parameter {pname!r}")
        return tuple(ordered)

    expected = 1 + len(all_parameters)
    if len(args) == expected:
        return args
    if len(args) < expected:
        padded = list(args)
        for pname in all_parameters[len(args) - 1 :]:
            if pname in fixed_defaults:
                padded.append(fixed_defaults[pname])
            else:
                raise TypeError(f"Missing required parameter {pname!r}")
        return tuple(padded)
    return args[:expected]


def _make_vectorized_caller(
    scalar_fn: Callable[..., jnp.ndarray],
    all_parameters: tuple[str, ...],
    fixed_defaults: Mapping[str, float],
) -> Callable[..., jnp.ndarray]:
    """Wrap scalar kernel into scalar-safe and JIT-compiled array JAX callable."""
    n_total = 1 + len(all_parameters)
    _vmapped = jax.jit(jax.vmap(scalar_fn, in_axes=(0,) * n_total))

    def _call(*args: Any, **kwargs: Any) -> jnp.ndarray:
        raw = _unpack_call_args("y", all_parameters, fixed_defaults, args, kwargs)
        arrays = [jnp.asarray(v, dtype=jnp.float64) for v in raw]
        if all(arr.ndim == 0 for arr in arrays):
            return scalar_fn(*arrays)
        broadcasted = jnp.broadcast_arrays(*arrays)
        target_shape = broadcasted[0].shape
        flat = [jnp.reshape(arr, (-1,)) for arr in broadcasted]
        out = _vmapped(*flat)
        return jnp.reshape(out, target_shape)

    return _call


def _wrap_optional_distribution_fn(
    fn: Callable[..., Any],
    first_name: str,
    all_parameters: tuple[str, ...],
    fixed_defaults: Mapping[str, float],
    *,
    is_cdf: bool = False,
    is_quantile: bool = False,
) -> Callable[..., Any]:
    def _wrapped(*args: Any, **kwargs: Any) -> Any:
        lower_tail = bool(kwargs.pop("lower_tail", True))
        log_p = bool(kwargs.pop("log_p", False))
        ordered = _unpack_call_args(
            first_name, all_parameters, fixed_defaults, args, kwargs
        )
        val = jnp.asarray(fn(*ordered), dtype=jnp.float64)
        if is_cdf:
            if not lower_tail:
                val = 1.0 - val
            if log_p:
                val = jnp.log(jnp.maximum(val, jnp.finfo(jnp.float64).eps))
        elif is_quantile and log_p:
            # User quantile functions expect probability scale when not taking log_p
            pass
        return val

    return _wrapped


def _wrap_user_derivative(
    user_fn: Callable[..., Any],
    all_parameters: tuple[str, ...],
    fixed_defaults: Mapping[str, float],
) -> Callable[..., jnp.ndarray]:
    def _wrapped(*args: Any, **kwargs: Any) -> jnp.ndarray:
        ordered = _unpack_call_args("y", all_parameters, fixed_defaults, args, kwargs)
        return jnp.asarray(user_fn(*ordered), dtype=jnp.float64)

    return _wrapped


def make_custom_family(
    name: str,
    log_prob: Callable[..., Any],
    parameters: Sequence[str] = ("mu", "sigma"),
    links: Mapping[str, Any] | None = None,
    *,
    type_: str = "Continuous",
    hessian_mode: str = "clamped",
    score_overrides: Mapping[str, Callable[..., Any]] | None = None,
    hessian_overrides: Mapping[str, Callable[..., Any]] | None = None,
    cdf: Callable[..., Any] | None = None,
    quantile: Callable[..., Any] | None = None,
    sample: Callable[..., Any] | None = None,
    init_fn: Callable[[Any], Mapping[str, Any]] | None = None,
    eta_bounds: Mapping[str, tuple[float, float]] | None = None,
    fixed_parameters: Sequence[str] | None = None,
    fixed_parameter_defaults: Mapping[str, float] | None = None,
    register: bool = False,
) -> CustomFamily:
    """Create a complete ``CustomFamily`` from a scalar JAX ``log_prob`` function.

    Only ``name`` and ``log_prob(y, *parameters)`` are required. First and
    second derivatives wrt every estimable parameter are generated via JAX AD,
    preserving full compatibility with ``RS``, ``CG``, ``MIXED``, ``RS_JAX``,
    ``LBFGS``, ``JOINT``, and batched ``jax.vmap`` fitting.
    """
    if not str(name).strip():
        raise ValueError("Custom family name must be a non-empty string")
    param_tuple = tuple(str(p) for p in parameters)
    if not param_tuple:
        raise ValueError("parameters must contain at least one parameter name")
    if hessian_mode not in _VALID_HESSIAN_MODES:
        raise ValueError(
            f"hessian_mode must be one of {sorted(_VALID_HESSIAN_MODES)}, got {hessian_mode!r}"
        )

    fixed_tuple = tuple(str(p) for p in fixed_parameters) if fixed_parameters else None
    fixed_set = set(fixed_tuple or ())
    all_parameters = param_tuple + tuple(
        p for p in (fixed_tuple or ()) if p not in param_tuple
    )
    fixed_defaults = dict(fixed_parameter_defaults or {})
    estimable = tuple(p for p in all_parameters if p not in fixed_set)
    if not estimable:
        raise ValueError("Custom family must have at least one estimable parameter")

    scalar_log_prob = _normalize_scalar_log_prob(log_prob, all_parameters)
    link_names, link_functions, link_inverses, link_derivatives = _resolve_custom_links(
        all_parameters, fixed_set, links
    )

    _vmap_log_prob = jax.jit(
        jax.vmap(scalar_log_prob, in_axes=(0,) * (1 + len(all_parameters)))
    )

    def _scalar_g_dev_inc(y: Any, *param_vals: Any) -> jnp.ndarray:
        return -2.0 * scalar_log_prob(y, *param_vals)

    g_dev_inc_fn = _make_vectorized_caller(
        _scalar_g_dev_inc, all_parameters, fixed_defaults
    )

    def _d_fn(*args: Any, log: bool = False, **kwargs: Any) -> jnp.ndarray:
        raw = _unpack_call_args("y", all_parameters, fixed_defaults, args, kwargs)
        arrays = [jnp.asarray(v, dtype=jnp.float64) for v in raw]
        if all(arr.ndim == 0 for arr in arrays):
            val = scalar_log_prob(*arrays)
            return val if log else jnp.exp(val)
        broadcasted = jnp.broadcast_arrays(*arrays)
        target_shape = broadcasted[0].shape
        flat = [jnp.reshape(arr, (-1,)) for arr in broadcasted]
        lp = jnp.reshape(_vmap_log_prob(*flat), target_shape)
        return lp if log else jnp.exp(lp)

    score_map = dict(score_overrides or {})
    hess_map = dict(hessian_overrides or {})
    score_functions: dict[str, Callable[..., Any]] = {}
    hessian_functions: dict[str, Callable[..., Any]] = {}

    for idx, pname in enumerate(all_parameters):
        if pname in fixed_set:
            continue
        argnum = idx + 1
        _ad_score_scalar = jax.grad(scalar_log_prob, argnums=argnum)
        _ad_hess_scalar = jax.grad(_ad_score_scalar, argnums=argnum)

        if pname in score_map:
            score_functions[pname] = _wrap_user_derivative(
                score_map[pname], all_parameters, fixed_defaults
            )
        else:
            score_functions[pname] = _make_vectorized_caller(
                _ad_score_scalar, all_parameters, fixed_defaults
            )

        if pname in hess_map:
            hessian_functions[pname] = _wrap_user_derivative(
                hess_map[pname], all_parameters, fixed_defaults
            )
        elif hessian_mode == "observed":
            hessian_functions[pname] = _make_vectorized_caller(
                _ad_hess_scalar, all_parameters, fixed_defaults
            )
        elif hessian_mode == "scoring":

            def _scoring_scalar(
                y: Any,
                *pvals: Any,
                _sfn: Callable[..., jnp.ndarray] = _ad_score_scalar,
            ) -> jnp.ndarray:
                s = _sfn(y, *pvals)
                return -jnp.maximum(s * s, 1e-12)

            hessian_functions[pname] = _make_vectorized_caller(
                _scoring_scalar, all_parameters, fixed_defaults
            )
        else:  # "clamped"

            def _clamped_scalar(
                y: Any,
                *pvals: Any,
                _sfn: Callable[..., jnp.ndarray] = _ad_score_scalar,
                _hfn: Callable[..., jnp.ndarray] = _ad_hess_scalar,
            ) -> jnp.ndarray:
                h = _hfn(y, *pvals)
                s = _sfn(y, *pvals)
                fallback = -jnp.maximum(s * s, 1e-6)
                return jnp.where(jnp.isfinite(h) & (h < -1e-10), h, fallback)

            hessian_functions[pname] = _make_vectorized_caller(
                _clamped_scalar, all_parameters, fixed_defaults
            )

    p_fn = (
        _wrap_optional_distribution_fn(
            cdf, "q", all_parameters, fixed_defaults, is_cdf=True
        )
        if cdf is not None
        else None
    )
    q_fn = (
        _wrap_optional_distribution_fn(
            quantile, "p", all_parameters, fixed_defaults, is_quantile=True
        )
        if quantile is not None
        else None
    )

    fam = CustomFamily(
        name=str(name),
        parameters=all_parameters,
        g_dev_inc=g_dev_inc_fn,
        type=str(type_),
        links=link_names,
        link_functions=link_functions,
        link_inverses=link_inverses,
        link_derivatives=link_derivatives,
        score_functions=score_functions,
        hessian_functions=hessian_functions,
        fixed_parameters=fixed_tuple,
        fixed_parameter_defaults=fixed_defaults or None,
        d=_d_fn,
        p=p_fn,
        q=q_fn,
        r=sample,
        init_fn=init_fn,
        eta_bounds=dict(eta_bounds) if eta_bounds is not None else None,
        hessian_mode=hessian_mode,
        log_prob_fn=scalar_log_prob,
        score_override_map=score_map or None,
        hessian_override_map=hess_map or None,
    )
    if register:
        register_family(fam)
    return fam


class JAXDistribution:
    """Declarative base class for compact JAX-first custom GAMLSS distributions.

    Subclass this class, set ``name``, ``parameters``, optional ``links``,
    and define ``log_prob(y, ...)`` (plus optional ``cdf``, ``quantile``,
    ``init_params``, ``score_<param>``, ``hessian_<param>``). Calling
    ``MyDist()`` returns a ``CustomFamily`` (an instance of ``FamilyDefinition``).
    """

    name: str = ""
    parameters: Sequence[str] = ("mu", "sigma")
    links: Mapping[str, Any] | None = None
    type: str = "Continuous"
    hessian_mode: str = "clamped"
    eta_bounds: Mapping[str, tuple[float, float]] | None = None
    fixed_parameters: Sequence[str] | None = None
    fixed_parameter_defaults: Mapping[str, float] | None = None

    def __new__(cls, *, register: bool = False) -> CustomFamily:
        return cls.to_family(register=register)

    @classmethod
    def to_family(cls, *, register: bool = False) -> CustomFamily:
        """Build a ``CustomFamily`` from the subclass specification."""
        log_prob_fn = getattr(cls, "log_prob", None)
        if not callable(log_prob_fn):
            raise TypeError(
                f"{cls.__name__} must define a callable 'log_prob(y, ...)' method"
            )
        fam_name = cls.name or cls.__name__
        score_overrides: dict[str, Callable[..., Any]] = {}
        hessian_overrides: dict[str, Callable[..., Any]] = {}
        explicit_scores = getattr(cls, "score_overrides", None)
        if explicit_scores:
            score_overrides.update(explicit_scores)
        explicit_hess = getattr(cls, "hessian_overrides", None)
        if explicit_hess:
            hessian_overrides.update(explicit_hess)
        for pname in cls.parameters:
            s_method = getattr(cls, f"score_{pname}", None)
            if callable(s_method):
                score_overrides[pname] = s_method
            h_method = getattr(cls, f"hessian_{pname}", None)
            if callable(h_method):
                hessian_overrides[pname] = h_method

        return make_custom_family(
            name=fam_name,
            log_prob=log_prob_fn,
            parameters=tuple(cls.parameters),
            links=cls.links,
            type_=cls.type,
            hessian_mode=cls.hessian_mode,
            score_overrides=score_overrides or None,
            hessian_overrides=hessian_overrides or None,
            cdf=getattr(cls, "cdf", None),
            quantile=getattr(cls, "quantile", None),
            sample=getattr(cls, "sample", None),
            init_fn=getattr(cls, "init_params", None),
            eta_bounds=cls.eta_bounds,
            fixed_parameters=cls.fixed_parameters,
            fixed_parameter_defaults=cls.fixed_parameter_defaults,
            register=register,
        )

    @classmethod
    def register(cls) -> CustomFamily:
        """Instantiate and register this distribution family globally."""
        return cls.to_family(register=True)


def register_family(
    name_or_family: str | FamilyDefinition | type[JAXDistribution],
    factory: Callable[[], FamilyDefinition] | FamilyDefinition | None = None,
    *,
    register_jax: bool = True,
) -> FamilyDefinition | None:
    """Register a custom family globally for string lookup and ``RS_JAX``.

    Supports:
    - ``register_family(fam)``
    - ``register_family(MyJAXDistSubclass)``
    - ``register_family("NAME", lambda: make_custom_family(...))``
    - ``register_family("NAME", fam)``
    """
    from .distribution_registry import register as _reg_family
    from .algorithms.jax_family_specs import family_to_jax_spec, register_jax_spec

    instance: FamilyDefinition | None = None
    if factory is None:
        if isinstance(name_or_family, type) and issubclass(
            name_or_family, JAXDistribution
        ):
            instance = name_or_family.to_family(register=False)
            reg_name = instance.name

            def builder(inst=instance):
                return inst

        elif isinstance(name_or_family, FamilyDefinition):
            instance = name_or_family
            reg_name = instance.name

            def builder(inst=instance):
                return inst

        else:
            raise TypeError(
                "register_family(obj) expects a FamilyDefinition or JAXDistribution subclass, "
                "or pass (name, factory)"
            )
    else:
        reg_name = str(name_or_family)
        if isinstance(factory, FamilyDefinition):
            instance = factory

            def builder(inst=factory):
                return inst

        elif isinstance(factory, type) and issubclass(factory, JAXDistribution):
            instance = factory.to_family(register=False)

            def builder(inst=instance):
                return inst

        elif callable(factory):
            builder = factory
        else:
            raise TypeError(
                "factory must be a FamilyDefinition, JAXDistribution subclass, or callable"
            )

    key = reg_name.upper()
    _reg_family(key, builder)
    if register_jax:
        if instance is not None:
            register_jax_spec(key, lambda inst=instance: family_to_jax_spec(inst))
        else:
            register_jax_spec(key, lambda b=builder: family_to_jax_spec(b()))
    return instance


def unregister_family(name: str) -> None:
    """Remove a registered distribution family from both registries."""
    from .distribution_registry import unregister as _unreg_family
    from .algorithms.jax_family_specs import unregister_jax_spec

    key = str(name).upper()
    _unreg_family(key)
    unregister_jax_spec(key)


__all__ = [
    "CustomFamily",
    "JAXDistribution",
    "make_custom_family",
    "register_family",
    "unregister_family",
]
