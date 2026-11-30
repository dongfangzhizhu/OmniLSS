"""Deep GAMLSS implementation with MLP and TabularResNet backbones.

使用神经网络建模分布参数，这是 OmniLSS 超越 R gamlss 的创新功能。
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

_ACTIVATIONS: dict[str, Callable[[jnp.ndarray], jnp.ndarray]] = {
    "relu": nn.relu,
    "silu": nn.silu,
    "swish": nn.silu,
    "gelu": nn.gelu,
    "tanh": nn.tanh,
    "elu": nn.elu,
}


def _resolve_activation(activation: str | Callable) -> Callable:
    """Resolve activation name or callable into a Flax activation function."""
    if callable(activation):
        return activation
    key = str(activation).lower().strip()
    if key not in _ACTIVATIONS:
        raise ValueError(
            f"Unsupported activation {activation!r}; choose from {sorted(_ACTIVATIONS)}."
        )
    return _ACTIVATIONS[key]


def _safe_clip_eta_for_family(family: Any, param: str, eta: jnp.ndarray) -> jnp.ndarray:
    """Bound linear predictor before link inverse to prevent NaN/Inf overflow."""
    links = getattr(family, "links", None) or {}
    link_name = str(links.get(param, "identity")).lower().strip()
    if "identity" in link_name:
        return jnp.clip(eta, -1e6, 1e6)
    if (
        "logshiftto2" in link_name
        or link_name == "log"
        or "log" in link_name
        and "logit" not in link_name
        and "cloglog" not in link_name
    ):
        return jnp.clip(eta, -10.0, 10.0)
    if "logit" in link_name:
        return jnp.clip(eta, -12.0, 12.0)
    if "probit" in link_name:
        return jnp.clip(eta, -6.0, 6.0)
    if "cloglog" in link_name:
        return jnp.clip(eta, -10.0, 4.0)
    return jnp.clip(eta, -12.0, 12.0)


class TabularResNetBlock(nn.Module):
    """Pre-norm residual block for tabular distributional regression."""

    hidden_dim: int
    activation: Callable = nn.silu
    dropout_rate: float = 0.0
    use_layer_norm: bool = True

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        h = nn.LayerNorm()(x) if self.use_layer_norm else x
        h = nn.Dense(self.hidden_dim)(h)
        h = self.activation(h)
        if self.dropout_rate > 0:
            h = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(h)
        h = nn.Dense(self.hidden_dim)(h)
        if self.dropout_rate > 0:
            h = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(h)
        return x + h


class TabularResNet(nn.Module):
    """Gorishniy-style tabular ResNet with optional zero-initialized head."""

    hidden_dim: int = 64
    n_blocks: int = 2
    activation: Callable = nn.silu
    dropout_rate: float = 0.0
    use_layer_norm: bool = True
    zero_init_output: bool = False
    include_output_head: bool = True

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        h = nn.Dense(self.hidden_dim, name="input_proj")(x)
        for idx in range(max(1, int(self.n_blocks))):
            h = TabularResNetBlock(
                hidden_dim=self.hidden_dim,
                activation=self.activation,
                dropout_rate=self.dropout_rate,
                use_layer_norm=self.use_layer_norm,
                name=f"block_{idx}",
            )(h, training=training)
        if self.use_layer_norm:
            h = nn.LayerNorm(name="out_norm")(h)
        h = self.activation(h)
        if not self.include_output_head:
            return h
        if self.zero_init_output:
            head = nn.Dense(
                1,
                kernel_init=nn.initializers.zeros,
                bias_init=nn.initializers.zeros,
                name="output",
            )(h)
        else:
            head = nn.Dense(1, name="output")(h)
        return head.squeeze(-1)


class ParameterNetwork(nn.Module):
    """参数网络

    为单个分布参数建模的神经网络。
    """

    hidden_dims: Sequence[int] = (64, 32)
    activation: Callable = nn.relu
    use_batch_norm: bool = False
    dropout_rate: float = 0.0

    @nn.compact
    def __call__(self, x, training: bool = False):
        """前向传播"""
        act_fn = _resolve_activation(self.activation)
        for i, dim in enumerate(self.hidden_dims):
            x = nn.Dense(dim, name=f"dense_{i}")(x)

            if self.use_batch_norm:
                x = nn.BatchNorm(use_running_average=not training, name=f"bn_{i}")(x)

            x = act_fn(x)

            if self.dropout_rate > 0:
                x = nn.Dropout(rate=self.dropout_rate, deterministic=not training)(x)

        x = nn.Dense(1, name="output")(x)
        return x.squeeze(-1)


class DeepGAMLSS(nn.Module):
    """Deep GAMLSS model

    使用神经网络建模所有分布参数，支持 ``mlp`` 与 ``resnet`` 主干网络。
    """

    family: Any
    hidden_dims: Sequence[int] = (64, 32)
    activation: Callable | str = nn.relu
    use_batch_norm: bool = False
    dropout_rate: float = 0.0
    shared_layers: bool = False
    backbone: str = "mlp"

    def setup(self):
        """设置网络结构"""
        self.param_names = self.family.estimable_parameters
        self._act_fn = _resolve_activation(self.activation)
        bb = str(self.backbone).lower().strip()
        if bb not in ("mlp", "resnet"):
            raise ValueError(
                f"Unsupported backbone {self.backbone!r}; choose 'mlp' or 'resnet'."
            )

        if bb == "resnet":
            res_dim = int(self.hidden_dims[0]) if self.hidden_dims else 64
            res_blocks = max(1, len(self.hidden_dims))
            if self.shared_layers:
                self.shared_resnet = TabularResNet(
                    hidden_dim=res_dim,
                    n_blocks=res_blocks,
                    activation=self._act_fn,
                    dropout_rate=self.dropout_rate,
                    include_output_head=False,
                    name="shared_resnet",
                )
                self.param_heads = {
                    param: nn.Dense(1, name=f"head_{param}")
                    for param in self.param_names
                }
            else:
                self.param_networks = {
                    param: TabularResNet(
                        hidden_dim=res_dim,
                        n_blocks=res_blocks,
                        activation=self._act_fn,
                        dropout_rate=self.dropout_rate,
                        include_output_head=True,
                        name=f"resnet_{param}",
                    )
                    for param in self.param_names
                }
        else:
            if self.shared_layers:
                self.shared_dense_layers = [
                    nn.Dense(dim, name=f"shared_dense_{i}")
                    for i, dim in enumerate(self.hidden_dims)
                ]
                self.shared_bn_layers = (
                    [
                        nn.BatchNorm(name=f"shared_bn_{i}")
                        for i in range(len(self.hidden_dims))
                    ]
                    if self.use_batch_norm
                    else []
                )
                self.shared_dropout_layers = (
                    [
                        nn.Dropout(rate=self.dropout_rate, name=f"shared_drop_{i}")
                        for i in range(len(self.hidden_dims))
                    ]
                    if self.dropout_rate > 0
                    else []
                )
                self.param_heads = {
                    param: nn.Dense(1, name=f"head_{param}")
                    for param in self.param_names
                }
            else:
                self.param_networks = {
                    param: ParameterNetwork(
                        hidden_dims=self.hidden_dims,
                        activation=self._act_fn,
                        use_batch_norm=self.use_batch_norm,
                        dropout_rate=self.dropout_rate,
                    )
                    for param in self.param_names
                }

    def _safe_clip_eta(self, param: str, eta: jnp.ndarray) -> jnp.ndarray:
        """Bound linear predictor before link inverse to prevent NaN/Inf overflow."""
        return _safe_clip_eta_for_family(self.family, param, eta)

    def __call__(self, x, training: bool = False):
        """前向传播"""
        params = {}
        bb = str(self.backbone).lower().strip()

        if bb == "resnet":
            if self.shared_layers:
                h = self.shared_resnet(x, training=training)
                for param in self.param_names:
                    eta = self._safe_clip_eta(
                        param, self.param_heads[param](h).squeeze(-1)
                    )
                    params[param] = self.family.link_inverses[param](eta)
            else:
                for param in self.param_names:
                    eta = self._safe_clip_eta(
                        param, self.param_networks[param](x, training=training)
                    )
                    params[param] = self.family.link_inverses[param](eta)
            return params

        if self.shared_layers:
            h = x
            for idx, dense_layer in enumerate(self.shared_dense_layers):
                h = dense_layer(h)
                if self.use_batch_norm:
                    h = self.shared_bn_layers[idx](h, use_running_average=not training)
                h = self._act_fn(h)
                if self.dropout_rate > 0:
                    h = self.shared_dropout_layers[idx](h, deterministic=not training)
            for param in self.param_names:
                eta = self._safe_clip_eta(param, self.param_heads[param](h).squeeze(-1))
                params[param] = self.family.link_inverses[param](eta)
        else:
            for param in self.param_names:
                eta = self._safe_clip_eta(
                    param, self.param_networks[param](x, training=training)
                )
                params[param] = self.family.link_inverses[param](eta)

        return params


def fit_deep_gamlss(
    X: jnp.ndarray,
    y: jnp.ndarray,
    family: Any,
    hidden_dims: Sequence[int] = (64, 32),
    activation: Callable | str = nn.relu,
    use_batch_norm: bool = False,
    dropout_rate: float = 0.0,
    shared_layers: bool = False,
    learning_rate: float = 0.001,
    n_epochs: int = 100,
    batch_size: Optional[int] = None,
    validation_split: float = 0.0,
    early_stopping_patience: int = 10,
    verbose: bool = True,
    random_seed: int = 0,
    *,
    backbone: str = "mlp",
    weights: Optional[jnp.ndarray] = None,
    weight_decay: float = 0.0,
    use_cosine_schedule: bool = False,
    clip_grad_norm: float = 5.0,
    restore_best_weights: bool = True,
) -> Tuple[DeepGAMLSS, Any, Dict[str, list]]:
    """拟合 Deep GAMLSS 模型（支持 MLP / TabularResNet、AdamW、余弦退火、样本权重与最佳验证权重恢复）。"""
    X = jnp.asarray(X, dtype=jnp.float64)
    y = jnp.asarray(y, dtype=jnp.float64)
    n_samples = int(X.shape[0])

    if weights is None:
        w = jnp.ones(n_samples, dtype=jnp.float64)
    else:
        w = jnp.asarray(weights, dtype=jnp.float64)

    if validation_split > 0:
        n_val = max(1, int(n_samples * validation_split))
        n_train = n_samples - n_val
        key = jax.random.PRNGKey(random_seed)
        perm = jax.random.permutation(key, n_samples)
        X = X[perm]
        y = y[perm]
        w = w[perm]
        X_train, X_val = X[:n_train], X[n_train:]
        y_train, y_val = y[:n_train], y[n_train:]
        w_train, w_val = w[:n_train], w[n_train:]
    else:
        X_train, y_train, w_train = X, y, w
        X_val, y_val, w_val = None, None, None

    model = DeepGAMLSS(
        family=family,
        hidden_dims=hidden_dims,
        activation=activation,
        use_batch_norm=use_batch_norm,
        dropout_rate=dropout_rate,
        shared_layers=shared_layers,
        backbone=backbone,
    )

    fixed_family_defaults: dict[str, Any] = {}
    for fp in getattr(family, "fixed_parameters", ()) or ():
        if hasattr(family, fp):
            val = getattr(family, fp)
            if val is not None:
                fixed_family_defaults[fp] = val

    key = jax.random.PRNGKey(random_seed)
    init_key, loop_key = jax.random.split(key)
    if dropout_rate > 0:
        init_rngs: Any = {
            "params": init_key,
            "dropout": jax.random.fold_in(init_key, 1),
        }
        variables = model.init(init_rngs, X_train[:1], training=True)
    else:
        variables = model.init(init_key, X_train[:1], training=False)

    steps_per_epoch = (
        1
        if batch_size is None
        else max(1, int(np.ceil(len(X_train) / max(1, int(batch_size)))))
    )
    total_steps = max(2, int(n_epochs) * steps_per_epoch)
    lr_arg: Any = (
        optax.cosine_decay_schedule(
            init_value=learning_rate, decay_steps=total_steps, alpha=0.05
        )
        if use_cosine_schedule and n_epochs > 0
        else learning_rate
    )
    base_opt = (
        optax.adamw(learning_rate=lr_arg, weight_decay=float(weight_decay))
        if weight_decay > 0.0
        else optax.adam(learning_rate=lr_arg)
    )
    optimizer = optax.chain(optax.clip_by_global_norm(clip_grad_norm), base_opt)
    opt_state = optimizer.init(variables["params"])

    def loss_with_state(
        param_weights, batch_stats, X_b, y_b, w_b, dropout_key, is_training: bool
    ):
        vars_in: dict[str, Any] = {"params": param_weights}
        if batch_stats is not None:
            vars_in["batch_stats"] = batch_stats
        apply_kwargs: dict[str, Any] = {"training": is_training}
        if is_training and dropout_rate > 0 and dropout_key is not None:
            apply_kwargs["rngs"] = {"dropout": dropout_key}
        if use_batch_norm and is_training:
            pred_params, updates = model.apply(
                vars_in, X_b, mutable=["batch_stats"], **apply_kwargs
            )
            new_batch_stats = updates.get("batch_stats")
        else:
            pred_params = model.apply(vars_in, X_b, **apply_kwargs)
            new_batch_stats = batch_stats
        nll_kwargs = {**fixed_family_defaults, **pred_params}
        log_lik = family.d(x=y_b, log=True, **nll_kwargs)  # type: ignore[arg-type]
        w_pos = jnp.maximum(w_b, 0.0)
        nll = -jnp.sum(w_pos * log_lik) / jnp.maximum(jnp.sum(w_pos), 1e-12)
        return nll, new_batch_stats

    @jax.jit
    def train_step(vars_in, opt_state, X_batch, y_batch, w_batch, dropout_key):
        batch_stats = vars_in.get("batch_stats")
        (loss, new_bs), grads = jax.value_and_grad(loss_with_state, has_aux=True)(
            vars_in["params"],
            batch_stats,
            X_batch,
            y_batch,
            w_batch,
            dropout_key,
            True,
        )
        updates, new_opt_state = optimizer.update(grads, opt_state, vars_in["params"])
        new_weights = optax.apply_updates(vars_in["params"], updates)
        new_vars: dict[str, Any] = {"params": new_weights}
        if new_bs is not None:
            new_vars["batch_stats"] = new_bs
        return new_vars, new_opt_state, loss

    @jax.jit
    def eval_loss(vars_in, X_b, y_b, w_b):
        loss, _ = loss_with_state(
            vars_in["params"], vars_in.get("batch_stats"), X_b, y_b, w_b, None, False
        )
        return loss

    history = {"loss": [], "val_loss": []}
    best_val_loss = float("inf")
    best_params: Any = None
    patience_counter = 0
    val_loss = float("inf")

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"训练 Deep GAMLSS ({backbone})")
        print(f"{'=' * 70}")
        print(f"模型: {family.name}")
        print(
            f"样本数: {n_samples} (训练: {len(X_train)}, 验证: {len(X_val) if X_val is not None else 0})"
        )
        print(f"特征数: {X.shape[1]}")
        print(f"隐藏层: {hidden_dims}")
        print(f"学习率: {learning_rate}")
        print(f"批大小: {batch_size if batch_size else '全批次'}")
        print(f"{'=' * 70}\n")

    params = variables
    for epoch in range(n_epochs):
        loop_key, epoch_key = jax.random.split(loop_key)
        if batch_size is None:
            loop_key, step_key = jax.random.split(loop_key)
            params, opt_state, train_loss = train_step(
                params, opt_state, X_train, y_train, w_train, step_key
            )
        else:
            perm = jax.random.permutation(epoch_key, len(X_train))
            X_shuf = X_train[perm]
            y_shuf = y_train[perm]
            w_shuf = w_train[perm]
            n_batches = int(np.ceil(len(X_train) / batch_size))
            epoch_losses = []

            for i in range(n_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(X_train))
                loop_key, step_key = jax.random.split(loop_key)
                params, opt_state, batch_loss = train_step(
                    params,
                    opt_state,
                    X_shuf[start_idx:end_idx],
                    y_shuf[start_idx:end_idx],
                    w_shuf[start_idx:end_idx],
                    step_key,
                )
                epoch_losses.append(batch_loss)

            train_loss = jnp.mean(jnp.array(epoch_losses))

        train_loss_val = float(train_loss)
        history["loss"].append(train_loss_val)
        if not np.isfinite(train_loss_val):
            break

        if X_val is not None and y_val is not None and w_val is not None:
            val_loss = float(eval_loss(params, X_val, y_val, w_val))
            history["val_loss"].append(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_params = jax.tree_util.tree_map(jnp.array, params)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= early_stopping_patience:
                    if verbose:
                        print(f"\n早停于 epoch {epoch + 1}")
                    break

        if verbose and (epoch + 1) % 10 == 0:
            if X_val is not None:
                print(
                    f"Epoch {epoch + 1:4d}/{n_epochs}: "
                    f"Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}"
                )
            else:
                print(f"Epoch {epoch + 1:4d}/{n_epochs}: Loss = {train_loss:.4f}")

    if restore_best_weights and best_params is not None:
        params = best_params

    if verbose:
        print(f"\n{'=' * 70}")
        print("训练完成")
        print(f"{'=' * 70}\n")

    return model, params, history


def predict_deep_gamlss(model: DeepGAMLSS, params: Dict, X: jnp.ndarray) -> Any:
    """使用 Deep GAMLSS 模型进行预测"""
    X = jnp.array(X)
    return model.apply(params, X, training=False)


__all__ = [
    "DeepGAMLSS",
    "ParameterNetwork",
    "TabularResNet",
    "TabularResNetBlock",
    "_resolve_activation",
    "_safe_clip_eta_for_family",
    "fit_deep_gamlss",
    "predict_deep_gamlss",
]
