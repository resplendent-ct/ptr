"""Small NumPy MLP + Adam. Checkpoints preserve every state needed to resume."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import zipfile

_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_THREADS)
import numpy as np

PARAMETERS = ("w1", "b1", "w2", "b2")
AUX_PARAMETERS = ("aux_w", "aux_b")
FORMAT = "contest.cpu-mlp.v1"
FEATURE_FORMAT = "contest.cpu-routed-feature-mlp.v1"
RBF_FORMAT = "contest.cpu-rbf-residual-mlp.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


class Model:
    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
        if x.ndim != 2 or x.shape[1] != len(paths):
            raise ValueError("feature schema mismatch")
        output = len(classes) if task == "classification" else 1
        if task == "classification" and (len(classes) < 2 or len(set(classes)) != len(classes)):
            raise ValueError("classification needs distinct classes")
        count = x.shape[1] * hidden + hidden + hidden * output + output
        if count >= 100000:
            raise ValueError("reference baseline must have fewer than 100,000 parameters")
        rng = np.random.default_rng(seed)
        self.params = {"w1": rng.normal(0, math.sqrt(1 / x.shape[1]), (x.shape[1], hidden)),
                       "b1": np.zeros(hidden), "w2": rng.normal(0, math.sqrt(1 / hidden), (hidden, output)),
                       "b2": np.zeros(output)}
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
        self.validate()

    def validate(self):
        from stage_recovery import validate as validate_alignment
        validate_alignment(self)
        from numeric_runtime import clear
        clear()
        m = self.meta
        if m.get("format") not in (FORMAT,FEATURE_FORMAT,RBF_FORMAT) or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(m.get(name)) is not int or m[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= m["hidden"] <= 128 or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= m["seed"] < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        if not isinstance(m.get("paths"), list) or not 1 <= len(m["paths"]) <= 4096 or any(not isinstance(p, str) for p in m["paths"]) or len(set(m["paths"])) != len(m["paths"]):
            raise ValueError("invalid checkpoint feature schema")
        classes = m.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        input_size, hidden = len(m["paths"]), m["hidden"]
        if "feature_transform" in m:
            raw = m.get("raw_paths")
            if not isinstance(raw,list) or m['format'] not in (FEATURE_FORMAT,RBF_FORMAT):raise ValueError('feature format differs')
            if m['feature_transform']=='raw_plus_signed_log':expected=raw+['signed_log::'+p for p in raw]
            elif m['feature_transform']=='raw_log_physics':
                try:from .features import physics_schema
                except ImportError:from features import physics_schema
                if m['physics_state']!=physics_schema(raw):raise ValueError('physics feature schema differs')
                expected=raw+['signed_log::'+p for p in raw]+['physics::'+str(i) for i in range(24)]
            elif m['feature_transform']=='condition_sensors':
                try:from .features import validate_state
                except ImportError:from features import validate_state
                validate_state(m['condition_state']);expected=raw+['condition::'+str(i) for i in range(27)]
            else:raise ValueError('unsupported features')
            if m['paths']!=expected:raise ValueError('feature schema differs')
        elif m['format']!=FORMAT:raise ValueError('missing feature state')
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        parameters = PARAMETERS
        if m.get('auxiliary_stage'):
            if m['auxiliary_stage'] != 'source_fraction_loglife_v1' or type(m.get('auxiliary_steps')) is not int or m['auxiliary_steps'] < 0:
                raise ValueError('invalid auxiliary state')
            shapes.update(aux_w=(hidden,2),aux_b=(2,));parameters += AUX_PARAMETERS
        if m.get('rbf_state'):
            try:from .rbf import validate_state
            except ImportError:from rbf import validate_state
            validate_state(m['rbf_state'],input_size)
            if m['format']!=RBF_FORMAT or any(type(m.get(k)) is not int or m[k]<0 for k in ('rbf_steps','backbone_steps')):raise ValueError('invalid residual state')
            shapes['rbf_w']=(len(m['rbf_state']['centers']),1);parameters+=('rbf_w',)
        elif m['format']==RBF_FORMAT:raise ValueError('missing residual gates')
        if m.get('residual_branch'):
            from residual_branch import validate
            size = validate(m['residual_branch'], len(m.get('raw_paths', m['paths'])), classes)
            shapes['residual_w'] = (size, output); parameters += ('residual_w',)
        if m.get('source_polynomial'):
            if m['task'] != 'regression' or len(m.get('raw_paths',m['paths'])) != 34:raise ValueError('Polynomial task mismatch')
            from source_polynomial import validate
            shapes['poly_w'] = (validate(m['source_polynomial'], input_size), 1); parameters += ('poly_w',)
        if m.get('source_quantile_trees'):
            from source_quantile_trees import validate
            if m['task']!='regression' or len(m.get('raw_paths',m['paths']))!=34:raise ValueError('Tree task mismatch')
            if 'quantile_values' not in self.params:raise ValueError('Missing tree values')
            shapes['quantile_values']=(validate(m['source_quantile_trees'],input_size,self.params['quantile_values']),);parameters+=('quantile_values',)
        if m.get('source_spectral_mix'):
            from source_spectral_mix import validate,NAMES
            shapes.update(validate(self));parameters+=NAMES
        if m.get('source_energy_correction'):
            from source_energy_correction import validate,NAME
            shapes.update(validate(self));parameters+=(NAME,)
        if m.get('source_life_risk'):
            from source_life_risk import validate,NAMES
            shapes.update(validate(self));parameters+=NAMES
        if m.get('source_rmse_kernel'):
            from source_rmse_kernel import validate,NAMES
            shapes.update(validate(self));parameters+=NAMES
        if m.get('source_score_reference'):
            from source_score_expert import validate_reference,REFERENCE_NAMES
            shapes.update(validate_reference(self));parameters+=REFERENCE_NAMES
        if m.get('source_score_expert'):
            from source_score_expert import validate,NAMES
            shapes.update(validate(self));parameters+=NAMES
        if m.get('source_denoising'):
            from source_denoising import validate
            validate(self)
        if m.get('source_risk_envelope'):
            from source_risk_envelope import validate,NAME
            shapes.update(validate(self));parameters+=(NAME,)
        for group in (self.params, self.first, self.second):
            if set(group) != set(parameters):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                if group[name].shape != shape or group[name].dtype != np.dtype("float64") or not np.all(np.isfinite(group[name])):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != m["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")

    def normalized(self, x):
        if self.meta.get("feature_transform"):
            if x.ndim != 2 or x.shape[1] != len(self.meta["raw_paths"]):
                raise ValueError("raw input schema mismatch")
            try:from .features import extra_features
            except ImportError:from features import extra_features
            x = np.concatenate([x,extra_features(x,self.meta['feature_transform'],self.meta.get('condition_state',self.meta.get('physics_state')))],axis=1)
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        return np.clip((x - self.mean) / self.scale, -10, 10)

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        z=hidden @ self.params["w2"] + self.params["b2"]
        if self.meta.get('rbf_state'):
            try:from .rbf import gates
            except ImportError:from rbf import gates
            z+=gates(x,self.meta['rbf_state'])@self.params['rbf_w']
        return hidden,z

    def fit(self, x, y, epochs):
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        x = self.normalized(x)
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            target = (y - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = y
        epoch_losses = []
        for _ in range(epochs):
            # Epoch-indexed shuffling makes split/resumed execution reproduce a continuous run.
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                hidden, logits = self.forward(batch)
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.log(np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300)).sum())
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    delta /= len(indices)
                else:
                    error = logits[:, 0] - expected
                    loss_sum += float(np.sum(error ** 2))
                    delta = (2 * error / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = .9 * self.first[name] + .1 * gradient
                    self.second[name] = .999 * self.second[name] + .001 * gradient ** 2
                    first = self.first[name] / (1 - .9 ** self.meta["steps"])
                    second = self.second[name] / (1 - .999 ** self.meta["steps"])
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        self.validate()
        return epoch_losses

    def predict(self, x):
        from stage_recovery import predict
        return predict(self,x)

    def _predict_native(self, x):
        result = self._predict_without_score_expert(x)
        if self.meta.get('source_score_expert'):
            from source_score_expert import combine
            result=combine(self,x,result)
        return result

    def _predict_without_score_expert(self, x):
        normalized=self.normalized(x)
        _, logits = self.forward(normalized)
        if self.meta.get('residual_branch'):
            from residual_branch import features, output_and_derivative
            state = self.meta['residual_branch']
            logits += output_and_derivative(features(x, state) @ self.params['residual_w'], state)[0]
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        result = np.maximum(0, logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])
        if self.meta.get('source_polynomial'):
            from source_polynomial import combine
            result = combine(self, x, result)
        if self.meta.get('source_quantile_trees'):
            from source_quantile_trees import combine
            result = combine(self,x,result,normalized)
        if self.meta.get('source_spectral_mix'):
            from source_spectral_mix import combine
            result=combine(self,x,result,normalized)
        if self.meta.get('source_energy_correction'):
            from source_energy_correction import combine
            result=combine(self,x,result)
        if self.meta.get('source_life_risk'):
            from source_life_risk import combine
            result=combine(self,x,result)
        if self.meta.get('source_risk_envelope'):
            from source_risk_envelope import combine
            result=combine(self,x,result)
        if self.meta.get('source_rmse_kernel'):
            from source_rmse_kernel import combine
            result=combine(self,x,result)
        return result

    def save(self, path):
        self.validate()
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale,
                  "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))}
        # Fixed ZIP metadata avoids changing the identity solely because of wall-clock time.
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
        auxiliary = {*AUX_PARAMETERS, *("adam_first_" + k for k in AUX_PARAMETERS), *("adam_second_" + k for k in AUX_PARAMETERS)}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            parameters = PARAMETERS
            if 'aux_w.npy' in names:expected |= auxiliary;parameters += AUX_PARAMETERS
            if 'residual_w.npy' in names:expected |= {'residual_w','adam_first_residual_w','adam_second_residual_w'};parameters+=('residual_w',)
            if 'poly_w.npy' in names:expected |= {'poly_w','adam_first_poly_w','adam_second_poly_w'};parameters+=('poly_w',)
            if 'quantile_values.npy' in names:expected |= {'quantile_values','adam_first_quantile_values','adam_second_quantile_values'};parameters+=('quantile_values',)
            if 'spectral_centers.npy' in names:
                from source_spectral_mix import NAMES
                for key in NAMES:expected|={key,'adam_first_'+key,'adam_second_'+key};parameters+=(key,)
            if 'energy_poly_coef.npy' in names:
                from source_energy_correction import NAME
                expected|={NAME,'adam_first_'+NAME,'adam_second_'+NAME};parameters+=(NAME,)
            if 'risk_linear.npy' in names:
                from source_life_risk import NAMES
                for key in NAMES:expected|={key,'adam_first_'+key,'adam_second_'+key};parameters+=(key,)
            if 'envelope_values.npy' in names:
                from source_risk_envelope import NAME
                expected|={NAME,'adam_first_'+NAME,'adam_second_'+NAME};parameters+=(NAME,)
            if 'rmse_centers.npy' in names:
                from source_rmse_kernel import NAMES
                for key in NAMES:expected|={key,'adam_first_'+key,'adam_second_'+key};parameters+=(key,)
            if 'score_reference_w1.npy' in names:
                from source_score_expert import REFERENCE_NAMES
                for key in REFERENCE_NAMES:expected|={key,'adam_first_'+key,'adam_second_'+key};parameters+=(key,)
            if 'score_expert_values.npy' in names:
                from source_score_expert import NAMES
                for key in NAMES:expected|={key,'adam_first_'+key,'adam_second_'+key};parameters+=(key,)
            if 'rbf_w.npy' in names:expected |= {'rbf_w','adam_first_rbf_w','adam_second_rbf_w'};parameters+=('rbf_w',)
            if len(names) != len(expected) or set(names) != {name + ".npy" for name in expected} or sum(e.file_size for e in archive.infolist()) > MAX_CHECKPOINT_BYTES:
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            model = cls.__new__(cls)
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind not in ("U", "S"):
                raise ValueError("invalid checkpoint metadata")
            model.meta = json.loads(metadata.item().decode("utf-8") if metadata.dtype.kind == "S" else str(metadata))
            model.params = {k: arrays[k].copy() for k in parameters}
            model.first = {k: arrays["adam_first_" + k].copy() for k in parameters}
            model.second = {k: arrays["adam_second_" + k].copy() for k in parameters}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
