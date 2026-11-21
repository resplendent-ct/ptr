"""Source-fitted, single-snapshot readout. Bundled into the frozen predictor for A/C."""

import numpy as np

KINETIC_ROUTES = ("gas_dynamics", "gas_kinetics", "gas_pair_kinetics")
GAS_ROUTES = ("gas_absolute", "gas_relative", *KINETIC_ROUTES)
ENGINE_ROUTES = ("engine_global", "engine_regime", "engine_residual")
SENSOR_FORMAT = "ptr.sensor-readout.v1"


def _distance(x, centers):
    return np.maximum((x * x).sum(1)[:, None] + (centers * centers).sum(1) - 2 * x @ centers.T, 0.0)


def _scale(x):
    mean = x.mean(0)
    std = x.std(0)
    return mean, np.where(std > 1e-10 * np.maximum(1, np.abs(mean)), std, 1.0)


def gas_signal(x, route):
    measured = np.log(np.maximum(np.abs(x), 1e-6)).reshape(len(x), 16, 8)
    if route == "gas_relative":
        measured = measured - measured.mean(axis=1, keepdims=True)
    if route in KINETIC_ROUTES:
        dynamics = measured[:, :, 2:]
        measured = dynamics if route == "gas_dynamics" else dynamics - measured[:, :, :1]
    return measured.reshape(len(x), -1)


def _coordinates(x, h):
    route = h["route"]
    if route in GAS_ROUTES:
        return np.clip((gas_signal(x, route) - h["mean"]) / h["scale"], -10, 10)
    settings = (x[:, h["settings"]] - h["setting_mean"]) / h["setting_scale"]
    group = _distance(settings, h["regimes"]).argmin(1)
    local = np.zeros_like(group) if route == "engine_global" else group
    z = (x[:, h["sensors"]] - h["mean"][local]) / h["scale"][local]
    return np.column_stack((np.clip(z, -10, 10), np.eye(6)[group]))


def _design(z, h):
    kernel = np.exp(-_distance(z, h["centers"]) / z.shape[1])
    if h["route"] in GAS_ROUTES:
        return kernel
    return np.column_stack((kernel, z, z[:, :21] ** 2, np.ones(len(z))))


def fit_sensor_readout(model, x, y, route, seed):
    h = {"route": route}
    if route in GAS_ROUTES:
        h["mean"], h["scale"] = _scale(gas_signal(x, route))
        limit = 512
    else:
        from harness_c_v6.features import fit_conditions

        paths = model.meta.get("raw_paths", model.meta["paths"])
        s = fit_conditions(x, paths)
        h.update(
            settings=s["setting_indices"],
            sensors=s["sensor_indices"],
            regimes=np.array(s["centers"]),
            setting_mean=np.array(s["setting_mean"]),
            setting_scale=np.array(s["setting_scale"]),
        )
        if route != "engine_global":
            h["mean"], h["scale"] = np.array(s["sensor_mean"]), np.array(s["sensor_scale"])
        else:
            mean, std = _scale(x[:, h["sensors"]])
            h["mean"], h["scale"] = mean[None, :], std[None, :]
        limit = 192
    z = _coordinates(x, h)
    indices = (
        np.arange(len(z))
        if len(z) <= limit
        else np.random.default_rng(seed).choice(len(z), limit, replace=False)
    )
    h["centers"] = z[indices]
    gas = route in GAS_ROUTES
    target = (
        np.eye(len(model.meta["classes"]))[y]
        if gas
        else ((y - model.meta["target_mean"]) / model.meta["target_scale"])[:, None]
    )
    if route == "engine_residual":
        target = ((y - model.predict_backbone(x)) / model.meta["target_scale"])[:, None]
    if route in KINETIC_ROUTES:
        labels = y[indices]
        distances = _distance(h["centers"], h["centers"])
        distances[labels[:, None] != labels[None, :]] = np.inf
        np.fill_diagonal(distances, np.inf)
        if np.any(np.bincount(labels, minlength=target.shape[1]) < 4):
            raise ValueError("The gas neighbour head needs four source references per class")
        h["temperature"] = max(float(np.median(np.partition(distances, 2, axis=1)[:, 2])), 1e-8)
        h["labels"] = labels
    elif gas and len(indices) == len(x):
        kernel = _design(z, h)
        h["coefficients"] = np.linalg.solve(kernel + 0.1 * np.eye(len(z)), target)
    else:
        columns = len(indices) if gas else len(indices) + 27 + 21 + 1
        gram = 0.1 * _design(h["centers"], h) if gas else np.eye(columns)
        gram.flat[:: columns + 1] += 1e-8
        rhs = np.zeros((columns, target.shape[1]))
        for i in range(0, len(x), 2048):
            features = _design(z[i : i + 2048], h)
            gram += features.T @ features
            rhs += features.T @ target[i : i + 2048]
        h["coefficients"] = np.linalg.solve(gram, rhs)
    model.meta["sensor_readout"] = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in h.items()}
    model.validate()


class SensorReadoutMixin:
    def _readout(self):
        h = self.meta["sensor_readout"]
        cache = getattr(self, "_sensor_cache", None)
        if cache is not None and cache[0] is h:
            return cache[1]
        route = h["route"]
        gas = self.meta["task"] == "classification"
        if route not in (GAS_ROUTES if gas else ENGINE_ROUTES):
            raise ValueError("Readout route differs from task")
        n = len(h["centers"])
        if not 1 <= n <= (512 if gas else 192):
            raise ValueError("Invalid source landmark count")
        if gas:
            dim = 96 if route in KINETIC_ROUTES else 128
            shapes = {
                "mean": (dim,),
                "scale": (dim,),
                "centers": (n, dim),
            }
            if route in KINETIC_ROUTES:
                labels = h["labels"]
                if (
                    not np.isfinite(h["temperature"])
                    or h["temperature"] <= 0
                    or len(labels) != n
                    or any(type(k) is not int or not 0 <= k < len(self.meta["classes"]) for k in labels)
                    or any(labels.count(k) < 4 for k in range(len(self.meta["classes"])))
                ):
                    raise ValueError("Invalid gas source references")
                shapes["labels"] = (n,)
            else:
                shapes["coefficients"] = (n, len(self.meta["classes"]))
        else:
            scales = (1 if route == "engine_global" else 6, 21)
            shapes = {
                "mean": scales,
                "scale": scales,
                "setting_mean": (3,),
                "setting_scale": (3,),
                "regimes": (6, 3),
                "centers": (n, 27),
                "coefficients": (n + 49, 1),
            }
            if (
                len(h["settings"]) != 3
                or len(h["sensors"]) != 21
                or any(type(i) is not int for i in h["settings"] + h["sensors"])
                or sorted(h["settings"] + h["sensors"]) != list(range(24))
            ):
                raise ValueError("Invalid engine feature ordering")
        compiled = dict(h)
        for key, shape in shapes.items():
            arr = np.asarray(h[key], dtype=float)
            if arr.shape != shape or not np.isfinite(arr).all() or ("scale" in key and (arr <= 0).any()):
                raise ValueError("Invalid sensor readout state")
            compiled[key] = arr
        self._sensor_cache = (h, compiled)
        return compiled

    def validate(self):
        # A distinct disk format prevents an older loader silently ignoring the fitted readout.
        if self.meta.get("format") == SENSOR_FORMAT:
            if "sensor_readout" not in self.meta:
                raise ValueError("Missing sensor readout")
            self.meta["format"] = self.meta["backbone_format"]
            try:
                super().validate()
            finally:
                self.meta["format"] = SENSOR_FORMAT
        else:
            super().validate()
        if "sensor_readout" in self.meta:
            self._readout()

    @classmethod
    def load(cls, path):
        model = super().load(path)
        if model.meta["format"] == SENSOR_FORMAT:
            model.meta["format"] = model.meta.pop("backbone_format")
        return model

    def save(self, path):
        if "sensor_readout" not in self.meta:
            return super().save(path)
        original = self.meta
        self.meta = original | {"format": SENSOR_FORMAT, "backbone_format": original["format"]}
        try:
            super().save(path)
        finally:
            self.meta = original

    def predict_backbone(self, x):
        return super().predict(x)

    def predict(self, x):
        base = self.predict_backbone(x)
        if "sensor_readout" not in self.meta:
            return base
        h = self._readout()
        outputs = []
        for i in range(0, len(x), 2048):
            z = _coordinates(x[i : i + 2048], h)
            if h["route"] in KINETIC_ROUTES:
                dist = _distance(z, h["centers"])
                nearest = np.column_stack(
                    [
                        np.partition(dist[:, h["labels"] == k], 2, axis=1)[:, :3].mean(1)
                        for k in range(len(self.meta["classes"]))
                    ]
                )
                outputs.append(np.exp(-(nearest - nearest.min(1, keepdims=True)) / h["temperature"]))
            else:
                outputs.append(_design(z, h) @ h["coefficients"])
        out = np.concatenate(outputs)
        if h["route"] in GAS_ROUTES:
            p = np.maximum(out, 1e-6)
            p /= p.sum(1, keepdims=True)
            if h["route"] == "gas_pair_kinetics":
                pair = [self.meta["classes"].index(k) for k in ("Ethanol", "Acetaldehyde")]
                rows = np.flatnonzero(np.isin(base.argmax(1), pair))
                selected = np.ix_(rows, pair)
                prior = base[selected]
                evidence = p[selected]
                result = base.copy()
                result[selected] = 0.2 * prior + 0.8 * prior.sum(1, keepdims=True) * evidence / evidence.sum(
                    1, keepdims=True
                )
                return result
            return 0.2 * base + 0.8 * p
        if h["route"] == "engine_residual":
            return np.maximum(0, base + 0.8 * out[:, 0] * self.meta["target_scale"])
        return np.maximum(
            0, 0.2 * base + 0.8 * (out[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])
        )
