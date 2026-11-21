"""Source-fitted, single-snapshot readout. Bundled into the frozen predictor for A/C."""

import numpy as np

GAS_ROUTES = ("gas_absolute", "gas_relative")
ENGINE_ROUTES = ("engine_global", "engine_regime")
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
    return measured.reshape(len(x), 128)


def _coordinates(x, h):
    route = h["route"]
    if route in GAS_ROUTES:
        return np.clip((gas_signal(x, route) - h["mean"]) / h["scale"], -10, 10)
    settings = (x[:, h["settings"]] - h["setting_mean"]) / h["setting_scale"]
    group = _distance(settings, h["regimes"]).argmin(1)
    local = group if route == "engine_regime" else np.zeros_like(group)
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
        if route == "engine_regime":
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
    if gas and len(indices) == len(x):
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
            shapes = {
                "mean": (128,),
                "scale": (128,),
                "centers": (n, 128),
                "coefficients": (n, len(self.meta["classes"])),
            }
        else:
            scales = (6 if route == "engine_regime" else 1, 21)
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
        outputs = [
            _design(_coordinates(x[i : i + 2048], h), h) @ h["coefficients"] for i in range(0, len(x), 2048)
        ]
        out = np.concatenate(outputs)
        if h["route"] in GAS_ROUTES:
            p = np.maximum(out, 1e-6)
            p /= p.sum(1, keepdims=True)
            return 0.2 * base + 0.8 * p
        return np.maximum(
            0, 0.2 * base + 0.8 * (out[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])
        )
