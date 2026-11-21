"""Stable SwanLab groups; experiment names retain stage and parameter details."""
from copy import deepcopy


def canonical_profile(profile):
    if profile in {"A-Harness", "B-Harness", "C-Harness"}:
        return profile
    if profile in {"A", "B", "C"}:
        return profile
    if profile.startswith(("A-", "B-", "C-")):
        return profile[0] + "-Tuning"
    if profile.startswith("Qwen-LoRA"):
        return "Qwen-LoRA"
    if profile.startswith("Qwen-Policy"):
        return "Qwen-Policy"
    raise ValueError("Unrecognized SwanLab profile: " + str(profile))


def canonical_config(config):
    result = deepcopy(config)
    result["profile"] = canonical_profile(result["profile"])
    return result
