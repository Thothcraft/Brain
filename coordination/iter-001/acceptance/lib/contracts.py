import json

import jsonschema
import yaml

from lib.paths import CONTRACTS


def schema(name: str) -> dict:
    return json.loads((CONTRACTS / "schemas" / f"{name}.schema.json").read_text())


def omi_schema(name: str) -> dict:
    return json.loads((CONTRACTS / "omi-compat" / f"{name}.schema.json").read_text())


def fixture(name: str):
    return json.loads((CONTRACTS / "fixtures" / name).read_text())


def validate(instance, sch: dict):
    resolver_store = {}
    files = {p.name: json.loads(p.read_text()) for p in (CONTRACTS / "schemas").glob("*.json")}
    dirs = {""} | {d["$id"].rsplit("/", 1)[0] + "/" for d in files.values() if "/" in d.get("$id", "")}
    for name, d in files.items():
        if "$id" in d:
            resolver_store[d["$id"]] = d
        for base in dirs:
            resolver_store[f"{base}{name}"] = d
            resolver_store[f"file://{CONTRACTS / 'schemas'}/{base}{name}"] = d
    resolver = jsonschema.RefResolver(base_uri=f"file://{CONTRACTS / 'schemas'}/", referrer=sch, store=resolver_store)
    jsonschema.Draft202012Validator(sch, resolver=resolver).validate(instance)


def route_matrix() -> list:
    return yaml.safe_load((CONTRACTS / "omi-compat" / "route-matrix.yaml").read_text())["routes"]


def families(tier: str) -> list:
    return [r["family"] for r in route_matrix() if r["tier"] == tier]
