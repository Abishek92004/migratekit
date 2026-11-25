"""Generates long-horizon Pydantic v1 -> v2 migration repos for the compaction experiments.

Every module is rendered from a spec twice: as v1 code (what the agent gets) and
as v2 code (the reference migration). Tests are rendered from the same spec, so
the reference is correct by construction (check_longrepo verifies it anyway).

Layout for G groups of M modules with K models each:
    app/g1/m1_customers.py ... app/gG/mM_<noun>.py
    tests/g1/test_m1_customers.py ...
Module j imports the first model of module j-1 (a nested field), so each group
has an import chain, like a real package. Each module stays under the 6,000-char
read_file limit, so the agent always sees whole files. One agent migrating
3 groups x 4 modules builds a context of tens of thousands of tokens.
"""
from __future__ import annotations

import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

NOUNS = [
    "Customer", "Invoice", "Shipment", "Warehouse", "Supplier", "Payment", "Coupon",
    "Review", "Address", "Employee", "Ticket", "Subscription", "Booking", "Vehicle",
    "Course", "Lesson", "Patient", "Doctor", "Account", "Transfer", "Device", "Sensor",
    "Project", "Milestone", "Campaign", "Listing", "Tenant", "Lease", "Recipe", "Menu",
    "Flight", "Passenger", "Policy", "Claim", "Order", "Parcel", "Library", "Member",
    "Event", "Venue", "Playlist", "Track", "Contract", "Vendor", "Budget", "Expense",
    "Survey", "Response",
]
STR_FIELDS = ["title", "label", "code", "name", "reference", "handle"]
INT_FIELDS = ["quantity", "priority", "level", "seats", "units", "rank"]
RANGES = [("min_price", "max_price"), ("start_day", "end_day"),
          ("low_limit", "high_limit"), ("floor", "ceiling")]
OPT_FIELDS = ["note", "comment", "region", "contact", "alias"]
CONFIGS = {   # v1 Config line -> v2 ConfigDict argument
    "strip": ("anystr_strip_whitespace = True", "str_strip_whitespace=True"),
    "lower": ("anystr_lower = True", "str_to_lower=True"),
    "frozen": ("allow_mutation = False", "frozen=True"),
}
PURPOSES = [
    "Tracks one {noun} record as it moves through the system.",
    "Represents a {noun} as stored in the database and sent over the API.",
    "Holds the validated data for a single {noun}.",
    "Describes a {noun} together with its limits and tags.",
]


def snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


@dataclass
class ModelSpec:
    name: str
    s: str                  # required str field, must not be blank
    i: str                  # required int field, must be positive
    lo: str                 # range: lo < hi
    hi: str
    opt: str                # Optional[str]: implicitly optional in v1, needs "= None" in v2
    config: str             # key of CONFIGS
    purpose: str
    parent: "ModelSpec | None" = None       # nested field of this type (from module j-1)
    parent_module: str | None = None

    @property
    def parent_attr(self) -> str:
        return snake(self.parent.name)


@dataclass
class ModuleSpec:
    group: int
    index: int
    stem: str               # e.g. "m2_invoices"
    models: list[ModelSpec]

    @property
    def rel(self) -> str:
        return f"app/g{self.group}/{self.stem}.py"

    @property
    def test_rel(self) -> str:
        return f"tests/g{self.group}/test_{self.stem}.py"


def build_specs(groups: int, modules: int = 4, models: int = 3, seed: int = 0) -> list[ModuleSpec]:
    rng = random.Random(seed)
    nouns = iter(NOUNS * (1 + groups * modules * models // len(NOUNS)))
    used: set[str] = set()
    out = []
    for g in range(1, groups + 1):
        prev: ModuleSpec | None = None
        for j in range(1, modules + 1):
            specs = []
            for _ in range(models):
                noun = next(nouns)
                name = noun if noun not in used else f"{noun}{len(used)}"
                used.add(name)
                lo, hi = rng.choice(RANGES)
                specs.append(ModelSpec(
                    name=name, s=rng.choice(STR_FIELDS), i=rng.choice(INT_FIELDS), lo=lo, hi=hi,
                    opt=rng.choice(OPT_FIELDS), config=rng.choice(list(CONFIGS)),
                    purpose=rng.choice(PURPOSES).format(noun=noun.lower()),
                ))
            if prev is not None:   # the first model nests the previous module's first model
                specs[0].parent, specs[0].parent_module = prev.models[0], prev.stem
            mod = ModuleSpec(g, j, f"m{j}_{snake(specs[0].name)}s", specs)
            out.append(mod)
            prev = mod
    return out


# ---- rendering ---------------------------------------------------------------
def _model(m: ModelSpec, v2: bool) -> str:
    opt_default = " = None" if v2 else ""
    lines = [
        f"class {m.name}(BaseModel):",
        f'    """{m.purpose}',
        "",
        f"    {m.s}: human-readable {m.s}; must not be blank.",
        f"    {m.i}: a positive whole number.",
        f"    {m.lo} / {m.hi}: a range; {m.lo} must be below {m.hi}.",
        f"    {m.opt}: optional free text.",
        '    """',
        "",
    ]
    if v2:
        lines += [f"    model_config = ConfigDict({CONFIGS[m.config][1]})", ""]
    lines += [
        f"    {m.s}: str",
        f"    {m.i}: int",
        f"    {m.lo}: float",
        f"    {m.hi}: float",
        f"    {m.opt}: Optional[str]{opt_default}",
        "    tags: List[str] = []",
    ]
    if m.parent:
        lines.append(f"    {m.parent_attr}: Optional[{m.parent.name}]{opt_default}")
    lines.append("")
    for field, check, msg in ((m.s, "not v.strip()", "must not be blank"),
                              (m.i, "v <= 0", "must be positive")):
        lines += ([f'    @field_validator("{field}")', "    @classmethod"] if v2
                  else [f'    @validator("{field}")'])
        lines += [
            f"    def check_{field}(cls, v):",
            f"        if {check}:",
            f'            raise ValueError("{field} {msg}")',
            "        return v",
            "",
        ]
    if v2:
        lines += [
            '    @model_validator(mode="after")',
            "    def check_range(self):",
            f"        if self.{m.lo} >= self.{m.hi}:",
            f'            raise ValueError("{m.lo} must be below {m.hi}")',
            "        return self",
            "",
        ]
    else:
        lines += [
            "    @root_validator",
            "    def check_range(cls, values):",
            f'        low, high = values.get("{m.lo}"), values.get("{m.hi}")',
            "        if low is not None and high is not None and low >= high:",
            f'            raise ValueError("{m.lo} must be below {m.hi}")',
            "        return values",
            "",
            "    class Config:",
            f"        {CONFIGS[m.config][0]}",
            "",
        ]
    dump, dump_json, validate, validate_json, copy, fields = (
        ("model_dump", "model_dump_json", "model_validate", "model_validate_json",
         "model_copy", "model_fields") if v2 else
        ("dict", "json", "parse_obj", "parse_raw", "copy", "__fields__"))
    lines += [
        "    def to_payload(self) -> dict:",
        '        """Plain dict without empty values, for the API layer."""',
        f"        return self.{dump}(exclude_none=True)",
        "",
        "    def to_json(self) -> str:",
        f"        return self.{dump_json}()",
        "",
        "    @classmethod",
        f'    def from_payload(cls, data: dict) -> "{m.name}":',
        f"        return cls.{validate}(data)",
        "",
        "    @classmethod",
        f'    def from_json(cls, raw: str) -> "{m.name}":',
        f"        return cls.{validate_json}(raw)",
        "",
        f'    def with_changes(self, **changes) -> "{m.name}":',
        '        """A changed copy; the original stays as it is."""',
        f"        return self.{copy}(update=changes)",
        "",
        "    @classmethod",
        "    def field_names(cls) -> list:",
        f"        return list(cls.{fields})",
    ]
    return "\n".join(lines)


def render_module(mod: ModuleSpec, v2: bool) -> str:
    first = mod.models[0]
    pyd = ("from pydantic import BaseModel, ConfigDict, field_validator, model_validator" if v2
           else "from pydantic import BaseModel, root_validator, validator")
    head = [
        f'"""{first.name} records and related models (group {mod.group}, module {mod.index})."""',
        "from typing import List, Optional",
        "",
        pyd,
    ]
    if first.parent:
        head += ["", f"from .{first.parent_module} import {first.parent.name}"]
    body = "\n\n\n".join(_model(m, v2) for m in mod.models)
    dump_json, schema = ("model_dump_json", "model_json_schema") if v2 else ("json", "schema")
    tail = [
        f"def export_all(items: List[{first.name}]) -> str:",
        f'    """A JSON array of {first.name.lower()} records."""',
        f'    return "[" + ",".join(item.{dump_json}() for item in items) + "]"',
        "",
        "",
        "def schema_for() -> dict:",
        f"    return {first.name}.{schema}()",
    ]
    return "\n".join(head) + "\n\n\n" + body + "\n\n\n" + "\n".join(tail) + "\n"


def _make_call(m: ModelSpec, **extra: str) -> str:
    args = {m.s: '"alpha"', m.i: "3", m.lo: "1.0", m.hi: "5.0", **extra}
    return f"{m.name}(" + ", ".join(f"{k}={v}" for k, v in args.items()) + ")"


def render_tests(mod: ModuleSpec) -> str:
    names = ", ".join(m.name for m in mod.models)
    lines = [
        "import json", "", "import pytest", "from pydantic import ValidationError", "",
        f"from app.g{mod.group}.{mod.stem} import {names}, export_all, schema_for",
    ]
    first = mod.models[0]
    if first.parent:
        lines.append(f"from app.g{mod.group}.{first.parent_module} import {first.parent.name}")
    for m in mod.models:
        t = snake(m.name)
        lines += [
            "", "",
            f"def make_{t}(**overrides):",
            f'    data = dict({m.s}="alpha", {m.i}=3, {m.lo}=1.0, {m.hi}=5.0)',
            "    data.update(overrides)",
            f"    return {m.name}(**data)",
            "", "",
            f"def test_{t}_valid_with_optional_defaults():",
            f"    m = make_{t}()",
            f"    assert m.{m.opt} is None and m.tags == []",
            "", "",
            f"def test_{t}_blank_{m.s}_rejected():",
            "    with pytest.raises(ValidationError):",
            f'        make_{t}({m.s}="   ")',
            "", "",
            f"def test_{t}_{m.i}_must_be_positive():",
            "    with pytest.raises(ValidationError):",
            f"        make_{t}({m.i}=0)",
            "", "",
            f"def test_{t}_range_is_checked():",
            "    with pytest.raises(ValidationError):",
            f"        make_{t}({m.lo}=5.0, {m.hi}=1.0)",
            "", "",
            f"def test_{t}_config():",
        ]
        if m.config == "strip":
            lines.append(f'    assert make_{t}({m.s}="  alpha  ").{m.s} == "alpha"')
        elif m.config == "lower":
            lines.append(f'    assert make_{t}({m.s}="ALPHA").{m.s} == "alpha"')
        else:
            lines += [f"    m = make_{t}()", "    with pytest.raises(ValidationError):",
                      f"        m.{m.i} = 9"]
        lines += [
            "", "",
            f"def test_{t}_round_trips():",
            f'    m = make_{t}(tags=["a", "b"])',
            f'    assert "{m.opt}" not in m.to_payload()',
            f"    assert {m.name}.from_payload(m.to_payload()) == m",
            f"    assert {m.name}.from_json(m.to_json()) == m",
            "", "",
            f"def test_{t}_with_changes_and_field_names():",
            f"    m = make_{t}()",
            f"    changed = m.with_changes({m.i}=7)",
            f"    assert changed.{m.i} == 7 and m.{m.i} == 3",
            f'    assert "{m.s}" in {m.name}.field_names()',
        ]
        if m.parent:
            p = m.parent
            lines += [
                "", "",
                f"def test_{t}_nests_{snake(p.name)}():",
                f"    m = make_{t}({m.parent_attr}={_make_call(p)})",
                f"    again = {m.name}.from_json(m.to_json())",
                f'    assert again.{m.parent_attr}.{p.s} == "alpha"',
            ]
    t = snake(first.name)
    lines += [
        "", "",
        "def test_export_all_and_schema():",
        f"    data = json.loads(export_all([make_{t}(), make_{t}()]))",
        "    assert len(data) == 2",
        '    assert "properties" in schema_for()',
        "",
    ]
    return "\n".join(lines)


# ---- public API --------------------------------------------------------------
def generate(out: str | Path, groups: int, modules: int = 4, models: int = 3,
             seed: int = 0) -> Path:
    """Write the v1 repo to out (replacing it). Returns the repo path."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    for d in ("app", "tests"):
        (out / d).mkdir(parents=True)
        (out / d / "__init__.py").write_text("", encoding="utf-8")
    (out / "pytest.ini").write_text("[pytest]\npythonpath = .\ntestpaths = tests\n", encoding="utf-8")
    for mod in build_specs(groups, modules, models, seed):
        for d in (out / "app" / f"g{mod.group}", out / "tests" / f"g{mod.group}"):
            d.mkdir(exist_ok=True)
            (d / "__init__.py").write_text("", encoding="utf-8")
        (out / mod.rel).write_text(render_module(mod, v2=False), encoding="utf-8")
        (out / mod.test_rel).write_text(render_tests(mod), encoding="utf-8")
    return out


def reference(groups: int, modules: int = 4, models: int = 3, seed: int = 0) -> dict[str, str]:
    """The v2 migration of a generated repo (same arguments): path -> file content."""
    return {m.rel: render_module(m, v2=True) for m in build_specs(groups, modules, models, seed)}


LONG_TASK = (
    "Migrate this whole repository from Pydantic v1 to Pydantic v2 so that all tests pass. "
    "It has several packages under app/, each with tests under tests/. Work through them "
    "one package at a time: read its files and tests, rewrite the files, run that package's "
    "tests (run_tests with target tests/gN), then move on. Run the full suite at the end."
)
