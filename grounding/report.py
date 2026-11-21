"""P10.8. The FlightReport: a pydantic model of every field of CONTEXT 11.4, the assembly of a report from computed parts, and the fixed text templates.  (DEC-76.)

Rules of CONTEXT 11.4 and PLAN R17, R18:
  - no field is emitted without a computed source: a value that was not computed is null (the key `ntsb_precedent_count` is left out, as in grounding/report_fields.py);
  - the one text field, `summary`, is made from the fixed templates in this file, keyed by the validity status and the step of Table P8-A, the state of the conformal flag
    and the presence of grounding. A template holds numbers and names that were computed; no model writes text; no POH text is copied (only the section label).

What this module does not do: it does not run a model, a conformal set, an attribution or the envelope checker. P10C calls those and passes the results to `assemble`.
`validity_status` is never passed in: `assemble` computes it with the locked rule of audit/status.py (Table P8-A) from the evidence that goes into the report.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from audit import p8_constants
from audit import status as audit_status
from grounding import report_fields as rf

ROOT = Path(__file__).resolve().parents[1]
STATUSES = (audit_status.VALIDATED, audit_status.CONTEXT_DRIVEN, audit_status.INCONCLUSIVE)
NOT_CONFIGURED = "not configured"  # FB9.1: the value of envelope_violations when the envelope check is switched off
ID_PATTERN = r"^[A-Za-z0-9._-]{1,64}$"
VERSION_PATTERN = r"^[0-9a-f]{64}$"
SHARE_SUM_TOL = 1.0e-5
MANIFEST = "weights/MANIFEST.json"
MANIFEST_SCHEMA = "p10_weights_manifest/1"
NTSB_COUNTS = "grounding/ntsb_counts.json"
NTSB_SCHEMA = "ntsb_counts/1"


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class BinaryFlag(_M):
    value: bool
    coverage_target: float = Field(gt=0.0, lt=1.0)
    empirical_coverage: float = Field(ge=0.0, le=1.0)


class Preconditions(_M):
    r_eff: Optional[float] = None
    loudness_ratio: Optional[float] = None
    met: Optional[bool] = None


class ClassAudit(_M):
    excess_overlap_z: Optional[float] = None
    preconditions: Preconditions
    matched_pair_delta: Optional[float] = None


class Attribution(_M):
    monitoring: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    mixed: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    operational: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    top_channels: list[str]

    @model_validator(mode="after")
    def _shares(self):
        v = [self.monitoring, self.mixed, self.operational]
        if any(x is None for x in v) and not all(x is None for x in v):
            raise ValueError("the three attribution shares are all given or all null")
        if all(x is not None for x in v) and abs(sum(v) - 1.0) > SHARE_SUM_TOL:
            raise ValueError(f"the three attribution shares sum to {sum(v)!r}, expected 1")
        if len(set(self.top_channels)) != len(self.top_channels) or any(not c.strip() for c in self.top_channels):
            raise ValueError("top_channels must be unique, non-empty names")
        return self


class ValidityEvidence(_M):
    class_audit: ClassAudit
    attribution: Attribution


class EnvelopeViolation(_M):
    channel: str = Field(min_length=1)
    value: float
    limit: str = Field(min_length=1)
    source: str = Field(min_length=1)


class Grounding(_M):
    ata_chapter: Optional[str] = None
    poh_section: str
    expected_channels: list[str]
    attribution_matches_expected: Optional[bool] = None
    ntsb_precedent_count: Optional[int] = Field(default=None, ge=0)

    @model_serializer(mode="wrap")
    def _leave_out_a_missing_count(self, handler):
        d = handler(self)
        if d.get("ntsb_precedent_count") is None:
            d.pop("ntsb_precedent_count", None)  # FB9.2: no NTSB count, no key
        return d


class Phase(_M):
    phase: str = Field(min_length=1)
    start_s: float = Field(ge=0.0)
    end_s: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _order(self):
        if self.end_s < self.start_s:
            raise ValueError("end_s is before start_s")
        return self


class FlightReport(_M):
    """CONTEXT 11.4, field for field, in that order, plus `summary` (PLAN P10.8: the text summary, a fixed template for each status)."""

    flight_id: str = Field(pattern=ID_PATTERN)
    aircraft_id: str = Field(pattern=ID_PATTERN)
    model_version: str = Field(pattern=VERSION_PATTERN)
    maintenance_score: float = Field(ge=0.0, le=1.0)
    binary_flag: BinaryFlag
    issue_class_set: list[str]
    validity_status: Literal["VALIDATED", "CONTEXT-DRIVEN", "INCONCLUSIVE"]
    validity_evidence: ValidityEvidence
    envelope_violations: Union[list[EnvelopeViolation], Literal["not configured"]]
    grounding: Optional[Grounding] = None
    phases: list[Phase]
    summary: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def _the_issue_set_belongs_to_a_raised_flag(self):
        if not self.binary_flag.value and (self.issue_class_set or self.grounding is not None):
            raise ValueError("a flag that is not raised has no issue class set and no grounding (DEC-76 (c))")
        if self.grounding is not None and not self.issue_class_set:
            raise ValueError("grounding needs a class in issue_class_set")
        if len(set(self.issue_class_set)) != len(self.issue_class_set):
            raise ValueError("issue_class_set has a class twice")
        return self

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")

    def to_json(self) -> str:
        return self.model_dump_json()


# ---------------------------------------------------------------------------------------------- the fixed templates
SCORE_TEXT = "Maintenance score {score:.3f} (probability of the before-maintenance class from the binary head)."
FLAG_TEXT = {
    "raised": "The maintenance flag is raised: the conformal set holds only the before-maintenance class (target coverage {cov:.2f}).",
    "not_raised": "The maintenance flag is not raised: the conformal set holds only the after-maintenance class (target coverage {cov:.2f}).",
    "undecided": "The maintenance flag is not raised: the conformal set holds both classes, so the model cannot decide at the target coverage {cov:.2f}.",
    "empty": "The maintenance flag is not raised: the conformal set is empty at the target coverage {cov:.2f}.",
}
ISSUE_TEXT = "The conformal issue-class set has {n} of {total} classes; the grounding below is for the most probable one, {name}."
ISSUE_EMPTY_TEXT = "The conformal issue-class set is empty, so there is no grounding."
GROUNDING_TEXT = "Grounding for {name}: ATA chapter {ata}, POH section {poh}{ntsb}; the top attributed channels {match}."
NTSB_PART = ", NTSB system-node count {n}"
MATCH_TEXT = {
    True: "include an expected channel of the class",
    False: "include no expected channel of the class",
    None: "cannot be compared because the class lists no expected channels",
}
NOT_ASSIGNED = "not assigned"
NONE_ENTERED = "none"
STATUS_TEXT = {
    ("INCONCLUSIVE", 1): "Validity status INCONCLUSIVE: the audit of the binary task is inconclusive because its preconditions (effective rank, loudness ratio, number of before-flights) are not all met.",
    ("INCONCLUSIVE", 2): "Validity status INCONCLUSIVE: the audit of the binary task could not be completed because a test value is not available.",
    ("CONTEXT-DRIVEN", 2): (
        "Validity status CONTEXT-DRIVEN: the audit of the binary task failed (excess-overlap z {z}, limit {z_star}; matched-pair accuracy drop {drop}, limit {delta_star}); "
        "the flag may reflect flight context and not system health."
    ),
    ("INCONCLUSIVE", 4): (
        "Validity status INCONCLUSIVE: the audit passed, but the share of the attribution on monitoring and mixed channels for this flight ({m:.3f}) is within {band} of the cut-off {tau}."
    ),
    ("INCONCLUSIVE", "4-missing"): "Validity status INCONCLUSIVE: the audit passed, but no attribution share could be computed for this flight.",
    ("VALIDATED", 5): "Validity status VALIDATED: the audit passed and the share of the attribution on monitoring and mixed channels for this flight ({m:.3f}) is at or above the cut-off {tau}.",
    ("CONTEXT-DRIVEN", 6): (
        "Validity status CONTEXT-DRIVEN: the audit passed, but the share of the attribution on monitoring and mixed channels for this flight ({m:.3f}) is below the cut-off {tau}; "
        "the flag may reflect flight context and not system health."
    ),
}
ENVELOPE_TEXT = {"none": "No envelope violation was found.", "some": "{n} envelope violation(s) found: {channels}.", "off": "The envelope check is not configured."}


def _fmt(x, nd):
    return "not available" if x is None else f"{x:.{nd}f}"


def flag_state(lac_set):
    """The state of the conformal flag from the LAC set (is class 0 in it, is class 1 in it). Class 1 is before-maintenance."""
    in0, in1 = bool(lac_set[0]), bool(lac_set[1])
    return {(False, True): "raised", (True, False): "not_raised", (True, True): "undecided", (False, False): "empty"}[(in0, in1)]


def render_summary(*, score, state, coverage_target, issue_names, n_classes, grounding_name, grounding, status, step, evidence, m, th, band, envelopes):
    """The fixed template, filled. Every argument is a computed value; nothing else enters the text."""
    parts = [SCORE_TEXT.format(score=score), FLAG_TEXT[state].format(cov=coverage_target)]
    if state == "raised":
        if issue_names:
            parts.append(ISSUE_TEXT.format(n=len(issue_names), total=n_classes, name=issue_names[0]))
        else:
            parts.append(ISSUE_EMPTY_TEXT)
    if grounding is not None:
        count = grounding.get("ntsb_precedent_count")
        parts.append(GROUNDING_TEXT.format(
            name=grounding_name, ata=grounding["ata_chapter"] or NOT_ASSIGNED, poh=grounding["poh_section"] or NONE_ENTERED,
            ntsb="" if count is None else NTSB_PART.format(n=count), match=MATCH_TEXT[grounding["attribution_matches_expected"]]))
    key = (status, step)
    if status == "INCONCLUSIVE" and step == 4 and m is None:
        key = (status, "4-missing")
    ca = evidence["class_audit"]
    parts.append(STATUS_TEXT[key].format(
        z=_fmt(ca["excess_overlap_z"], 2), z_star=f"{th['Z_STAR']:g}", drop=_fmt(ca["matched_pair_delta"], 3), delta_star=f"{th['DELTA_STAR']:g}",
        m=0.0 if m is None else m, band=f"{band:g}", tau=f"{th['TAU_STAR']:g}"))
    if envelopes == NOT_CONFIGURED:
        parts.append(ENVELOPE_TEXT["off"])
    elif envelopes:
        parts.append(ENVELOPE_TEXT["some"].format(n=len(envelopes), channels=", ".join(sorted({e["channel"] for e in envelopes}))))
    else:
        parts.append(ENVELOPE_TEXT["none"])
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------- assembly
def _finite_or_none(x, what):
    """A number for the report: None stays None, nan becomes None (not available); +-inf cannot be written in JSON and stops here."""
    if x is None:
        return None
    x = float(x)
    if math.isnan(x):
        return None
    if math.isinf(x):
        raise ValueError(f"{what} is {x}: that cannot be written in a report; the audit record should hold finite numbers")
    return x


def assemble(*, flight_id, aircraft_id, model_version, p_before, lac_set, coverage_target, empirical_coverage, issue_set, class_audit, attribution,
             envelope_violations, phases, issue_entries, ntsb_counts=None, thresholds=None, constants=None):
    """Make the FlightReport of one flight from computed parts. Stops with ValueError / ValidationError on anything that does not fit.

    p_before            probability of class 1 (before-maintenance) from the binary head
    lac_set             (class 0 in the LAC set, class 1 in the LAC set)
    coverage_target     1 - CONFORMAL_ALPHA;  empirical_coverage: the DEV record value of P9 (not a measurement of the final model)
    issue_set           0-based class indices of the APS set, most probable first (used only when the flag is raised)
    class_audit         dict z, matched_pair_delta, r_eff, loudness_ratio, n_before: the binary-task class audit (population level)
    attribution         dict monitoring, mixed, operational (shares that sum to 1, or None) and top_channels (list of names)
    envelope_violations the result of grounding.envelopes.check_flight (a list of dicts, or "not configured")
    phases              list of dicts phase, start_s, end_s
    issue_entries       grounding.issue_map.load() (19 entries, target_class order)
    ntsb_counts         {target_class (1-based): n_events} for the classes that have NTSB codes, or None (FB9.2: no count)
    """
    th = thresholds if thresholds is not None else p8_constants.load_thresholds()
    consts = constants if constants is not None else p8_constants.constants()
    state = flag_state(lac_set)
    raised = state == "raised"

    z = _finite_or_none(class_audit.get("z"), "z")
    drop = _finite_or_none(class_audit.get("matched_pair_delta"), "matched_pair_delta")
    r_eff = _finite_or_none(class_audit.get("r_eff"), "r_eff")
    loud = _finite_or_none(class_audit.get("loudness_ratio"), "loudness_ratio")
    n_before = int(class_audit["n_before"])
    sh = [attribution.get("monitoring"), attribution.get("mixed"), attribution.get("operational")]
    m = None if any(x is None for x in sh) else float(sh[0]) + float(sh[1])
    verdict = audit_status.table_p8a(z, drop, r_eff, loud, n_before, float("nan") if m is None else m, th, consts["MIN_CLASS_FLIGHTS"], consts["ATTR_BAND"])
    evidence = {
        "class_audit": {"excess_overlap_z": z, "preconditions": {"r_eff": r_eff, "loudness_ratio": loud, "met": verdict["step"] != 1}, "matched_pair_delta": drop},
        "attribution": {"monitoring": sh[0], "mixed": sh[1], "operational": sh[2], "top_channels": list(attribution["top_channels"])},
    }

    names, grounding, grounding_name = [], None, None
    if raised:
        if any(not 0 <= int(i) < len(issue_entries) for i in issue_set):
            raise ValueError(f"issue_set has an index outside 0 to {len(issue_entries) - 1}: {list(issue_set)}")
        names = [issue_entries[int(i)]["class"] for i in issue_set]
        if issue_set:
            top = int(issue_set[0])
            entry = issue_entries[top]
            if entry.get("verified") is True:
                count = None if ntsb_counts is None else ntsb_counts.get(top + 1)
                grounding = rf.grounding_block(entry, attribution["top_channels"], count)
                grounding_name = entry["class"]
    envelopes = envelope_violations
    if not (isinstance(envelopes, str) and envelopes == NOT_CONFIGURED):
        envelopes = [{**dict(e), "value": float(e["value"])} for e in envelopes]
    summary = render_summary(score=float(p_before), state=state, coverage_target=float(coverage_target), issue_names=names, n_classes=len(issue_entries), grounding_name=grounding_name,
                             grounding=grounding, status=verdict["status"], step=verdict["step"], evidence=evidence, m=m, th=th, band=consts["ATTR_BAND"], envelopes=envelopes)
    return FlightReport.model_validate({
        "flight_id": flight_id, "aircraft_id": aircraft_id, "model_version": model_version, "maintenance_score": float(p_before),
        "binary_flag": rf.binary_flag_block(raised, coverage_target, empirical_coverage), "issue_class_set": names, "validity_status": verdict["status"],
        "validity_evidence": evidence, "envelope_violations": envelopes, "grounding": grounding, "phases": [dict(p) for p in phases], "summary": summary,
    })


def check_status(report, thresholds=None, constants=None):
    """Problems (a list of strings; empty = fine) found when the status of a report is made again from the evidence in the same report with Table P8-A.
    `met: false` stands for step 1 (the report does not carry the number of before-flights)."""
    th = thresholds if thresholds is not None else p8_constants.load_thresholds()
    consts = constants if constants is not None else p8_constants.constants()
    ca, at = report.validity_evidence.class_audit, report.validity_evidence.attribution
    sh = [at.monitoring, at.mixed, at.operational]
    m = float("nan") if any(x is None for x in sh) else at.monitoring + at.mixed
    if ca.preconditions.met is not True:
        want = "INCONCLUSIVE"
    else:
        want = audit_status.table_p8a(ca.excess_overlap_z, ca.matched_pair_delta, ca.preconditions.r_eff, ca.preconditions.loudness_ratio,
                                      consts["MIN_CLASS_FLIGHTS"], m, th, consts["MIN_CLASS_FLIGHTS"], consts["ATTR_BAND"])["status"]
    return [] if want == report.validity_status else [f"validity_status is {report.validity_status}; Table P8-A on the evidence in the report gives {want}"]


# ---------------------------------------------------------------------------------------------- inputs from files
class _Version(_M):
    model_version: str = Field(pattern=VERSION_PATTERN)


def load_model_version(root=None):
    """The sha256 of the F* weights file, from weights/MANIFEST.json (DEC-76 (h)). Stops if the manifest is missing or is not the one of DEC-75."""
    p = Path(root or ROOT) / MANIFEST
    if not p.is_file():
        raise ValueError(f"{p} is missing")
    m = json.loads(p.read_text(encoding="utf-8"))
    if m.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{p}: not a {MANIFEST_SCHEMA} manifest")
    v = m["models"]["Fstar"]["sha256"]
    _Version.model_validate({"model_version": v})
    return v


def load_ntsb_counts(root=None):
    """{target_class (1-based): n_events} of the classes that have NTSB codes, from grounding/ntsb_counts.json. A class without codes is left out: its count of 0
    would come from the absence of a code and not from a query (DEC-76 (c)). None if the file is missing (FB9.2)."""
    p = Path(root or ROOT) / NTSB_COUNTS
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    if d.get("schema") != NTSB_SCHEMA:
        raise ValueError(f"{p}: not a {NTSB_SCHEMA} file")
    return {int(c["target_class"]): int(c["n_events"]) for c in d["classes"] if c["ntsb_codes"]}
