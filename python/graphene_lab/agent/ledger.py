"""
Append-only simulation ledger and integrity checks.

Simulation outputs only ever enter this ledger from the simulation backends. The LLM can cite
results by ``result_id`` but has no tool that accepts a numeric output value, so every number in
findings, cutoffs and reports is copied from here by the server. Each record is hashed over its
canonical JSON so post-hoc edits are detectable.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def sha256_of(obj: Any) -> str:
    return hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LedgerRecord:
    result_id: str
    seq: int
    kind: str
    roi_id: str
    structure_id: str
    structure_hash: str
    backend: str
    model_label: str
    params: Dict[str, Any]
    outputs: Dict[str, Any]
    arrays: Dict[str, Any]
    rationale: str
    created_at: str
    prev_hash: str
    record_hash: str

    def public(self, include_arrays: bool = False) -> Dict[str, Any]:
        d = {
            "result_id": self.result_id,
            "seq": self.seq,
            "kind": self.kind,
            "roi_id": self.roi_id,
            "structure_id": self.structure_id,
            "structure_hash": self.structure_hash,
            "backend": self.backend,
            "model_label": self.model_label,
            "params": copy.deepcopy(self.params),
            "outputs": copy.deepcopy(self.outputs),
            "rationale": self.rationale,
            "created_at": self.created_at,
            "prev_hash": self.prev_hash,
            "record_hash": self.record_hash,
        }
        if include_arrays:
            d["arrays"] = copy.deepcopy(self.arrays)
        return d


class SimulationLedger:
    def __init__(self) -> None:
        self._records: List[LedgerRecord] = []
        self._by_id: Dict[str, LedgerRecord] = {}

    def append(
        self,
        kind: str,
        roi_id: str,
        structure_id: str,
        structure_hash: str,
        backend: str,
        model_label: str,
        params: Dict[str, Any],
        outputs: Dict[str, Any],
        arrays: Dict[str, Any],
        rationale: str,
    ) -> LedgerRecord:
        seq = len(self._records) + 1
        result_id = f"R{seq:03d}"
        prev_hash = self._records[-1].record_hash if self._records else "0" * 64
        created_at = datetime.now(timezone.utc).isoformat()
        body = {
            "result_id": result_id,
            "seq": seq,
            "kind": kind,
            "roi_id": roi_id,
            "structure_id": structure_id,
            "structure_hash": structure_hash,
            "backend": backend,
            "model_label": model_label,
            "params": params,
            "outputs": outputs,
            "arrays": arrays,
            "rationale": rationale,
            "created_at": created_at,
            "prev_hash": prev_hash,
        }
        frozen = json.loads(_canon(body))
        rec = LedgerRecord(record_hash=sha256_of(frozen), **frozen)
        self._records.append(rec)
        self._by_id[result_id] = rec
        return rec

    def restore(self, records: List[Dict[str, Any]]) -> None:
        """Reload records from a saved report verbatim (ids and hashes kept); the chain must still verify."""
        if self._records:
            raise ValueError("ledger already holds records")
        fields = LedgerRecord.__dataclass_fields__
        for d in records:
            rec = LedgerRecord(**{f: d[f] for f in fields})
            self._records.append(rec)
            self._by_id[rec.result_id] = rec
        check = self.verify()
        if not check["chain_ok"]:
            self._records.clear()
            self._by_id.clear()
            raise ValueError(f"saved ledger fails hash verification at {check['tampered']}")

    def get(self, result_id: str) -> Optional[LedgerRecord]:
        return self._by_id.get(result_id)

    def records(self) -> List[LedgerRecord]:
        return list(self._records)

    def for_roi(self, roi_id: str) -> List[LedgerRecord]:
        return [r for r in self._records if r.roi_id == roi_id]

    def verify(self) -> Dict[str, Any]:
        prev = "0" * 64
        bad: List[str] = []
        for r in self._records:
            body = {k: v for k, v in r.public(include_arrays=True).items() if k != "record_hash"}
            if r.prev_hash != prev or sha256_of(body) != r.record_hash:
                bad.append(r.result_id)
            prev = r.record_hash
        return {"records": len(self._records), "chain_ok": not bad, "tampered": bad, "head_hash": prev}


# ---------------------------------------------------------------------------- derived values

def derive_cutoff(rec: LedgerRecord, pair: str) -> Dict[str, Any]:
    """Server-side cutoff derivation from an MD ledger record (never from LLM numbers)."""
    if rec.kind != "md":
        raise ValueError(f"{rec.result_id} is a '{rec.kind}' result; cutoffs require an MD result")
    stats = rec.outputs.get("pair_stats", {}).get(pair)
    if not stats or stats.get("bonded_max_mu_plus_3sigma_A") is None:
        raise ValueError(f"{rec.result_id} has no bonded {pair} pairs to derive a cutoff from")
    upper = float(stats["bonded_max_mu_plus_3sigma_A"])
    lower_nb = stats.get("nonbonded_min_mu_minus_3sigma_A")
    if lower_nb is not None and float(lower_nb) > upper:
        cut = 0.5 * (upper + float(lower_nb))
        rule = "midpoint between bonded max(mu+3sigma) and non-bonded min(mu-3sigma)"
        gap = float(lower_nb) - upper
    else:
        cut = upper
        rule = "bonded max(mu+3sigma) (no clean gap to non-bonded neighbours)"
        gap = None if lower_nb is None else float(lower_nb) - upper
    return {
        "pair": pair,
        "cutoff_A": round(cut, 4),
        "rule": rule,
        "bonded_max_mu_plus_3sigma_A": upper,
        "nonbonded_min_mu_minus_3sigma_A": lower_nb,
        "separation_gap_A": None if gap is None else round(gap, 4),
        "source_result_id": rec.result_id,
        "source_record_hash": rec.record_hash,
        "backend": rec.backend,
        "temperature_K": rec.params.get("temperature_K"),
    }


# ---------------------------------------------------------------------------- claim checking

_NUM_UNIT = re.compile(
    r"(?<![\w.])([-+−]?\d+(?:\.\d+)?)\s*(Å|A\b|angstroms?|eV/Å|eV/A|eV|meV|K\b|kelvin|fs)",
    re.IGNORECASE,
)
_UNIT_NORM = {
    "å": "A", "a": "A", "angstrom": "A", "angstroms": "A",
    "ev": "eV", "mev": "meV", "ev/å": "eV/A", "ev/a": "eV/A",
    "k": "K", "kelvin": "K", "fs": "fs",
}


def _walk_numbers(obj: Any, path: str = "") -> Iterable[Tuple[str, float]]:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        yield path, float(obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk_numbers(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:400]):
            yield from _walk_numbers(v, f"{path}[{i}]")


def extract_numeric_claims(text: str) -> List[Dict[str, Any]]:
    claims = []
    for m in _NUM_UNIT.finditer(text or ""):
        raw = m.group(1).replace("−", "-")
        unit = _UNIT_NORM.get(m.group(2).lower(), m.group(2))
        claims.append({"text": m.group(0), "value": float(raw), "unit": unit, "span": [m.start(), m.end()]})
    return claims


def check_claims(text: str, sources: List[LedgerRecord], extra_sources: Optional[List[Any]] = None) -> Dict[str, Any]:
    """Compare numbers-with-units in LLM text against ledger values (and server-derived values)."""
    pool: List[Tuple[str, float]] = []
    for rec in sources:
        for p, v in _walk_numbers(rec.outputs):
            pool.append((f"{rec.result_id}.outputs.{p}", v))
        for p, v in _walk_numbers(rec.params):
            pool.append((f"{rec.result_id}.params.{p}", v))
    for k, src in enumerate(extra_sources or []):
        for p, v in _walk_numbers(src):
            pool.append((f"derived[{k}].{p}", v))
    results = []
    for c in extract_numeric_claims(text):
        v = c["value"]
        if c["unit"] == "meV":
            v = v / 1000.0
        dec = len(str(c["value"]).split(".")[1]) if "." in str(c["value"]) else 0
        tol = max(0.5 * 10 ** (-dec), 0.02 * abs(v), 1e-4)
        match = None
        for path, pv in pool:
            if abs(pv - v) <= tol or abs(abs(pv) - abs(v)) <= tol:
                match = path
                break
        results.append({**c, "tolerance": tol, "matched": match is not None, "matched_path": match})
    mism = [r for r in results if not r["matched"]]
    return {
        "n_claims": len(results),
        "n_unmatched": len(mism),
        "status": "ok" if not mism else "numeric_claim_mismatch",
        "claims": results,
    }
