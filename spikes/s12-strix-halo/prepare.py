"""Extract a fixed subset of the pinned conformance fixture outside the checkout."""

import base64
import hashlib
import json
import struct
import sys
from pathlib import Path

suite = Path("tests/Starlings.Roost.Conformance")
asset = json.loads((suite / "goldens/goldens.lock.json").read_text())["asset"]
classes = json.loads((suite / "op-class-tolerances.proposal.json").read_text())["classes"]
raw = Path(sys.argv[1]).read_bytes()
if len(raw) != asset["size_bytes"] or hashlib.sha256(raw).hexdigest() != asset["sha256"]:
    sys.exit("Unexpected fixture digest or size")
start = 8 + struct.unpack_from("<Q", raw)[0]
header = json.loads(raw[8:start])


def tensor(key, dtype):
    meta = header[key]
    if meta["dtype"] != dtype:
        raise ValueError(key)
    lo, hi = meta["data_offsets"]
    return base64.b64encode(raw[start + lo : start + hi]).decode("ascii")


cases = []
for case in json.loads(header["__metadata__"]["cases"]):
    cid, dt, p = case["id"], case["dtype"], case["params"]
    gemv = case["op"] == "Gemm" and p["m"] == 1
    if not gemv and case["op"] not in ("RmsNorm", "SiluAndMul", "Residual"):
        continue
    if gemv and (p["alpha"], p["beta"], p["trans_b"], p["use_bias"], p["use_c"], p["bucket"]) != (1, 0, 1, 0, 0, 0):
        raise ValueError(cid)
    tol = classes[case["class"]]
    if tol["scale"] != "rms" or p.get("in_stride") or p.get("out_stride"):
        raise ValueError(cid)
    inputs = [tensor(f"{cid}/{k}", dt) for k in case["inputs"][:2]]
    cases.append(
        dict(
            id=cid,
            op=case["op"],
            dtype=dt,
            rows=p.get("rows", 1),
            dim=p["n"] if gemv else p.get("dim", p.get("elements")),
            k=p.get("k", 0),
            eps=p.get("eps", 0.0),
            a=inputs[0],
            b=inputs[1] if len(inputs) == 2 else "",
            ref=tensor(f"{cid}/expected/" + ("d" if gemv else "out"), "F64"),
            rtol=tol["rtol"],
            atol_rel=tol["atol_rel"],
        )
    )
if len({c["id"] for c in cases}) != 20:
    sys.exit("Unexpected coverage")
json.dump(cases, sys.stdout)
