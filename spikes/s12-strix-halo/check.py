"""Test-only HIPRTC launcher. Pass Roost's exact C1 parameter structs by value."""

import base64
import ctypes as ct
import glob
import hashlib
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
U, V, F, P = ct.c_uint32, ct.c_uint64, ct.c_float, ct.c_void_p
DTYPES = {"F32": 1, "F16": 2, "BF16": 3}


def library(name):
    (path,) = glob.glob(f"/usr/local/lib/python*/site-packages/_rocm_sdk_core/lib/{name}.so.7")
    return ct.CDLL(path)


def call(fn, *args):
    result = fn(*args)
    if result:
        raise RuntimeError(f"{fn.__name__} failed with status {result}")


def compile_kernels():
    rtc = library("libhiprtc")
    src = (HERE / "strix.hip").read_bytes()
    header = Path("kernels/include/roost_kernels.h").read_bytes()
    # HIPRTC does not search the host's system includes.
    stdint = b"typedef unsigned int uint32_t; typedef int int32_t; typedef __UINT64_TYPE__ uint64_t;"
    strings = ct.c_char_p * 2
    prog = P()
    call(
        rtc.hiprtcCreateProgram,
        ct.byref(prog),
        src,
        b"strix.hip",
        2,
        strings(header, stdint),
        strings(b"roost_kernels.h", b"stdint.h"),
    )
    try:
        flags = strings(b"--gpu-architecture=gfx1151", b"-std=c++17")
        status = rtc.hiprtcCompileProgram(prog, len(flags), flags)
        size = ct.c_size_t()
        call(rtc.hiprtcGetProgramLogSize, prog, ct.byref(size))
        if size.value > 1:
            log = ct.create_string_buffer(size.value)
            call(rtc.hiprtcGetProgramLog, prog, log)
            print(log.value.decode())
        if status:
            raise RuntimeError(f"HIPRTC failed with status {status}")
        call(rtc.hiprtcGetCodeSize, prog, ct.byref(size))
        code = ct.create_string_buffer(size.value)
        call(rtc.hiprtcGetCode, prog, code)
        return code
    finally:
        call(rtc.hiprtcDestroyProgram, ct.byref(prog))


class Span(ct.Structure):
    _fields_ = [("address", P), ("length", V), ("dtype", U), ("reserved", U)]


class Params(ct.Structure):
    _fields_ = [("size", U), ("minor", U)]


class Rms(Params):
    _fields_ = [
        ("x", Span),
        ("w", Span),
        ("y", Span),
        ("rows", U),
        ("dim", U),
        ("istride", U),
        ("ostride", U),
        ("eps", F),
        ("reserved", U),
    ]


class Act(Params):
    _fields_ = [("x", Span), ("y", Span), ("rows", U), ("dim", U), ("gelu", U), ("reserved", U)]


class Add(Params):
    _fields_ = [("a", Span), ("b", Span), ("y", Span), ("elements", V)]


class Gemm(Params):
    _fields_ = [
        ("a", Span),
        ("b", Span),
        ("c", Span),
        ("d", Span),
        ("bias", Span),
        ("m", V),
        ("n", V),
        ("k", V),
        ("lda", V),
        ("ldb", V),
        ("ldd", V),
        ("ta", U),
        ("tb", U),
        ("alpha", F),
        ("beta", F),
        ("bucket", U),
        ("reserved", U),
    ]


def launch(hip, mod, case):
    op, dt = case["op"], DTYPES[case["dtype"]]
    m, n, k = case["rows"], case["dim"], case["k"]
    width = 4 if dt == 1 else 2
    count = m * n
    allocs = []

    def upload(data):
        ptr = P()
        call(hip.hipMalloc, ct.byref(ptr), ct.c_size_t(len(data)))
        allocs.append(ptr)
        call(hip.hipMemcpy, ptr, data, ct.c_size_t(len(data)), 1)
        return ptr

    def operand(name, length):
        data = base64.b64decode(case[name], validate=True)
        if len(data) != width * length:
            raise ValueError(f"{op}: invalid {name} length")
        return Span(upload(data), length, dt, 0)

    try:
        # NaN fill catches skipped writes. Check both guard regions on readback.
        guard = b"\x9b" * 256
        poison = guard + b"\xff" * (width * count) + guard
        out = upload(poison)
        dst = Span(out.value + len(guard), count, dt, 0)
        blocks = (count + 255) // 256
        if op == "RmsNorm":
            p = Rms(104, 3, operand("a", count), operand("b", n), dst, m, n, 0, 0, case["eps"], 0)
            blocks = m
        elif op == "Residual":
            p = Add(88, 3, operand("a", count), operand("b", count), dst, count)
        elif op == "SiluAndMul":
            p = Act(72, 3, operand("a", 2 * count), dst, m, n, 0, 0)
        elif op == "Gemm" and m == 1 and k > 0 and k % 2 == 0 and width == 2:
            p = Gemm(
                200, 3, operand("a", k), operand("b", n * k), Span(), dst, Span(), 1, n, k, k, k, n, 0, 1, 1, 0, 0, 0
            )
            blocks = (n + 7) // 8
        else:
            raise ValueError(case["id"])
        if ct.sizeof(p) != p.size:
            raise ValueError("C1 size mismatch")
        fn = P()
        call(hip.hipModuleGetFunction, ct.byref(fn), mod, op.encode())
        params = (P * 1)(ct.addressof(p))
        call(hip.hipModuleLaunchKernel, fn, blocks, 1, 1, 256, 1, 1, 0, None, params, None)
        call(hip.hipDeviceSynchronize)
        got = ct.create_string_buffer(len(poison))
        call(hip.hipMemcpy, got, out, ct.c_size_t(len(poison)), 2)
        if not got.raw.startswith(guard) or not got.raw.endswith(guard):
            raise RuntimeError(f"{op} output guard corrupted")
        return got.raw[len(guard) : -len(guard)]
    finally:
        for ptr in reversed(allocs):
            call(hip.hipFree, ptr)


def decode(raw, dtype):
    if dtype == "BF16":
        return (np.frombuffer(raw, "<u2").astype("<u4") << 16).view("<f4").astype(np.float64)
    return np.frombuffer(raw, {"F16": "<f2", "F32": "<f4"}[dtype]).astype(np.float64)


def check(got, ref, case):
    if got.shape != ref.shape or not np.isfinite(got).all() or not np.isfinite(ref).all():
        raise ValueError(f"{case['id']}: shape or nonfinite value")
    bound = case["atol_rel"] * np.sqrt(np.mean(ref**2)) + case["rtol"] * np.abs(ref)
    diff = np.abs(got - ref)
    return int(np.count_nonzero(diff > bound)), float(np.max(diff / bound))


def main():
    if not os.environ.get("ROOST_GPU_LEASE"):
        raise SystemExit("Run via tools/gpu-lease")
    for path in [HERE / "strix.hip", HERE / "check.py", Path("cases.json"), Path("cpu.json")]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.name)
    cases = json.loads(Path("cases.json").read_text())
    cpu = json.loads(Path("cpu.json").read_text())
    if len(cases) != 20 or len(cpu) != 20 or set(cpu) != {c["id"] for c in cases}:
        raise ValueError("Unexpected coverage")
    code = compile_kernels()
    hip = library("libamdhip64")
    num = ct.c_int()
    call(hip.hipGetDeviceCount, ct.byref(num))
    if num.value != 1:
        raise RuntimeError("Expected one GPU")
    call(hip.hipSetDevice, 0)
    name = ct.create_string_buffer(256)
    call(hip.hipDeviceGetName, name, len(name), 0)
    version = ct.c_int()
    call(hip.hipRuntimeGetVersion, ct.byref(version))
    print("Device", name.value.decode(), "HIP", version.value, "target gfx1151")
    mod = P()
    call(hip.hipModuleLoadData, ct.byref(mod), code)
    total = failures = mismatch = 0
    try:
        print("case elements max_fraction_cpu max_fraction_golden different_from_cpu failures")
        for case in cases:
            cid, dtype = case["id"], case["dtype"]
            got = decode(launch(hip, mod, case), dtype)
            host = decode(base64.b64decode(cpu[cid], validate=True), dtype)
            golden = np.frombuffer(base64.b64decode(case["ref"], validate=True), "<f8")
            fc, rc = check(got, host, case)
            fg, rg = check(got, golden, case)
            diff = int(np.count_nonzero(got != host))
            print(cid, got.size, f"{rc:.6f}", f"{rg:.6f}", diff, fc + fg)
            total += got.size
            mismatch += diff
            failures += fc + fg
    finally:
        call(hip.hipModuleUnload, mod)
    print(f"{len(cases)} cases, {total} elements, {mismatch} different from CpuOps, {failures} out of tolerance")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
