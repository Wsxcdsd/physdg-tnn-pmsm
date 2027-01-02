"""
Step C (Colab Linux CPU Worker):
  1. Compiles deploy/c_inference/physsemi_tnn.c + test_c_inference.c with `gcc -O3 -std=c99`
     and measures real native C99 latency (us/step) & ELF section sizes (`size physsemi_tnn.o`).
  2. Exports deploy/models/physsemi_step_fp32.onnx (opset 17) from PhysSemiStepCell,
     verifies numerical parity against PyTorch FP32 via ONNXRuntime, and benchmarks
     single-step ORT CPU latency (us/step).
  3. Saves ONNX model + JSON report to Google Drive (/PMSM_Thermal_Project/step_c/).
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch

from deploy.export_and_quantize import PhysSemiStepCell
from src.models.physdg_tnn import PhysDGTNN

DRIVE_ROOT = "/content/drive/MyDrive/PMSM_Thermal_Project"
STEP_C_DIR = os.path.join(DRIVE_ROOT, "step_c")
os.makedirs(STEP_C_DIR, exist_ok=True)


def run_c99_benchmark() -> dict:
    c_dir = os.path.join(REPO_ROOT, "deploy", "c_inference")
    obj_path = "/tmp/physsemi_tnn.o"
    bin_path = "/tmp/test_c_inference"

    # 1. Compile object file to inspect exact ELF .text / .data / .bss sizes
    subprocess.run(
        ["gcc", "-O3", "-std=c99", "-c", os.path.join(c_dir, "physsemi_tnn.c"), "-o", obj_path],
        check=True,
    )
    size_out = subprocess.check_output(["size", obj_path], text=True).strip()
    gcc_ver = subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0]

    # 2. Compile and run 100,000-step latency harness (3 trials -> take median)
    subprocess.run(
        [
            "gcc", "-O3", "-std=c99",
            os.path.join(c_dir, "physsemi_tnn.c"),
            os.path.join(c_dir, "test_c_inference.c"),
            "-o", bin_path, "-lm",
        ],
        check=True,
    )
    fp32_us_list, int8_us_list = [], []
    last_out = ""
    for _ in range(5):
        out = subprocess.check_output([bin_path], text=True).strip()
        last_out = out
        m_f = re.search(r"FP32.*\|\s*([\d.]+)\s*us/step", out)
        m_i = re.search(r"INT8.*\|\s*([\d.]+)\s*us/step", out)
        if m_f:
            fp32_us_list.append(float(m_f.group(1)))
        if m_i:
            int8_us_list.append(float(m_i.group(1)))

    # Parse ELF size line
    size_lines = size_out.splitlines()
    elf_text = elf_data = elf_bss = elf_dec = None
    if len(size_lines) >= 2:
        parts = size_lines[1].split()
        elf_text, elf_data, elf_bss, elf_dec = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])

    cpu_model = ""
    if os.path.exists("/proc/cpuinfo"):
        for ln in open("/proc/cpuinfo"):
            if "model name" in ln:
                cpu_model = ln.split(":", 1)[1].strip()
                break

    return {
        "compiler": gcc_ver,
        "cpu_model": cpu_model,
        "elf_size_raw": size_out,
        "elf_text_bytes": elf_text,
        "elf_data_bytes": elf_data,
        "elf_bss_bytes": elf_bss,
        "elf_total_bytes": elf_dec,
        "c99_fp32_us_per_step_median": round(float(np.median(fp32_us_list)), 4),
        "c99_int8_us_per_step_median": round(float(np.median(int8_us_list)), 4),
        "c99_raw_output": last_out,
    }


def run_onnx_export_and_bench() -> dict:
    # Ensure onnx & onnxruntime are installed
    try:
        import onnx  # noqa: F401
        import onnxruntime as ort
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)
        import onnx  # noqa: F401
        import onnxruntime as ort

    ckpt = os.path.join(DRIVE_ROOT, "checkpoints", "TrackB_PhysSemi_Only_s42.pt")
    base = PhysDGTNN(12, 2, 4, 32, 0.5, use_phys_semi=True).eval()
    base.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    step_cell = PhysSemiStepCell(base).eval()

    onnx_local = os.path.join(REPO_ROOT, "deploy", "models", "physsemi_step_fp32.onnx")
    os.makedirs(os.path.dirname(onnx_local), exist_ok=True)

    u_dummy = torch.randn(1, 12, dtype=torch.float32)
    e_dummy = torch.randn(1, 2, dtype=torch.float32)
    x_dummy = torch.full((1, 4), 0.30, dtype=torch.float32)

    torch.onnx.export(
        step_cell,
        (u_dummy, e_dummy, x_dummy),
        onnx_local,
        input_names=["u_t", "e_t", "x_prev"],
        output_names=["x_next"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    onnx_size_kb = os.path.getsize(onnx_local) / 1024.0
    shutil.copy2(onnx_local, os.path.join(STEP_C_DIR, "physsemi_step_fp32.onnx"))

    # Verify numerical parity & latency on ONNXRuntime CPU (single-threaded for fair MCU/edge comparison)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_local, sess_options=opts, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        ref_pt = step_cell(u_dummy, e_dummy, x_dummy).numpy()
    ort_out = sess.run(None, {"u_t": u_dummy.numpy(), "e_t": e_dummy.numpy(), "x_prev": x_dummy.numpy()})[0]
    max_diff_norm = float(np.max(np.abs(ref_pt - ort_out)))
    max_diff_c = max_diff_norm * 200.0

    # Benchmark PyTorch FP32 vs ORT CPU single-step latency (5,000 steps)
    N = 5000
    feed = {"u_t": u_dummy.numpy(), "e_t": e_dummy.numpy(), "x_prev": x_dummy.numpy()}
    for _ in range(200):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(N):
        sess.run(None, feed)
    ort_us = (time.perf_counter() - t0) * 1e6 / N

    with torch.no_grad():
        for _ in range(200):
            step_cell(u_dummy, e_dummy, x_dummy)
        t0 = time.perf_counter()
        for _ in range(N):
            step_cell(u_dummy, e_dummy, x_dummy)
        pt_us = (time.perf_counter() - t0) * 1e6 / N

    return {
        "onnx_size_kb": round(onnx_size_kb, 2),
        "onnxruntime_version": ort.__version__,
        "parity_max_diff_degc": round(max_diff_c, 8),
        "ort_cpu_us_per_step": round(ort_us, 3),
        "pt_cpu_us_per_step_colab": round(pt_us, 3),
    }


def main() -> None:
    print("=== Step C: Native C99 (gcc -O3) & ONNXRuntime Benchmark ===")
    c99_res = run_c99_benchmark()
    onnx_res = run_onnx_export_and_bench()
    report = {"c99": c99_res, "onnx": onnx_res}
    out_json = os.path.join(STEP_C_DIR, "step_c_c99_onnx_report.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Saved {out_json} & {STEP_C_DIR}/physsemi_step_fp32.onnx")


if __name__ == "__main__":
    main()
