import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"  # Set before importing Numba

import time, json, hashlib, math
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Aknur"
STUDENT_ID = 230103324
assert (os.cpu_count() or 1) >= 4, "Use a local machine with at least 4 logical cores."

@njit(parallel=True)
def omp_probe():
    s = 0
    for i in prange(64):
        s += get_thread_id() + 1
    return s

omp_probe()
assert nb.threading_layer() == "omp", f"OpenMP backend required; got {nb.threading_layer()}"

rng = np.random.default_rng(STUDENT_ID)
N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

indices = rng.integers(0, BINS_T1, N_T1, dtype=np.int32)
weights = rng.uniform(0.25, 2.50, N_T1).astype(np.float64)

# TASK 1
@njit(parallel=True)
def buggy_hist_omp(idx, w, nbins):
    h = np.zeros(nbins, np.int64)
    sums = np.zeros(nbins, np.float64)
    for i in prange(idx.size):
        b = idx[i]
        h[b] += 1
        sums[b] += w[i]
    return h, sums

@njit(parallel=True)
def safe_hist_omp(idx, w, nbins):
    nt = get_num_threads()
    private_h = np.zeros((nt, nbins), np.int64)
    private_w = np.zeros((nt, nbins), np.int64)
    hits = np.zeros(nt, np.int64)
    scale = np.int64(1_000_000_000)
    for i in prange(idx.size):
        tid = get_thread_id()
        b = idx[i]
        private_h[tid, b] += 1
        private_w[tid, b] += np.int64(np.rint(w[i] * scale))
        hits[tid] += 1
    h = np.zeros(nbins, np.int64)
    sums = np.zeros(nbins, np.float64)
    for t in range(nt):
        for b in range(nbins):
            h[b] += private_h[t, b]
            sums[b] += private_w[t, b]
    return h, sums / scale, hits

# TASK 2
@njit(parallel=True)
def unpadded_state_omp(iters, seed):
    nt = get_num_threads()
    state = np.zeros(nt, np.int64)
    for k in prange(nt):
        tid = get_thread_id()
        x = np.int64(seed + tid * 1315423911)
        for j in range(iters):
            x = (x * np.int64(6364136223846793005) +
                 np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] = state[tid] ^ (x >> 17)
    return state

@njit(parallel=True)
def padded_state_omp(iters, seed, stride):
    nt = get_num_threads()
    state = np.zeros((nt, stride), np.int64)
    for k in prange(nt):
        tid = get_thread_id()
        x = np.int64(seed + tid * 1315423911)
        for j in range(iters):
            x = (x * np.int64(6364136223846793005) +
                 np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid, 0] = state[tid, 0] ^ (x >> 17)
    return state

# TASK 3
work = np.array([40 + ((r * 7919 + STUDENT_ID) % SKEW_MOD) ** 2
                 for r in range(ROWS_T3)], dtype=np.int32)

@njit
def row_score(r, units):
    total = 0.0
    for k in range(units):
        x = r * 0.001 + k * 0.0001
        total += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
    return total

@njit(parallel=True)
def static_skew_omp(units):
    out = np.zeros(units.size, np.float64)
    ops = np.zeros((get_num_threads(), 8), np.int64)
    for r in prange(units.size):
        tid = get_thread_id()
        out[r] = row_score(r, units[r])
        ops[tid, 0] += units[r]
    return out, ops[:, 0].copy()

def balanced_queues(units, nt):
    # Deterministic longest-processing-time-first greedy queue assignment.
    order = np.argsort(units)[::-1]
    loads = [0] * nt
    queues = [[] for _ in range(nt)]
    for r in order:
        t = min(range(nt), key=lambda x: loads[x])
        queues[t].append(int(r))
        loads[t] += int(units[r])
    width = max(len(q) for q in queues)
    arr = np.full((nt, width), -1, np.int64)
    for t, q in enumerate(queues):
        arr[t, :len(q)] = q
    return arr

@njit(parallel=True)
def balanced_skew_omp(units, queues):
    nt = get_num_threads()
    out = np.zeros(units.size, np.float64)
    ops = np.zeros((nt, 8), np.int64)
    for q in prange(nt):
        tid = get_thread_id()
        for j in range(queues.shape[1]):
            r = queues[q, j]
            if r >= 0:
                out[r] = row_score(r, units[r])
                ops[tid, 0] += units[r]
    return out, ops[:, 0].copy()

# TASK 4
def initial_grid():
    u = np.zeros((GRID_H, GRID_W), np.float64)
    u[0, :] = 100.0
    u[-1, :] = -50.0
    u[:, 0] = 25.0 * np.sin(np.linspace(0, np.pi, GRID_H))
    u[:, -1] = 75.0 * np.cos(np.linspace(0, np.pi / 2, GRID_H))
    return u

@njit(parallel=True)
def sor_red_black_step(u, omega):
    h, w = u.shape
    local = np.zeros((get_num_threads(), 8), np.float64)
    for r in prange(1, h - 1):
        tid = get_thread_id()
        md = 0.0
        for c in range(1, w - 1):
            if (r + c) % 2 == 0:
                old = u[r, c]
                new = (1.0 - omega) * old + 0.25 * omega * (
                    u[r-1,c] + u[r+1,c] + u[r,c-1] + u[r,c+1])
                u[r,c] = new
                md = max(md, abs(new-old))
        local[tid, 0] = max(local[tid, 0], md)
    # The end of the first prange is the red/black synchronization barrier.
    for r in prange(1, h - 1):
        tid = get_thread_id()
        md = 0.0
        for c in range(1, w - 1):
            if (r + c) % 2 == 1:
                old = u[r, c]
                new = (1.0 - omega) * old + 0.25 * omega * (
                    u[r-1,c] + u[r+1,c] + u[r,c-1] + u[r,c+1])
                u[r,c] = new
                md = max(md, abs(new-old))
        local[tid, 0] = max(local[tid, 0], md)
    return np.max(local[:, 0])

@njit
def sor_serial(u, omega, sweeps):
    h, w = u.shape
    for _ in range(sweeps):
        for color in range(2):
            for r in range(1, h-1):
                for c in range(1, w-1):
                    if (r+c) % 2 == color:
                        old = u[r,c]
                        u[r,c] = (1.0-omega)*old + 0.25*omega*(
                            u[r-1,c]+u[r+1,c]+u[r,c-1]+u[r,c+1])
    return u

@njit
def solve_pde_omp(u, omega, sweeps):
    residual = 0.0
    for _ in range(sweeps):
        residual = sor_red_black_step(u, omega)
    return u, residual

def measure(fn, *args):
    t0 = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - t0

def main():
    print("OpenMP backend:", nb.threading_layer(), "| CPU logical cores:", os.cpu_count())
    print("Student ID:", STUDENT_ID, "| Array N:", N_T1, "| Grid:", GRID_H, "x", GRID_W)

    # Task 1: ten empirical buggy runs and safe private-buffer verification.
    set_num_threads(8)
    lost = []
    for _ in range(10):
        hb, _ = buggy_hist_omp(indices, weights, BINS_T1)
        lost.append(int(N_T1 - hb.sum()))
    ref_h = np.bincount(indices, minlength=BINS_T1)
    ref_w = np.bincount(indices, weights=weights, minlength=BINS_T1)
    task1 = {}
    for nt in (1,2,4,8):
        set_num_threads(nt)
        h, ws, hits = safe_hist_omp(indices, weights, BINS_T1)
        assert np.array_equal(h, ref_h)
        assert np.max(np.abs(ws-ref_w)) < 0.01
        task1[nt] = {"active_workers": int(np.count_nonzero(hits)), "counts_match": True}
    print("\\nTASK 1 lost counts (10 runs):", lost)
    print("TASK 1 safe verification:", task1)

    # Task 2: warm-up, timings, and exact output comparison.
    task2 = {}
    for nt in (1,2,4,8):
        set_num_threads(nt)
        unpadded_state_omp(1000, STUDENT_ID)
        _, tu = measure(unpadded_state_omp, ITERS_T2, STUDENT_ID)
        a = unpadded_state_omp(ITERS_T2, STUDENT_ID)
        _, tp = measure(padded_state_omp, ITERS_T2, STUDENT_ID, PAD_STRIDE)
        b = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)[:,0]
        if not np.array_equal(a, b):
            print(f"TASK 2 mismatch at {nt} threads")
            print("unpadded:", a)
            print("padded:  ", b)
            print("difference:", a - b)
            raise AssertionError(f"padded != unpadded at {nt} threads")
        task2[nt] = {"unpadded_sec": tu, "padded_sec": tp}
    print("\\nTASK 2 timings:", json.dumps(task2, indent=2))
    pad_speedup8 = task2[8]["unpadded_sec"] / task2[8]["padded_sec"]

    # Task 3: static versus balanced queues, validate numerical equality.
    task3 = {}
    for nt in (1,2,4,8):
        set_num_threads(nt)
        _, ts = measure(static_skew_omp, work)
        so, sop = static_skew_omp(work)
        queues = balanced_queues(work, nt)
        _, tb = measure(balanced_skew_omp, work, queues)
        bo, bop = balanced_skew_omp(work, queues)
        assert np.max(np.abs(so-bo)) < 1e-11
        active = bop[bop > 0]
        ratio = float(active.max()/active.min()) if active.size else 0.0
        sactive = sop[sop > 0]
        sratio = float(sactive.max()/sactive.min()) if sactive.size else 0.0
        task3[nt] = {"static_sec": ts, "balanced_sec": tb,
                     "static_imbalance": sratio, "balanced_imbalance": ratio,
                     "active_threads": int(active.size)}
    print("\\nTASK 3:", json.dumps(task3, indent=2))

    # Task 4: 600 Red-Black SOR sweeps, thread scaling and serial agreement.
    sweeps = 600
    serial, serial_t = measure(sor_serial, initial_grid(), OMEGA, sweeps)
    task4 = {}
    grids = {}
    for nt in (1,2,4,8):
        set_num_threads(nt)
        sor_red_black_step(np.zeros((16,16),np.float64), OMEGA)  # compile warm-up
        (grid, residual), elapsed = measure(solve_pde_omp, initial_grid(), OMEGA, sweeps)
        diff = float(np.max(np.abs(grid-serial)))
        assert diff < 1e-9, f"Task 4 mismatch at {nt} threads: {diff}"
        grids[nt] = grid.copy()
        task4[nt] = {"seconds": elapsed, "max_abs_diff": diff,
                     "final_max_delta": float(residual)}
    base = task4[1]["seconds"]
    for nt in task4:
        task4[nt]["speedup_vs_1_thread"] = base/task4[nt]["seconds"]
    print("\\nTASK 4:", json.dumps(task4, indent=2))

    # Required diagnostic explanations.
    DIAGNOSIS_T1 = ("The histogram contains a read-modify-write race: two workers may read "
        "the same bin value and overwrite one another's increments. Thread-private buffers "
        "give each worker its own row, removing concurrent writes to the same bin. The rows "
        "are merged after the parallel loop in a fixed order. Floating-point addition is not "
        "associative, so different addition orders can change low-order bits. This implementation "
        "uses scaled integer accumulation for weighted sums to make the merge deterministic.")
    DIAGNOSIS_T2 = ("False sharing occurs when independent thread variables occupy the same "
        "64-byte cache line. Although threads update different elements, the cache-coherence "
        "protocol transfers exclusive ownership of the line between cores. MESI invalidations "
        "can therefore reduce scaling. Padding separates active values into different cache "
        "lines while keeping the arithmetic work unchanged. The equality check verifies that "
        "the memory-layout change does not change the computed state.")
    DIAGNOSIS_T3 = ("Static contiguous scheduling can assign different amounts of work because "
        "row costs are non-uniform. Some threads finish early and wait at the loop barrier. "
        "The balanced scheduler sorts rows by estimated cost and greedily assigns each row to "
        "the currently least-loaded queue. This aims to reduce differences in total operations "
        "per worker. The output comparison verifies that changing the schedule does not change "
        "the row scores.")
    for d in (DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3):
        assert len(d) >= 80

    checksum = (f"{STUDENT_ID}|{int(ref_h.sum())}|{float(ref_w.sum()):.4f}|"
                f"{int(np.bitwise_xor.reduce(grids[8].view(np.int64).ravel()))}|"
                f"{float(static_skew_omp(work)[0].sum()):.6f}|{float(grids[8].sum()):.6f}")
    digest = hashlib.sha256(checksum.encode()).hexdigest()[:20].upper()
    bundle = {"instructor":"Sufyan bin Uzayr", "student_name":STUDENT_NAME,
        "student_id":STUDENT_ID, "omp_layer":nb.threading_layer(),
        "cpu_cores":os.cpu_count(), "verification_digest":digest,
        "task1_lost_counts_10_runs":lost,
        "task2_padding_speedup_8_threads":pad_speedup8,
        "task3_balanced_imbalance_8_threads":task3[8]["balanced_imbalance"],
        "task4_speedup_8_vs_1":task4[8]["speedup_vs_1_thread"]}
    with open("openmp_lab_results.json","w") as f:
        json.dump(bundle,f,indent=2)
    with open("openmp_lab_diagnostics.txt","w") as f:
        f.write("DIAGNOSIS_T1\\n"+DIAGNOSIS_T1+"\\n\\n")
        f.write("DIAGNOSIS_T2\\n"+DIAGNOSIS_T2+"\\n\\n")
        f.write("DIAGNOSIS_T3\\n"+DIAGNOSIS_T3+"\\n")
    print("\\nFINAL VERIFICATION BUNDLE:")
    print(json.dumps(bundle,indent=2))
    print("Saved openmp_lab_results.json and openmp_lab_diagnostics.txt")

if __name__ == "__main__":
    main()
