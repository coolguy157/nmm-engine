# NMM Engine & AlphaZero (23-Position Nine Men's Morris Variant)

A game-playing suite for a **23-position Nine Men's Morris variant**, pairing a Cython-accelerated bitboard alpha-beta engine with a lockless shared-memory transposition table (`NMMGrandmasterEngine4`) and a batched PUCT AlphaZero agent (`AlphaZeroResNet` + `AlphaZeroMCTS`) backed by a 6-piece retrograde endgame tablebase.

---

## Results & Benchmarks (With Conditions)

![Cython vs. Pure-Python Throughput Benchmarks](assets/eval_chart.png)

| Component | Result | Conditions & Verification |
| :--- | :--- | :--- |
| **Cython Static Eval (`nmm_engine4_c`)** | **1.70M evals/sec (15.10x)** | `500,000` evals on complex midgame (`1,700,727/s` Cython vs. `112,620/s` pure Python `NMMGrandmasterEngine`, `benchmark_speed.py`) |
| **Cython Move Gen (`nmm_engine4_c`)** | **7.51M moves/sec (3.93x)** | `50,000` iters × 3 game phases (`195,807` states/s vs. `49,801` states/s pure Python, `benchmark_speed.py`) |
| **Cython Full Search (`NMMGrandmasterEngine4`)** | **47.8 kNPS** | `3.00s` iterative-deepening negamax on complex midgame (`143,360` nodes, `139,361` evals) |
| **Centralized GPU Inference Server** | **98.0 transitions/sec** | `5,322` transitions in `54.32s` (`iter 121/300`, `workers=32`, `games=128`, `sims=160`, `batch_size_mcts=32`, `tb=True`, mixed DAgger/self-play) |
| **Endgame Tablebase (`tablebase.py` / `tb.bin`)** | **7,694,283 positions** | Exact 6-piece retrograde WDL/DTZ tablebase used for leaf resolution in MCTS (`tb=True`) and alpha-beta |

---

## Architecture Highlights

1. **Cython Bitboard Engine & Lockless Shared Transposition Table (`nmm_engine4.py` + `nmm_engine4_c.pyx`):**
   - 23-bit integer bitboards with precomputed mill/neighbor masks, iterative-deepening negamax, Late Move Reductions (LMR), killer/history move ordering, capture quiescence search, canonicalized opening book (`opening_gen.py`), and 6-piece tablebase probing.
   - **Lockless Shared-Memory Transposition Table (`create_shared_tt_state` / `_tt_probe` / `_tt_store`):** `4,194,304` (`1 << 22`) slots backed by `multiprocessing.Array(..., lock=False)` across parallel arrays (`tt_keys`, `tt_vals`, `tt_depths`, `tt_flags`, `tt_src`, `tt_dst`) with XOR-folded 64-bit key indexing (`tt_index`). `_tt_store` uses depth-preferred replacement and publishes `tt_keys[idx]` last; `_tt_probe` re-checks `tt_keys[idx] == state_key` after reading payload fields to reject torn reads without locks, fronted by a `30,000`-entry per-process `tt_local` cache.
2. **Multi-Process Self-Play & Centralized GPU Inference (`alphazero_train.py` + `alphazero_gpu_worker.py`):**
   - **Torch-free CPU workers:** When `--workers > 1` on CUDA (or `--gpu-server`), each CPU worker (`gpu_worker_loop`) runs in an isolated, torch-free OS process and routes `predict_batch` calls through `PipeModelProxy` over a dedicated point-to-point duplex `mp.Pipe`.
   - **Batched GPU coalescing:** The main GPU process polls ready pipes via `multiprocessing.connection.wait(main_conns, timeout=0.01)`, concatenates incoming leaf batches (up to `512` states per forward pass), executes a single batched GPU `predict_batch` call, and scatters `(logits, values)` back to each worker.
3. **6-Piece Retrograde Tablebase Leaf Resolution (`tablebase.py` + `alphazero_mcts.py`):**
   During MCTS expansion (`use_tablebase=True`), any leaf reaching `<= 6` total pieces with `0` drops remaining resolves directly against `tb.bin` (`7,694,283` canonical positions), replacing noisy neural value estimates with exact endgame values.
4. **Paired-Opening Evaluation Harness (`alphazero_eval.py`):**
   Supports alternating White/Black paired openings (`--opening-plies 4`) against both the pure-Python baseline (`--opponent toy`) and full Depth-7 Cython Engine4 (`--opponent grandmaster`), as well as checkpoint-vs-checkpoint Arena matches (`--vs-checkpoint`).

---

## Workflow (In Order)

### 1. Clone & Set Up Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/coolguy157/nmm-engine.git
cd nmm-engine
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS (bash):**
```bash
git clone https://github.com/coolguy157/nmm-engine.git
cd nmm-engine
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies & Build Cython Extensions

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124   # or cpu wheel
pip install -r requirements.txt
python setup.py build_ext --inplace
python -c "import torch, nmm_engine4_c; print('CUDA:', torch.cuda.is_available())"
```

### 3. Train AlphaZero (Centralized GPU Inference Server + 32 CPU Workers)

```bash
# Stage 1: DAgger + Self-Play (factored policy head, 128ch/8-block ResNet)
python alphazero_train.py --iterations 300 --games-per-iter 128 --sims 160 --batch-size-mcts 32 --epochs 5 --steps-per-epoch 100 --batch-size 512 --lr 1e-3 --channels 128 --blocks 8 --policy-mode factored --dagger-ratio 0.5 --dagger-depth 6 --dagger-time 0.08 --ema-decay 0.99 --workers 32 --buffer-capacity 2000000 --eval-every 20 --eval-games 30 --eval-sims 160 --eval-opening-plies 4 --checkpoint checkpoints/alphazero_gpu.pt

# Stage 2: Resume & anneal DAgger ratio down to refine via self-play
python alphazero_train.py --iterations 1000 --games-per-iter 128 --sims 200 --batch-size-mcts 32 --epochs 5 --steps-per-epoch 100 --batch-size 512 --lr 5e-4 --dagger-ratio 0.1 --dagger-depth 6 --ema-decay 0.99 --workers 32 --buffer-capacity 2000000 --eval-every 25 --eval-games 40 --eval-sims 200 --eval-opening-plies 4 --checkpoint checkpoints/alphazero_gpu.pt --resume
```

### 4. Evaluate & Benchmark

```bash
# Pure-Python vs. Cython move-gen, static eval, and search throughput
python benchmark_speed.py

# Evaluate against Depth-7 Cython Engine4 (paired openings)
python alphazero_eval.py --checkpoint checkpoints/alphazero_best.pt --opponent grandmaster --depth 7 --games 40 --sims 200 --opening-plies 4

# Head-to-head Arena between two checkpoints
python alphazero_eval.py --checkpoint checkpoints/alphazero_gpu.pt --vs-checkpoint checkpoints/alphazero_best.pt --games 40 --sims 200 --opening-plies 4
```

---

## The 23-Position Nine Men's Morris Variant

Unlike standard 24-position Nine Men's Morris, this variant omits the top-center node on the inner square (`23` intersections indexed `0..22`), adds **4 corner diagonals** (`0-3-6`, `2-5-7`, `14-17-20`, `16-19-22`), and connects `6` directly to `7` across the top of the inner ring:

```text
 0 ------------ 1 ------------ 2
 | \            |            / |
 |   3 -------- 4 -------- 5   |
 |   | \                 / |   |
 |   |   6 ----------- 7   |   |
 |   |   |             |   |   |
 8 - 9 - 10           11 - 12- 13
 |   |   |             |   |   |
 |   |  14 --- 15 --- 16   |   |
 |   | /        |        \ |   |
 |  17 -------- 18 ------- 19  |
 | /            |            \ |
20 ----------- 21 ----------- 22
```

- **Drop Phase:** Players alternate placing `9` pieces each onto any empty intersection (`0..22`).
- **Sliding & Flying:** Once all `9` pieces are placed, pieces slide to adjacent empty neighbors; at `3` pieces, pieces may fly to any empty intersection.
- **Mills (`18` total):** `7` horizontal, `7` vertical, and `4` diagonal. Completing a mill captures `1` opponent piece not in a mill (if all opponent pieces are in mills, no capture occurs).
- **Win / Draw:** A player loses when reduced to `<= 2` pieces or with no legal moves after the drop phase; threefold repetition or exceeding the ply limit is a draw.

---

## Repository Layout

| File / Directory | Purpose |
| :--- | :--- |
| `nmm_engine4.py` / `nmm_engine4_c.pyx` | Cython-accelerated alpha-beta engine (`NMMGrandmasterEngine4`) with LMR, killer/history, quiescence |
| `toy_minimax.py` | Pure-Python baseline alpha-beta minimax (`PurePythonMinimax`) with no search/Cython/TB optimizations |
| `tablebase.py` / `tb.bin` | 6-piece retrograde endgame tablebase (`7,694,283` canonical positions) |
| `opening_gen.py` / `opening_book.pickle` | Canonicalized opening book generator |
| `alphazero_net.py` | `8`-plane `7x7` board encoding and `AlphaZeroResNet` (`factored` or `flat` policy head) |
| `alphazero_mcts.py` | Batched PUCT MCTS with virtual loss and 6-piece tablebase leaf lookup |
| `alphazero_selfplay.py` / `alphazero_gpu_worker.py` | Self-play, DAgger, and torch-free CPU workers (`PipeModelProxy`) |
| `alphazero_train.py` | Training loop with centralized GPU inference server, sparse `ReplayBuffer`, and `EMAModel` |
| `alphazero_eval.py` | Paired-opening evaluation (`--opponent toy|grandmaster`) and checkpoint Arena (`--vs-checkpoint`) |
| `benchmark_speed.py` | Pure-Python vs. Cython move-gen, static eval, and search throughput benchmarks |
| `optimizer3.py` | Multiprocess genetic heuristic-weight tuner |
| `tests/` | Unit and regression tests for engine, drops, mill captures, opening book, and tablebase |
| `archive/` | Legacy diagnostic (`diag*.py`), match (`fight*.py`), validation, and prototype scripts |
