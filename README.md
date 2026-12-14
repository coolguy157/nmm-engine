# NMM Engine & AlphaZero (23-Position Nine Men's Morris Variant)

A high-performance game-playing suite for a **23-position Nine Men's Morris variant**, featuring:
1. **Classical Alpha-Beta Engine (`nmm_engine4.py` + `nmm_engine4_c.pyx`):** Cython-accelerated bitboard move generation & static evaluation (`~1.65M evals/sec`), iterative-deepening negamax with LMR, killer/history heuristics, capture quiescence search, opening book (`opening_gen.py`), and a 6-piece retrograde endgame tablebase (`tablebase.py`).
2. **AlphaZero Agent (`alphazero_*.py`):** Residual Network (`AlphaZeroResNet`) with a factored `(src, dst, cap)` policy head, batched virtual-loss PUCT MCTS (`AlphaZeroMCTS`) with 6-piece tablebase leaf resolution, sparse-policy replay buffer, EMA weights, DAgger mixed-opponent training, and a centralized GPU inference server.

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

### Rules & Phases
- **Placement (Drop) Phase:** Players alternate placing `9` pieces each onto any empty intersection (`0..22`).
- **Midgame (Sliding) Phase:** Once all `9` pieces are placed, players slide a piece to an adjacent empty neighbor.
- **Endgame (Flying) Phase:** When a player is reduced to `3` pieces, their pieces may fly to any empty intersection.
- **Mills & Captures (`18` total mills):**
  - *Horizontal (7):* `(0,1,2)`, `(3,4,5)`, `(8,9,10)`, `(11,12,13)`, `(14,15,16)`, `(17,18,19)`, `(20,21,22)`
  - *Vertical (7):* `(0,8,20)`, `(3,9,17)`, `(6,10,14)`, `(15,18,21)`, `(7,11,16)`, `(5,12,19)`, `(2,13,22)`
  - *Diagonal (4):* `(0,3,6)`, `(2,5,7)`, `(14,17,20)`, `(16,19,22)`
  - Completing a mill captures `1` opponent piece not currently in a mill (if all opponent pieces are in mills, no capture occurs).
- **Win / Draw:** A player loses when reduced to `<= 2` pieces or left with no legal moves after the drop phase; threefold repetition or exceeding the ply limit is a draw.

---

## Repository Layout

| File | Purpose |
| :--- | :--- |
| `nmm_engine4.py` / `nmm_engine4_c.pyx` | Cython-accelerated classical alpha-beta engine (`NMMGrandmasterEngine4`) |
| `tablebase.py` / `tb.bin` | 6-piece retrograde endgame tablebase (`7,694,283` canonical positions) |
| `opening_gen.py` / `opening_book.pickle` | Canonicalized opening book generator |
| `optimizer3.py` | Multiprocess genetic heuristic-weight tuner |
| `benchmark_speed.py` | Pure-Python vs. Cython move-gen, static eval, and search benchmarks |
| `alphazero_net.py` | `8`-plane `7x7` board encoding and `AlphaZeroResNet` (`factored` or `flat` policy head) |
| `alphazero_mcts.py` | Batched PUCT MCTS with virtual loss and 6-piece tablebase leaf lookup |
| `alphazero_selfplay.py` | Self-play (`play_selfplay_game`), DAgger (`play_dagger_game`), and rollout benchmark |
| `alphazero_train.py` | Training loop with centralized GPU inference server, sparse `ReplayBuffer`, `EMAModel`, and best-checkpoint tracking |
| `alphazero_eval.py` | Paired-opening (`--opening-plies`) evaluation vs. depth-7 minimax and checkpoint Arena (`--vs-checkpoint`) |

---

## Workstation Setup (Threadripper 7975WX + 255 GB RAM + RTX A4000)

1. **Clone & create virtual environment**
   ```powershell
   git clone https://github.com/coolguy157/nmm-engine.git
   cd nmm-engine
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install CUDA PyTorch & build Cython extensions**
   ```powershell
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   pip install numpy cython setuptools wheel
   python setup.py build_ext --inplace
   python -c "import torch, nmm_engine4_c; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```

3. **Run AlphaZero training (GPU inference server + 32 CPU workers)**
   On CUDA, `--workers > 1` automatically starts a centralized GPU inference server that coalesces MCTS leaf batches across all CPU workers onto the RTX A4000:
   ```powershell
   # Stage 1: DAgger + Self-Play with factored policy head & 128ch/8-block ResNet
   python alphazero_train.py --iterations 300 --games-per-iter 128 --sims 160 --batch-size-mcts 32 --epochs 5 --steps-per-epoch 100 --batch-size 512 --lr 1e-3 --channels 128 --blocks 8 --policy-mode factored --dagger-ratio 0.5 --dagger-depth 6 --dagger-time 0.08 --ema-decay 0.99 --workers 32 --buffer-capacity 2000000 --eval-every 20 --eval-games 30 --eval-sims 160 --eval-opening-plies 4 --checkpoint checkpoints/alphazero_a4000.pt
   ```

   To resume and anneal DAgger down to refine beyond the teacher:
   ```powershell
   python alphazero_train.py --iterations 1000 --games-per-iter 128 --sims 200 --batch-size-mcts 32 --epochs 5 --steps-per-epoch 100 --batch-size 512 --lr 5e-4 --dagger-ratio 0.1 --dagger-depth 6 --ema-decay 0.99 --workers 32 --buffer-capacity 2000000 --eval-every 25 --eval-games 40 --eval-sims 200 --eval-opening-plies 4 --checkpoint checkpoints/alphazero_a4000.pt --resume
   ```

---

## Evaluation & Benchmarks

```powershell
# Evaluate against depth-7 minimax across 40 paired random openings
python alphazero_eval.py --checkpoint checkpoints/alphazero_best.pt --games 40 --sims 200 --depth 7 --opening-plies 4

# Head-to-head Arena between two checkpoints
python alphazero_eval.py --checkpoint checkpoints/alphazero_a4000.pt --vs-checkpoint checkpoints/alphazero_best.pt --games 40 --sims 200 --opening-plies 4

# Engine move-gen, static eval, and search throughput benchmark
python benchmark_speed.py
```
