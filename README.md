# NMM Engine & AlphaZero (23-Position Nine Men's Morris Variant)

Classical Cython-accelerated alpha-beta engine (`nmm_engine4.py` / `nmm_engine4_c.pyx`), 6-piece retrograde endgame tablebase (`tablebase.py`), and AlphaZero ResNet + batched MCTS training pipeline (`alphazero_*.py`).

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

3. **Run AlphaZero training (GPU inference server + 32+ CPU workers)**
   On CUDA, `--workers > 1` automatically starts a centralized GPU inference server that coalesces MCTS leaf batches across all CPU workers onto the RTX A4000:
   ```powershell
   # Stage 1: DAgger + Self-Play with factored policy head & 128ch/8-block ResNet
   python alphazero_train.py --iterations 300 --games-per-iter 128 --sims 160 --batch-size-mcts 32 --epochs 5 --steps-per-epoch 100 --batch-size 512 --lr 1e-3 --channels 128 --blocks 8 --policy-mode factored --dagger-ratio 0.5 --dagger-depth 6 --dagger-time 0.08 --ema-decay 0.99 --workers 32 --buffer-capacity 2000000 --eval-every 20 --eval-games 30 --eval-sims 160 --eval-opening-plies 4 --checkpoint checkpoints/alphazero_a4000.pt
   ```

   To resume and anneal DAgger down to pure self-play:
   ```powershell
   python alphazero_train.py --iterations 1000 --games-per-iter 128 --sims 200 --batch-size-mcts 32 --epochs 5 --steps-per-epoch 100 --batch-size 512 --lr 5e-4 --dagger-ratio 0.1 --dagger-depth 6 --ema-decay 0.99 --workers 32 --buffer-capacity 2000000 --eval-every 25 --eval-games 40 --eval-sims 200 --eval-opening-plies 4 --checkpoint checkpoints/alphazero_a4000.pt --resume
   ```

4. **Evaluate against Depth-7 Minimax or Arena**
   ```powershell
   python alphazero_eval.py --checkpoint checkpoints/alphazero_best.pt --games 40 --sims 200 --depth 7 --opening-plies 4
   python alphazero_eval.py --checkpoint checkpoints/alphazero_a4000.pt --vs-checkpoint checkpoints/alphazero_best.pt --games 40 --sims 200 --opening-plies 4
   ```
