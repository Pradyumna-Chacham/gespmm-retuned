#!/usr/bin/env bash
# GPU part, P0, G9 (docs/review/GPU.md): conda envs for the end-to-end GCN baselines. Submits two Slurm jobs
# (installs and source builds stay off the login node):
#   gespmm-dgl : python 3.11, torch 2.4.0 + cu124, DGL 2.4.0 (official wheels), PyG. For the RTX 4060 Ti (Ada),
#                where those wheels support the GPU. Smoke test: DGL's sum aggregation == torch.sparse.mm.
#   gespmm-pyg : a clone of `gespmm` (torch 2.11 + cu128, runs on Blackwell) + PyG + torch_sparse built from its
#                source against cu128 (no wheels for this torch). Smoke test on a 5060 Ti.
#   bash scripts/sprint/gpu_p0_g9_envs.sh        (ARC login node; submits only)
# Logs: logs/g9env_*.out. Re-running skips an env that already exists.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs

SMOKE='
import torch, time
torch.manual_seed(0)
n, e, f = 20000, 200000, 64
src = torch.randint(0, n, (e,), device="cuda"); dst = torch.randint(0, n, (e,), device="cuda")
X = torch.randn(n, f, device="cuda")
A = torch.sparse_coo_tensor(torch.stack([dst, src]), torch.ones(e, device="cuda"), (n, n)).coalesce().to_sparse_csr()
ref = torch.sparse.mm(A, X)
'

a=$(sbatch --parsable -J gespmm-g9dgl -p rtx4060ti16g -N 1 --exclusive -t 01:00:00 -o logs/g9env_dgl_%j.out --wrap "
set -euo pipefail
source \$HOME/miniforge3/etc/profile.d/conda.sh
export PIP_NO_CACHE_DIR=1
conda env list | grep -qE '^gespmm-dgl\\s' || conda create -y -n gespmm-dgl python=3.11 numpy scipy pandas
conda activate gespmm-dgl
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
pip install dgl==2.4.0 -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
pip install torch_geometric
nvidia-smi --query-gpu=name --format=csv,noheader
python - <<'EOF'
$SMOKE
import dgl, dgl.function as fn
g = dgl.graph((src, dst), num_nodes=n)
g.ndata['h'] = X
g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'o'))
print('dgl', dgl.__version__, 'torch', torch.__version__, 'max |dgl - torch.sparse| =', (g.ndata['o'] - ref).abs().max().item())
EOF
conda clean -afy >/dev/null")

b=$(sbatch --parsable -J gespmm-g9pyg -p rtx5060ti16g -N 1 --exclusive -t 01:30:00 -o logs/g9env_pyg_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
export PIP_NO_CACHE_DIR=1
conda env list | grep -qE '^gespmm-pyg\\s' || conda create -y -n gespmm-pyg --clone gespmm
conda activate gespmm-pyg
pip install torch_geometric
TORCH_CUDA_ARCH_LIST='8.9;12.0' FORCE_CUDA=1 MAX_JOBS=16 pip install --no-build-isolation torch_scatter torch_sparse
nvidia-smi --query-gpu=name --format=csv,noheader
python - <<'EOF'
$SMOKE
import torch_sparse, torch_geometric
from torch_sparse import SparseTensor
S = SparseTensor(row=dst, col=src, value=torch.ones(e, device='cuda'), sparse_sizes=(n, n)).coalesce()
out = S.matmul(X)
print('torch_sparse', torch_sparse.__version__, 'pyg', torch_geometric.__version__, 'torch', torch.__version__, 'max |torch_sparse - torch.sparse| =', (out - ref).abs().max().item())
EOF
conda clean -afy >/dev/null")
echo "g9 dgl env ${a%%;*}  pyg env ${b%%;*}"
