#!/usr/bin/env bash
# GPU part, P0, G9 (docs/review/GPU.md): environments for the end-to-end GCN baselines, as two Slurm jobs
# (installs and source builds stay off the login node). Layout and the 40 GB home-quota reason: g9_env_lib.sh.
#   dgl : DGL 2.4.0 + torch 2.4.0 cu124 on an RTX 4060 Ti node's local disk (the wheels support Ada, not sm_120).
#   pyg : `gespmm` env + ~/gespmm-ext/pyg overlay (torch_geometric, torch_scatter / torch_sparse if they build).
# Each runs a smoke test: sum aggregation == torch.sparse.mm on a random 20k-node graph.
#   bash scripts/sprint/gpu_p0_g9_envs.sh        (ARC login node; submits only)
# Logs: logs/g9env_*.out.
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs

SMOKE='
import torch
torch.manual_seed(0)
n, e, f = 20000, 200000, 64
src = torch.randint(0, n, (e,), device="cuda"); dst = torch.randint(0, n, (e,), device="cuda")
X = torch.randn(n, f, device="cuda")
A = torch.sparse_coo_tensor(torch.stack([dst, src]), torch.ones(e, device="cuda"), (n, n)).coalesce().to_sparse_csr()
ref = torch.sparse.mm(A, X)
print(torch.cuda.get_device_name(), "torch", torch.__version__)
'

a=$(sbatch --parsable -J gespmm-g9dgl -p rtx4060ti16g -N 1 --exclusive -t 01:00:00 -o logs/g9env_dgl_%j.out --wrap "
set -eo pipefail
source scripts/sprint/g9_env_lib.sh
g9_dgl_env
python - <<'EOF'
$SMOKE
import dgl, dgl.function as fn
g = dgl.graph((src, dst), num_nodes=n)
g.ndata['h'] = X
g.update_all(fn.copy_u('h', 'm'), fn.sum('m', 'o'))
print('dgl', dgl.__version__, 'max |dgl - torch.sparse| =', (g.ndata['o'] - ref).abs().max().item())
EOF")

b=$(sbatch --parsable -J gespmm-g9pyg -p rtx5060ti16g -N 1 --exclusive -t 01:30:00 -o logs/g9env_pyg_%j.out --wrap "
set -eo pipefail
source scripts/sprint/g9_env_lib.sh
g9_pyg_env
python - <<'EOF'
$SMOKE
import torch_geometric
from torch_geometric.utils import scatter
out = scatter(X[src], dst, dim=0, dim_size=n, reduce='sum')
print('pyg', torch_geometric.__version__, 'max |pyg scatter - torch.sparse| =', (out - ref).abs().max().item())
try:
    import torch_sparse
    from torch_sparse import SparseTensor
    S = SparseTensor(row=dst, col=src, value=torch.ones(e, device='cuda'), sparse_sizes=(n, n)).coalesce()
    print('torch_sparse', torch_sparse.__version__, 'max |torch_sparse - torch.sparse| =', (S.matmul(X) - ref).abs().max().item())
except Exception as ex:
    print('torch_sparse unavailable:', ex)
EOF")
echo "g9 dgl env ${a%%;*}  pyg env ${b%%;*}"
