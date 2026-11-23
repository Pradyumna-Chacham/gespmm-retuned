#!/usr/bin/env bash
# GPU part, O2 (docs/review/O2_SPEC.md): software-pipelined inner loop (`pipe` knob), row split and merge path.
#   bash scripts/sprint/gpu_o2.sh build     one job: build-arc, ctest (kernels incl. bit-identity), SASS LDG/FFMA counts, smoke
#   bash scripts/sprint/gpu_o2.sh full      the array over all 118 (results/raw/O2), with build-arc as built
# (ARC login node, after scripts/sync_arc.sh; submits only)
set -euo pipefail
cd "$(dirname "$0")/../.."
command -v sbatch >/dev/null || { echo "run on the ARC login node"; exit 1; }
mkdir -p logs
MAN="$HOME/gespmm-data/manifests/nov2026/all.txt"
# M: a fixed merge config, so the merge kernel is measured on every matrix, not only where R1 picks merge path.
M=crc_cf2_rpb4_v1_ldg1_sw0_mp32
V="cusparse,auto,auto_pp1,auto_pp2,auto_pp3,$M,${M}_pp1,${M}_pp2,${M}_pp3"

# Python blocks run inside the job (written with double quotes only, no backslashes or dollar signs).
read -r -d '' SASSPY <<'EOF' || true
import os, re, shutil, subprocess
out = subprocess.run(["cuobjdump", "-arch", "sm_120", "-sass", "build-arc/bench_gpu"], capture_output=True, text=True).stdout
funcs = {}
cur = None
for line in out.splitlines():
    m = re.search(r"Function : (\S+)", line)
    if m:
        cur = m.group(1)
        funcs[cur] = [0, 0]
        continue
    if cur:
        if re.search(r"\bLDG[.\s]", line):
            funcs[cur][0] += 1
        if re.search(r"\bFFMA[.\s]", line):
            funcs[cur][1] += 1
names = [n for n in funcs if "merge_spmm" in n or "3crc" in n]
dem = {n: n for n in names}
for tool in ("c++filt", "cu++filt"):
    if shutil.which(tool) and names:
        r = subprocess.run([tool], input="\n".join(names) + "\n", capture_output=True, text=True)
        lines = r.stdout.splitlines()
        if r.returncode == 0 and len(lines) == len(names):
            dem = dict(zip(names, lines))
            break
def targs(s):
    i = s.find("<")
    if i < 0:
        return []
    depth, cur, args = 0, "", []
    for ch in s[i:]:
        if ch == "<":
            depth += 1
            if depth == 1:
                continue
        elif ch == ">":
            depth -= 1
            if depth == 0:
                args.append(cur.strip())
                break
        elif ch == "," and depth == 1:
            args.append(cur.strip())
            cur = ""
            continue
        cur += ch
    return args
want = {("2", "4", "1"), ("2", "8", "1"), ("1", "4", "2")}
rows = []
for n in names:
    a = targs(dem[n])
    if len(a) < 3 or tuple(a[:3]) not in want:
        continue
    kind = "merge" if "merge_spmm" in n else "crc"
    pi = 7 if kind == "merge" else 9
    pipe = a[pi] if len(a) > pi else "0"
    rows.append((kind, a[0], a[1], a[2], pipe, funcs[n][0], funcs[n][1], n))
rows.sort()
os.makedirs("results/raw/O2_smoke", exist_ok=True)
lines = ["kind CF RPB VEC pipe LDG FFMA mangled_name"]
lines += [" ".join(str(x) for x in r) for r in rows]
if not rows and names:
    lines += ["no demangled match; all candidates: " + str(len(names))]
print("\n".join(lines))
open("results/raw/O2_smoke/sass_counts.txt", "w").write("\n".join(lines) + "\n")
EOF
read -r -d '' SMOKEPY <<'EOF' || true
import csv, glob
cols = ["variant", "N", "time_ms_med", "correct", "status"]
for f in sorted(glob.glob("results/raw/O2_smoke/gpu_*.csv")):
    print(f)
    print(",".join(cols))
    for r in csv.DictReader(open(f)):
        print(",".join(str(r.get(c, "?")) for c in cols))
EOF
# the smoke block, run inside the build job (after env_arc.sh)
SMOKE="
rm -rf results/raw/O2_smoke/gpu_*
mkdir -p results/raw/O2_smoke
for m in cora web-Google roadNet-CA wiki-Talk; do
  p=\$(grep -m1 \"/\$m\\.csrbin\$\" $MAN)
  ./build-arc/bench_gpu --matrix \"\$p\" --N 32,128,512 --variants $V --timing warm --exp O2_smoke \
    --device-name 5060 --out results/raw/O2_smoke/gpu_\$m.csv || echo \"smoke aborted on \$m\"
done
python - <<\\PYEOF
$SMOKEPY
PYEOF"
case "${1:-}" in
  build)
    j=$(sbatch --parsable -J gespmm-O2b -p rtx5060ti16g -N 1 --exclusive -t 01:00:00 -o logs/o2build_%j.out --wrap "
set -euo pipefail
source scripts/env_arc.sh >/dev/null 2>&1
SECONDS=0
bash scripts/arc/build.sh
echo \"build time: \${SECONDS} s\"
ctest --test-dir build-arc --output-on-failure -R \"kernels|smoke\" || echo ctest reported failures
mkdir -p results/raw/O2_smoke
python - <<\\PYEOF
$SASSPY
PYEOF
$SMOKE")
    echo "O2 build ${j%%;*}" ;;
  full)
    n=$(wc -l < "$MAN")
    a=$(EXP=O2 MANIFEST="$MAN" BUILD=build-arc VARIANTS="$V" NS="64,128,512,32" \
        sbatch --parsable --export=ALL --array="0-$((n - 1))%9" -J gespmm-O2 scripts/slurm/gpu_array.sbatch)
    echo "O2 ${a%%;*}" ;;
  *) sed -n '2,5p' "$0"; exit 2 ;;
esac
