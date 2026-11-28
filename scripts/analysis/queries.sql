-- DuckDB views over the Parquet release (scripts/data/to_parquet.py, scripts/fetch_results.sh) and the T1, T3, F9 and F13
-- queries of the analysis, written to give the same numbers as scripts/analysis/analyze.py:
--
--     duckdb -init scripts/analysis/queries.sql      (from the repository root; or: duckdb < scripts/analysis/queries.sql)
--     scripts/data/check_queries.py                  runs this file and compares it with the Python pipeline
--
-- Part A (DuckDB only) points the raw_* views at results/parquet/. Part B is plain SQL (window functions, CASE, median,
-- ln / exp, regexp_matches, instr): it is what check_queries.py also runs on SQLite when DuckDB is not installed.
-- Comments contain no semicolons: check_queries.py splits the file at semicolons.
--
-- Choose the experiments with:  DELETE FROM sel_exps;  INSERT INTO sel_exps VALUES ('FS'), ('H1');
-- The defaults below are the final GPU campaign (the analyze.py --exps list of D-204). The CPU queries (T3, F9) need CPU
-- runs in sel_exps (for example Y7, Y8), F13 needs the held-out run (Y10) together with the search that defines t_tuned (Y2).

-- @@ part A: duckdb only
CREATE OR REPLACE VIEW raw_bench AS
SELECT * FROM read_parquet('results/parquet/gpu/exp=*/part-0.parquet', union_by_name = true)
UNION ALL BY NAME
SELECT * FROM read_parquet('results/parquet/cpu/exp=*/part-0.parquet', union_by_name = true);
CREATE OR REPLACE VIEW raw_torch AS
SELECT * FROM read_parquet('results/parquet/torch/exp=*/part-0.parquet', union_by_name = true);
CREATE OR REPLACE VIEW raw_maxagg AS
SELECT * FROM read_parquet('results/parquet/maxagg/exp=*/part-0.parquet', union_by_name = true);
CREATE OR REPLACE VIEW ncu AS
SELECT * FROM read_parquet('results/parquet/ncu/exp=*/part-0.parquet', union_by_name = true);
CREATE OR REPLACE VIEW traces AS
SELECT * FROM read_parquet('results/parquet/traces/exp=*/part-0.parquet', union_by_name = true);

-- @@ part B: portable
DROP TABLE IF EXISTS params;
CREATE TABLE params (main_device VARCHAR, cpu_threads INTEGER);
INSERT INTO params VALUES ('5060', 16);

DROP TABLE IF EXISTS sel_exps;
CREATE TABLE sel_exps (exp VARCHAR);
INSERT INTO sel_exps VALUES ('FS'), ('H1'), ('fin_F25'), ('fin_F27'), ('fin_F27b'), ('fin_F28'), ('fin_G6');

-- load_bench: one row per (exp, backend, matrix, N, variant, threads, timing_mode), the latest by ts; schema-v1 variants rebuilt
DROP VIEW IF EXISTS bench0;
CREATE VIEW bench0 AS
SELECT CAST(exp_id AS VARCHAR) AS exp, backend, matrix, CAST(N AS INTEGER) AS N,
       COALESCE(variant,
                CASE kernel
                  WHEN 'legacy_naive' THEN 'legacy0'
                  WHEN 'legacy_crc' THEN CASE CAST(COALESCE(cf, 1) AS INTEGER)
                                           WHEN 1 THEN 'legacy1' WHEN 2 THEN 'legacy2' WHEN 4 THEN 'legacy3' WHEN 8 THEN 'legacy4'
                                           ELSE 'legacy?' END
                  WHEN 'naive' THEN 'naive_cf' || CAST(COALESCE(cf, 1) AS INTEGER) || '_rpb' || CAST(rpb AS INTEGER)
                  WHEN 'crc' THEN 'crc_cf' || CAST(COALESCE(cf, 1) AS INTEGER) || '_rpb' || CAST(rpb AS INTEGER) || '_v1_ldg0_sw0'
                  ELSE kernel END) AS variant,
       COALESCE(CAST(threads AS INTEGER), 0) AS threads,
       COALESCE(timing_mode, CASE WHEN backend = 'cpu' THEN 'wall' ELSE 'warm' END) AS timing_mode,
       ts, device, kernel, cf, rpb, simd, nnz, status, correct, time_ms_med, time_ms_cv, imbalance
FROM raw_bench
WHERE matrix IS NOT NULL;

DROP VIEW IF EXISTS bench;
CREATE VIEW bench AS
SELECT exp, backend, matrix, N, variant, threads, timing_mode, ts, device, kernel, cf, rpb, simd, nnz, status, correct,
       time_ms_med, time_ms_cv, imbalance,
       CASE WHEN correct = 1 AND status = 'ok' AND time_ms_med IS NOT NULL THEN 1 ELSE 0 END AS valid
FROM (SELECT b.*, ROW_NUMBER() OVER (PARTITION BY exp, backend, matrix, N, variant, threads, timing_mode ORDER BY ts DESC) AS rn
      FROM bench0 b) x
WHERE rn = 1;

-- main_rows: the selected experiments, the main GPU (plus every CPU row), original vertex numbering, fp32 sum rows only
DROP VIEW IF EXISTS main_rows;
CREATE VIEW main_rows AS
SELECT b.* FROM bench b
WHERE b.exp IN (SELECT exp FROM sel_exps)
  AND (b.backend <> 'gpu' OR instr(b.device, (SELECT main_device FROM params)) > 0)
  AND instr(b.matrix, '@') = 0
  AND instr(b.variant, 'f16') = 0
  AND instr(b.variant, '_max') = 0;

-- derive.pooled: valid rows of one backend and timing mode, median over experiments per (matrix, N, variant, threads)
DROP VIEW IF EXISTS pooled_gpu;
CREATE VIEW pooled_gpu AS
SELECT matrix, N, variant, threads, median(time_ms_med) AS t, max(time_ms_cv) AS cv, max(nnz) AS nnz,
       CASE WHEN (substr(variant, 1, 4) = 'crc_' OR substr(variant, 1, 6) = 'naive_') AND instr(variant, '_mpa') = 0 THEN 1 ELSE 0 END AS ours,
       CASE WHEN instr(variant, '_bin1') > 0 THEN 1 ELSE 0 END AS bins,
       CASE WHEN regexp_matches(variant, '_mp[fa]?[0-9]+$') THEN 1 ELSE 0 END AS is_merge
FROM main_rows
WHERE valid = 1 AND backend = 'gpu' AND timing_mode = 'warm'
GROUP BY matrix, N, variant, threads;

DROP VIEW IF EXISTS pooled_cpu;
CREATE VIEW pooled_cpu AS
SELECT matrix, N, variant, threads, median(time_ms_med) AS t, max(nnz) AS nnz, min(kernel) AS kernel, min(simd) AS simd,
       median(imbalance) AS imbalance
FROM main_rows
WHERE valid = 1 AND backend = 'cpu' AND timing_mode = 'wall'
GROUP BY matrix, N, variant, threads;

-- derive.gpu_table (the columns T1 and F13 use): one row per (matrix, N)
DROP VIEW IF EXISTS gt;
CREATE VIEW gt AS
SELECT matrix, N, max(nnz) AS nnz,
       min(CASE WHEN substr(variant, 1, 8) = 'cusparse' THEN t END) AS t_cusparse_best,
       min(CASE WHEN variant = 'legacy2' THEN t END) AS t_legacy2,
       min(CASE WHEN variant = 'crc_cf2_rpb8_v1_ldg0_sw0' THEN t END) AS t_paper_ours,
       min(CASE WHEN ours = 1 THEN t END) AS t_tuned,
       min(CASE WHEN ours = 1 AND is_merge = 0 AND bins = 0 THEN t END) AS t_tuned_row
FROM pooled_gpu
GROUP BY matrix, N;

-- T1: geometric-mean speedups by N (Table VII analogue); the bootstrap CIs, the Wilcoxon test and the win/tie/loss counts of
-- analyze.py need random draws or the noise band and are not repeated here
DROP VIEW IF EXISTS q_t1;
CREATE VIEW q_t1 AS
SELECT N, COUNT(*) AS matrices,
       COUNT(CASE WHEN t_cusparse_best > 0 AND t_tuned > 0 THEN 1 END) AS pairs,
       exp(avg(ln(CASE WHEN t_cusparse_best / t_tuned > 0 THEN t_cusparse_best / t_tuned END))) AS tuned_vs_cusparse_best,
       exp(avg(ln(CASE WHEN t_cusparse_best / t_legacy2 > 0 THEN t_cusparse_best / t_legacy2 END))) AS authors_cf2_vs_cusparse_best,
       exp(avg(ln(CASE WHEN t_legacy2 / t_tuned > 0 THEN t_legacy2 / t_tuned END))) AS tuned_vs_authors_cf2,
       exp(avg(ln(CASE WHEN t_paper_ours / t_tuned > 0 THEN t_paper_ours / t_tuned END))) AS tuned_vs_ours_paper_cfg,
       exp(avg(ln(CASE WHEN t_legacy2 / t_paper_ours > 0 THEN t_legacy2 / t_paper_ours END))) AS ours_vs_authors_same_cfg,
       exp(avg(ln(CASE WHEN t_cusparse_best / t_tuned_row > 0 THEN t_cusparse_best / t_tuned_row END))) AS tuned_row_vs_cusparse_best
FROM gt
GROUP BY N;

-- derive.cpu_table at the thread count in params (rows with +pk are packing ablations and only feed other columns)
DROP VIEW IF EXISTS ct;
CREATE VIEW ct AS
SELECT matrix, N, max(nnz) AS nnz,
       min(CASE WHEN variant = 'serial' THEN t END) AS t_serial,
       min(CASE WHEN threads = p.cpu_threads AND instr(variant, '+pk') = 0 AND kernel IN ('omp', 'blocked')
                     AND COALESCE(simd, 512) = 512 THEN t END) AS t_omp_best,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'omp:static:0' THEN t END) AS t_static,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'omp:dynamic:64' THEN t END) AS t_dynamic,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'omp:guided:0' THEN t END) AS t_guided,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'mkl' THEN t END) AS t_mkl,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'omp:dynamic:64@256' THEN t END) AS t_simd256,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'omp:dynamic:64@0' THEN t END) AS t_simd0,
       min(CASE WHEN threads = p.cpu_threads AND instr(variant, '+pk') = 0 AND kernel = 'blocked' THEN t END) AS t_blocked_best,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'omp:static:0' THEN imbalance END) AS imb_static,
       min(CASE WHEN threads = p.cpu_threads AND variant = 'omp:dynamic:64' THEN imbalance END) AS imb_dynamic
FROM pooled_cpu, params p
GROUP BY matrix, N;

-- T3: CPU GFLOPS by variant at N = 512, per matrix
DROP VIEW IF EXISTS q_t3;
CREATE VIEW q_t3 AS
SELECT matrix,
       2.0 * nnz * 512 / (t_serial * 1e6) AS gf_serial, 2.0 * nnz * 512 / (t_static * 1e6) AS gf_static,
       2.0 * nnz * 512 / (t_dynamic * 1e6) AS gf_dynamic, 2.0 * nnz * 512 / (t_guided * 1e6) AS gf_guided,
       2.0 * nnz * 512 / (t_blocked_best * 1e6) AS gf_blocked_best, 2.0 * nnz * 512 / (t_simd256 * 1e6) AS gf_simd256,
       2.0 * nnz * 512 / (t_simd0 * 1e6) AS gf_simd0, 2.0 * nnz * 512 / (t_mkl * 1e6) AS gf_mkl,
       imb_static, imb_dynamic, t_serial / t_omp_best AS speedup_16t, t_omp_best / t_mkl AS omp_over_mkl
FROM ct
WHERE N = 512;

-- the two numbers T3 quotes: geomean 16-thread speedup over serial, and best OpenMP time over MKL time
DROP VIEW IF EXISTS q_t3_summary;
CREATE VIEW q_t3_summary AS
SELECT exp(avg(ln(CASE WHEN speedup_16t > 0 THEN speedup_16t END))) AS cpu_speedup_sixteen,
       exp(avg(ln(CASE WHEN omp_over_mkl > 0 THEN omp_over_mkl END))) AS mkl_vs_omp
FROM q_t3;

-- F9: speedup over one thread of omp:dynamic:64 at each matrix's largest N, for matrices with a thread sweep (>= 4 thread counts)
DROP VIEW IF EXISTS f9_sweep;
CREATE VIEW f9_sweep AS
SELECT matrix, N FROM pooled_cpu
WHERE variant IN ('omp:dynamic:64', 'omp:static:0')
GROUP BY matrix, N
HAVING COUNT(DISTINCT threads) >= 4;

DROP VIEW IF EXISTS f9_dyn;
CREATE VIEW f9_dyn AS
SELECT p.matrix, p.N, p.threads, p.t
FROM pooled_cpu p JOIN f9_sweep k ON p.matrix = k.matrix AND p.N = k.N
WHERE p.variant = 'omp:dynamic:64';

DROP VIEW IF EXISTS q_f9;
CREATE VIEW q_f9 AS
SELECT d.matrix, d.N, d.threads, d.t, one.t / d.t AS speedup
FROM f9_dyn d
JOIN (SELECT matrix, max(N) AS N FROM f9_dyn GROUP BY matrix) topn ON d.matrix = topn.matrix AND d.N = topn.N
JOIN (SELECT matrix, N, t FROM f9_dyn WHERE threads = 1) one ON d.matrix = one.matrix AND d.N = one.N;

-- F13 (the measured part): the selector, rulebook and auto rows of the held-out runs (experiment ids ending in 10), judged
-- against the tuned optimum and the best cuSPARSE of the same (matrix, N): geomean t_tuned / t_policy and
-- t_cusparse_best / t_policy. The held-out matrix split, the leave-one-matrix-out scores and the trees of F13 are Python (analysis/ana/selector.py).
DROP VIEW IF EXISTS f13_rows;
CREATE VIEW f13_rows AS
SELECT m.variant, g.t_tuned / m.time_ms_med AS q, g.t_cusparse_best / m.time_ms_med AS q_cusparse
FROM main_rows m JOIN gt g ON m.matrix = g.matrix AND m.N = g.N
WHERE m.valid = 1 AND m.variant IN ('selector', 'rulebook', 'auto') AND m.exp LIKE '%10';

DROP VIEW IF EXISTS q_f13;
CREATE VIEW q_f13 AS
SELECT variant, COUNT(q) AS n,
       exp(avg(ln(CASE WHEN q > 0 THEN q END))) AS measured,
       exp(avg(ln(CASE WHEN q_cusparse > 0 THEN q_cusparse END))) AS vs_cusparse
FROM f13_rows
GROUP BY variant;

-- results
SELECT * FROM q_t1 ORDER BY N;
SELECT * FROM q_t3 ORDER BY matrix;
SELECT * FROM q_t3_summary;
SELECT * FROM q_f9 ORDER BY matrix, threads;
SELECT * FROM q_f13 ORDER BY variant;
