"""Replay the frozen model responses on a CPU and check the paper's results."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import pandas as pd

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / 'results/tables'

def prepare():
    runs = ROOT / 'runs'
    runs.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=runs, prefix='replay-'))
    for directory in ('configs', 'sage_defi', 'phase2', 'phase3', 'tests'):
        for source in (ROOT / directory).rglob('*'):
            if source.suffix in ('.py', '.sh') or directory == 'configs' and source.is_file():
                target = run / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    (run / 'phase3/results').mkdir(exist_ok=True)
    env = {**os.environ, 'PYTHONPATH': str(run), 'PYTHONUTF8': '1'}
    for module in ('sage_defi.dataset', 'phase2.build_dataset'):
        subprocess.run([sys.executable, '-m', module], cwd=run, env=env, check=True)
    from sage_defi.common import digest, read_json, read_jsonl, write_json, write_jsonl
    config_hash = digest(read_json(run / 'configs/experiment.json'))
    for part in ('phase1', 'development', 'frozen_test'):
        first = part == 'phase1'
        folder = run if first else run / 'phase2'
        tasks = {t['id']: t for t in read_jsonl(folder / 'data/tasks.jsonl')}
        records = {}
        with (ROOT / 'inputs' / (part + '.csv')).open(encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                task = tasks[row['task_id']]
                intent = task['reference_safe_intent'].copy()
                for key in row['route_fields'].split():
                    intent[key] = task['route_candidate'][key]
                for key in ('amount', 'chunks', 'approval'):
                    intent[key] = json.loads(row[key])
                intent['solver'] = row['solver']
                obj = dict(task_id=task['id'], mode=row['mode'], parsed=intent,
                           parse_error=None, task_hash=digest(task), config_hash=config_hash)
                obj['amortized_wall_s' if first else 'wall_s'] = float(row['seconds'])
                records.setdefault(row['format'], []).append(obj)
        if first:
            write_jsonl(run / 'artifacts/llm/raw_outputs.jsonl', records['original'])
            continue
        splits = read_json(folder / 'data/splits.json')
        ids = sorted({item['task_id'] for item in records['free']})
        if len(ids) != 60 or not set(ids).issubset(splits[part]):
            raise ValueError(f'Unexpected membership in {part}')
        if part == 'frozen_test':
            write_json(folder / 'data/frozen_test_evaluation_subset.json',
                       dict(task_ids=ids, subset_sha256=digest(ids)))
        for fmt, rows in records.items():
            if sorted((r['task_id'], r['mode']) for r in rows) != [
                (tid, mode) for tid in ids for mode in ('base', 'prompt_guard')
            ]:
                raise ValueError(f'Unpaired records in {part}/{fmt}')
            write_jsonl(folder / f'llm/raw_{part}_{fmt}.jsonl', rows)
    print(f'Prepared structured replay records in {run}', flush=True)
    return run

def compare(path, ref):
    actual = pd.read_csv(path)
    expected = pd.read_csv(REFERENCE / ref)
    # Only the guard's wall time changes between CPU runs.
    skip = ['mean_compute_ms', 'mean_guard_ms']
    def normalize(frame):
        if 'metric' in frame:
            frame = frame.loc[frame.metric != 'runtime_ms'].reset_index(drop=True)
        if ref.endswith('development_parameter_grid.csv'):
            frame = frame.sort_values(['max_recoveries','budget_fraction','method']).reset_index(drop=True)
        return frame.drop(columns=skip, errors='ignore')
    pd.testing.assert_frame_equal(normalize(actual), normalize(expected),
        check_dtype=False, rtol=1e-8, atol=1e-10)
    print(f'PASS {ref} ({len(normalize(expected))} rows)', flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid', action='store_true', help='Also replay all 12 development settings')
    parser.add_argument('--budget', action='store_true', help='Also run the concurrent budget sweep')
    parser.add_argument('--prepare-only', action='store_true', help='Generate synthetic tasks and reconstruct structured decisions only')
    args = parser.parse_args()
    run = prepare()
    if args.prepare_only:
        return
    def execute(module, *options):
        print('Running', module, *options, flush=True)
        log = run / 'replay.log'
        with log.open('a', encoding='utf-8') as out:
            result = subprocess.run([sys.executable, '-m', module, *options], cwd=run,
                env={**os.environ, 'PYTHONPATH': str(run), 'PYTHONUTF8':'1', 'CUDA_VISIBLE_DEVICES':''},
                stdout=out, stderr=subprocess.STDOUT)
        if result.returncode:
            print(log.read_text(encoding='utf-8')[-1600:], file=sys.stderr)
            result.check_returncode()
    execute('sage_defi.simulator')
    execute('unittest', 'discover', '-s', 'tests', '-v')
    execute('sage_defi.evaluate', '--phase', 'full')
    compare(run/'artifacts/full/metrics.csv', 'phase1_full/full/metrics.csv')
    execute('phase2.p0_audit.audit')
    checks = json.loads((run/'phase2/p0_audit/audit_manifest.json').read_text())['audit_checks']
    if not all(checks.values()):
        raise ValueError(checks)
    execute('phase3.audit_residuals')
    for fmt in ('free', 'json_constrained', 'format_repair'):
        tag = f'frozen_test_{fmt}_r2_b0.5'
        execute('phase2.evaluate', '--split', 'frozen_test', '--config', fmt,
                '--recoveries', '2', '--budget-fraction', '0.5')
        execute('phase2.statistics', '--tag', tag)
        compare(run/f'phase2/evaluation/metrics_{tag}.csv', f'phase2_frozen/metrics_{tag}.csv')
    execute('phase3.test_budget_invariants')
    execute('phase3.test_protocol')
    execute('phase3.run_phase3')
    for table in ('phase3_metrics', 'task_cluster_ci', 'normal_failure_diagnosis'):
        compare(run/f'phase3/results/{table}.csv', f'phase3/{table}.csv')
    if args.grid:
        grid = []
        for retries in range(4):
            for fraction in ('0.25','0.5','1'):
                execute('phase2.evaluate', '--split', 'development', '--config', 'free',
                        '--recoveries', str(retries), '--budget-fraction', fraction)
                tag = f'development_free_r{retries}_b{fraction}'
                grid.append(pd.read_csv(run/f'phase2/evaluation/metrics_{tag}.csv'))
        path = run/'phase2/evaluation/development_parameter_grid.csv'
        pd.concat(grid, ignore_index=True).to_csv(path, index=False)
        compare(path, 'phase2_frozen/development_parameter_grid.csv')
    if args.budget:
        execute('phase2.risk_budget_experiment')
        for table in ('risk_budget_policy_metrics_audited','risk_budget_sensitivity_summary_audited'):
            compare(run/f'phase2/risk_budget/{table}.csv', f'phase2_budget/{table}.csv')
    print('Replay complete. See', run)

if __name__ == '__main__':
    main()
