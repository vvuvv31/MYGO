#!/usr/bin/env python3
"""Run prepared matrices in shift-major order, with one shared disk budget.

Run from a shell that sourced maigo_env.sh. Completed matrices can be skipped
on restart; incomplete matrices are kept for inspection and never overwritten.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import fcntl


def used_bytes(root):
    return sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and not p.is_symlink())


def run(args):
    path = Path(args.campaign).resolve()
    root = path.parent
    manifest = json.loads(path.read_text())
    storage = Path(args.storage_root).resolve() if args.storage_root else root
    if not root.is_relative_to(storage):
        raise ValueError('Campaign directory must be inside --storage-root')
    # Serialise producers sharing one quota; also prevents concurrent reuse of outputs.
    lock = (storage/'.dij.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.histories_per_spot <= 0 or args.max_gib <= 0 or args.min_free_gib < 0:
        raise ValueError('Invalid histories or disk limits')
    if not 0 <= args.relative_cutoff < 1 or not 0 <= args.discarded_fraction < 1:
        raise ValueError('Invalid truncation limits')
    settings = vars(args).copy()
    settings['campaign_manifest'] = manifest
    settings['configs'] = {job['config']: Path(job['config']).read_text() for job in manifest['jobs']}
    settings_path = root/'run_settings.json'
    if settings_path.exists():
        if json.loads(settings_path.read_text()) != settings:
            raise ValueError('Campaign/settings changed; use a new output directory')
    else:
        settings_path.write_text(json.dumps(settings, indent=2)+'\n')
    env = os.environ.copy()
    env['CUDA_DISABLE_PTX_JIT'] = '1'
    env['ONEAPI_DEVICE_SELECTOR'] = 'cuda:gpu'
    limit, reserve = int(args.max_gib*2**30), int(args.min_free_gib*2**30)
    log_cap = 16*2**20
    binary = str(Path(args.binary).resolve())
    for job in manifest['jobs']:
        output = Path(job['output']).resolve()
        if not output.is_relative_to(root):
            raise ValueError('Matrix output must be inside the campaign directory')
        if (output/'COMPLETE').is_file():
            grid = json.loads((output/'grid.json').read_text())
            if grid['columns'] != job['columns'] or grid['histories_per_column'] != args.histories_per_spot:
                raise ValueError('Completed matrix does not match campaign')
            print('Already complete:', output.name, flush=True)
            continue
        if output.exists():
            raise ValueError(f'Incomplete matrix retained at {output}; inspect it before creating a new run')
        remaining = limit-used_bytes(storage)-log_cap
        if remaining <= 0 or shutil.disk_usage(root).free < reserve+log_cap:
            raise RuntimeError('Campaign storage limit/free-space reserve reached')
        log = root/(output.name+'.log')
        command = [binary, '--config', job['config'], '--dij-output', str(output),
                   '--histories-per-spot', str(args.histories_per_spot),
                   '--dij-relative-cutoff', str(args.relative_cutoff),
                   '--dij-discarded-fraction', str(args.discarded_fraction),
                   '--dij-max-gib', str(remaining/2**30), '--dij-min-free-gib', str(args.min_free_gib)]
        print('Running:', output.name, 'columns=', job['columns'], flush=True)
        with log.open('wb') as f, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                                cwd=root, env=env) as process:
            while chunk := process.stdout.read(65536):
                if f.tell()+len(chunk) > log_cap:
                    f.seek(0); f.truncate()
                    f.write(b'Older console output discarded at the log size limit; per-column audits are retained.\n')
                f.write(chunk); f.flush()
            status = process.wait()
        if status != 0:
            raise RuntimeError(f'Matrix failed ({status}); see {log}')
        if not (output/'COMPLETE').is_file():
            raise RuntimeError('Executable returned without completing the matrix')
    (root/'CAMPAIGN_COMPLETE').write_text('All requested matrices completed.\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--campaign', required=True)
    p.add_argument('--binary', required=True)
    p.add_argument('--storage-root', help='Shared quota root; defaults to the campaign directory')
    p.add_argument('--histories-per-spot', type=int, default=1000000)
    p.add_argument('--relative-cutoff', type=float, default=1e-6)
    p.add_argument('--discarded-fraction', type=float, default=1e-5)
    p.add_argument('--max-gib', type=float, default=100)
    p.add_argument('--min-free-gib', type=float, default=20)
    run(p.parse_args())
