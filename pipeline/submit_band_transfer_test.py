#!/usr/bin/env python3
"""TEST ONLY: queue one `pipeline_band_transfer_test.py` job per band group.

For PHerc 118's tiled MSI: register one band group per cornice with
`submit_registration_set_test.py`, then run this to texture every other band
group through that registration instead of registering it again.

Reads two trees:

* ``STAGED``, the ``--output`` of `stage_pherc118_msi_ir.py`:
  ``<staged>/CrNN/<group>/images/*.png``.
* ``--reference-runs``, the set-test submitter's ``--run-dir``, holding a
  finished run per cornice of the reference group:
  ``PHerc118-<reference group>_CrNN/``.

One job per (cornice, group) other than the reference group, named
``PHerc118-<group>_CrNN_via-<reference group>``. By default only groups of the
reference's pass (``a``/``b``) are queued: the other pass was a separate
exposure, and may not share its camera.

``--include-reference`` also queues the reference group itself, named
``PHerc118-<group>_CrNN_retexture``: each of its staged tiles pairs with its
own calibration. That retextures a reference group whose tiles were restaged
-- a new 8-bit mapping, the same pixel grid -- without registering it again.
``STAGED`` is then the new staging and ``--reference-runs`` the old runs; the
alignment step compares each restaged tile with the PNG it was registered
from, and should find no shift. A tile the old staging left out (and so the
old run never localized) is listed as unpaired. Add ``--group <reference
group>`` to queue only that.

Always look at ``--dry-run`` first. Anything after ``--`` goes to every job
(e.g. ``-- --check-only``).
"""
import argparse
import json
import os
import re
import shutil
import subprocess as sp
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_DIR))
import band_transfer as bt  # noqa: E402
import cluster  # noqa: E402
from stage_pherc118_msi_ir import SCROLL_PREFIX  # noqa: E402

JOB_SCRIPT = PIPELINE_DIR / 'pipeline_band_transfer_test.py'
CORNICE_DIR = re.compile(r'^Cr\d{2}$')
GROUP = re.compile(r'^[^_-]+-[^_-]+-(?P<pass_>[ab])$')
DEFAULT_TIME = '04:00:00'
DEFAULT_CPUS = 16


def reference_run(runs: Path, group: str, cornice: str) -> Path:
    return runs / f'{SCROLL_PREFIX}{group}_{cornice}'


def discover(staged: Path, reference_group: str, reference_runs: Path,
             groups=None, cornices=None, other_pass=False,
             include_reference=False):
    """``(jobs, skipped)``: one job per band group to texture, and each
    (cornice, group) left out with why.

    With ``include_reference``, the reference group is queued too, named
    ``..._retexture``: its staged tiles pair with their own registration.
    """
    ref_match = GROUP.match(reference_group)
    if not ref_match:
        raise ValueError(f'{reference_group!r} is not a group like 0950-40-a')
    jobs, skipped = [], []
    for cdir in sorted(p for p in staged.iterdir()
                       if p.is_dir() and CORNICE_DIR.match(p.name)):
        c = cdir.name
        if cornices and c not in cornices:
            continue
        ref = reference_run(reference_runs, reference_group, c)
        for gdir in sorted(p for p in cdir.iterdir() if p.is_dir()):
            g = gdir.name
            m = GROUP.match(g)
            itself = g == reference_group
            if (not m or (itself and not include_reference)
                    or (groups and g not in groups)):
                continue
            if m['pass_'] != ref_match['pass_'] and not other_pass:
                skipped.append((c, g, f'pass {m["pass_"]}, the reference is '
                                      f'pass {ref_match["pass_"]} (see '
                                      f'--include-other-pass)'))
                continue
            if not (ref / 'run_record.json').is_file():
                skipped.append((c, g, f'no finished reference run at {ref}'))
                continue
            images = sorted((gdir / 'images').glob('*.png'))
            pairs, unpaired = bt.pair_tiles(ref, images)
            if not pairs:
                skipped.append((c, g, f'none of {len(images)} tile(s) pair '
                                      f'with the reference'))
                continue
            qa = json.loads((ref / 'run_record.json').read_text()).get(
                'qa_worst')
            jobs.append({'cornice': c, 'group': g, 'reference': ref,
                         'reference_qa': qa,
                         'images': gdir / 'images', 'n_images': len(images),
                         'n_pairs': len(pairs), 'unpaired': unpaired,
                         'name': f'{SCROLL_PREFIX}{g}_{c}_retexture' if itself
                                 else f'{SCROLL_PREFIX}{g}_{c}_via-'
                                      f'{reference_group}'})
    return jobs, skipped


def main():
    argv = sys.argv[1:]
    passthrough = []
    if '--' in argv:
        i = argv.index('--')
        argv, passthrough = argv[:i], argv[i + 1:]

    parser = argparse.ArgumentParser(
        description='TEST: texture every band group of PHerc 118 through one '
                    'registered reference group. Arguments after `--` go to '
                    'every job.')
    parser.add_argument('staged', type=Path,
                        help='stage_pherc118_msi_ir.py --output directory')
    parser.add_argument('--reference-group', required=True,
                        help='The registered band group, e.g. 0950-40-a')
    parser.add_argument('--reference-runs', type=Path, required=True,
                        help='The set-test submitter\'s --run-dir holding '
                             'the reference runs')
    parser.add_argument('--group', action='append', default=None,
                        help='Only this band group (repeatable)')
    parser.add_argument('--cornice', action='append', default=None,
                        help='Only this cornice, e.g. Cr04 (repeatable)')
    parser.add_argument('--include-other-pass', action='store_true',
                        help='Also texture groups of the other pass')
    parser.add_argument('--include-reference', action='store_true',
                        help='Also retexture the reference group itself, from '
                             'the staged tiles through its own calibrations: '
                             'restaged tiles without registering again. With '
                             '--group <reference group>, only that.')
    parser.add_argument('--pgs-container', type=Path, default=None,
                        help='Default: the container each reference ran with')
    parser.add_argument('--run-dir', type=Path, default=Path.cwd())
    parser.add_argument('--cluster', default=None)
    parser.add_argument('--time', default=DEFAULT_TIME)
    parser.add_argument('--cpus', type=int, default=DEFAULT_CPUS)
    parser.add_argument('--mem', default=None)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)

    staged = args.staged.resolve()
    run_dir = args.run_dir.resolve()
    refs = args.reference_runs.resolve()
    if not staged.is_dir():
        sys.exit(f'{staged} is not a directory')
    if run_dir == staged or staged in run_dir.parents:
        sys.exit(f'--run-dir {run_dir} is inside {staged}; put it beside it')
    try:
        jobs, skipped = discover(staged, args.reference_group, refs,
                                 set(args.group or []) or None,
                                 set(args.cornice or []) or None,
                                 args.include_other_pass,
                                 args.include_reference)
    except ValueError as e:
        sys.exit(str(e))
    profile = cluster.load_profile(args.cluster)

    print(f'staged: {staged}\nreference: {args.reference_group} in {refs}\n'
          f'run dir: {run_dir}\ncluster: {profile.name}')
    print(f'\n{len(jobs)} group(s) to texture:')
    for j in jobs:
        print(f'  {j["name"]:<36} {j["n_pairs"]:>3}/{j["n_images"]} tiles '
              f'paired  (reference QA: {j["reference_qa"]})')
        for note in j['unpaired']:
            print(f'      {note}')
    if skipped:
        print(f'\n{len(skipped)} skipped:')
        for c, g, why in skipped:
            print(f'  {c} {g:<12} {why}')
    if args.dry_run or not jobs:
        if args.dry_run:
            print('\n--dry-run: nothing queued')
        return
    if shutil.which('sbatch') is None:
        sys.exit('sbatch not found; run this on a cluster login node')

    # The job finds its cluster in $EL_CLUSTER and its modules on PYTHONPATH,
    # both forwarded by --export=ALL.
    cluster.export_cluster(profile)
    os.environ['PYTHONPATH'] = os.pathsep.join(
        [str(PIPELINE_DIR)] + ([os.environ['PYTHONPATH']]
                               if os.environ.get('PYTHONPATH') else []))
    log_dir = run_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    started = dt.now(tz.utc)
    record = {'test_run': True, 'started': started.isoformat(),
              'staged': str(staged), 'reference_group': args.reference_group,
              'reference_runs': str(refs), 'cluster': profile.name,
              'passthrough': passthrough, 'queued': [],
              'skipped': [{'cornice': c, 'group': g, 'reason': r}
                          for c, g, r in skipped]}
    record_path = run_dir / f'band_batch_{started.strftime("%Y%m%d_%H%M%S")}.json'

    print('\nqueueing...')
    try:
        for j in jobs:
            job_args = ['--reference', str(j['reference']),
                        '--images', str(j['images']), '--name', j['name'],
                        '--threads', str(args.cpus)]
            if args.pgs_container is not None:
                job_args += ['--pgs-container',
                             str(args.pgs_container.resolve())]
            cmd = ['sbatch', '--parsable',
                   '--job-name', f'bandxfer_{j["name"]}',
                   '--chdir', str(run_dir),
                   '--output', str(log_dir / f'{j["name"]}_%j.txt'),
                   '--time', args.time,
                   '--cpus-per-task', str(args.cpus),
                   '--account', profile.cpu_account,
                   '--partition', profile.cpu_partition,
                   '--export', 'ALL']
            if args.mem:
                cmd += ['--mem', args.mem]
            cmd += [str(JOB_SCRIPT)] + job_args + passthrough
            proc = sp.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                # Every job shares these Slurm settings; the rest would fail too.
                print(f'  {j["name"]}: sbatch failed: {proc.stderr.strip()}; '
                      f'stopping')
                break
            job_id = proc.stdout.strip().split(';')[0]
            print(f'  {j["name"]}: job {job_id}')
            record['queued'].append({'name': j['name'], 'job_id': job_id,
                                     'command': cmd})
    finally:
        record_path.write_text(json.dumps(record, indent=2))
        print(f'\n{len(record["queued"])} queued; record: {record_path}')


if __name__ == '__main__':
    main()
