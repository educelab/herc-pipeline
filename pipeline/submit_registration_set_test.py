#!/usr/bin/env python3
"""TEST ONLY: queue one `pipeline_registration_set_test.py` job per cornice.

Point it at a directory holding any number of scrolls, laid out as:

    <root>/
    └── <scroll>/                e.g. 101
        ├── ConstituentImages/   hand-held photos for every cornice of the scroll
        └── Registration/        .obj meshes for every cornice of the scroll

Files are assigned to a cornice by a two-digit token anywhere in their path
below those folders -- `CR01`, `Cr01`, `cr01`, case does not matter -- or by
the spelled-out `Cornice 1` (also `Cornice_1`, `cornice-01`, ...), which names
the same cornice as `Cr01`. A single-digit `Cr1` is not a cornice token and is
ignored, as is anything with no token at all. One job is queued for each (scroll, cornice) that has photos
and an IR-textured reference mesh. Hand-held infrared photos match only an IR
texture, never a colour one, so the reference is chosen from the meshes named
`_IR<band>` (`_IR940`, `_IR1050_FE1`, ...) in the cornice's newest registration
run: the band nearest `--ir-target-nm`, then the unenhanced texture over `_FE1`
over `_FE2`... The dry run says which mesh each cornice got and why. Every other
cornice is listed with the reason it was skipped.

Like the script it queues, this is a test: no hercdb/neo4j, no publishing, no
archive. Everything is written under `--run-dir` (default: the current
directory):

    <run-dir>/
    ├── logs/<scroll>_<CrNN>_<jobid>.txt
    ├── <scroll>_<CrNN>/
    │   ├── images/          symlinks to that cornice's photos (nothing copied)
    │   ├── recon/  viewset/  run_record.json   (written by the job)
    └── batch_<timestamp>.json   what was queued and what was skipped

Run it again over the same root and each cornice reuses its directory:
`pgs-localize-set` redoes only what changed, so a resubmission after a failure
picks up where it left off.

Always look at `--dry-run` first: it prints every cornice found, its photo
count and mesh, and every skip, and queues nothing.

Anything after `--` is passed to every job's `pipeline_registration_set_test.py`
(e.g. `-- --no-combined-texture --fix-intrinsic`).
"""

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess as sp
import sys
from collections import defaultdict
from datetime import datetime as dt, timezone as tz
from pathlib import Path

# Run from the checkout, never by SLURM, so `__file__` is the real path here.
PIPELINE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_DIR))
import cluster  # noqa: E402

JOB_SCRIPT = PIPELINE_DIR / 'pipeline_registration_set_test.py'

IMAGES_SUBDIR = 'ConstituentImages'
MESHES_SUBDIR = 'Registration'
# The reference mesh is an IR-textured one, at whatever band the plate was
# captured in: `_IR940`, `_IR1050_FE1`, ... The band is the number right after
# `IR`, three or four digits, set off from what precedes it (so `PHercIR...`
# or a `DIR` never count). Only the IR-first spelling is read: it is how both
# the recon and the registration pipelines name meshes. The spectral *images*
# spell it the other way round (`MB940IR`), and accepting that too would let a
# number like a scroll's `0101` read as a band.
IR_BAND_RE = re.compile(r'(?<![A-Za-z0-9])IR(\d{3,4})(?!\d)', re.IGNORECASE)
# The enhancement pass, when the mesh is textured from an enhanced band image:
# `_FE1`..`_FE4`, or `_FN` for the unenhanced one.
ENHANCEMENT_RE = re.compile(r'(?<![A-Za-z0-9])(FE\d+|FN)(?![A-Za-z0-9])',
                            re.IGNORECASE)
# The hand-held photos' band. With several IR meshes to choose from, the one
# nearest it is the closest look-alike, which is what matching needs.
DEFAULT_TARGET_NM = 980
# A registration run's folder: `<name>_reg_YYYYMMDD_HHMMSS`.
RUN_STAMP_RE = re.compile(r'(\d{8}_\d{6})')
# What pgs-localize-set reads as an image (pgs_recon.viewset.inputs).
IMAGE_SUFFIXES = ('.jpg', '.jpeg', '.png', '.tif', '.tiff')

# Exactly two digits: `Cr1` is not a cornice, and `Cr012` is not `Cr01`.
CORNICE_RE = re.compile(r'cr(\d{2})(?!\d)', re.IGNORECASE)
# The spelled-out form some scrolls use (177: `Cornice 1`), with one or two
# digits and a space, `_`, `-` or nothing before them. It names the same cornice
# as `Cr01`. Unlike `Cr1`, a bare digit here is not ambiguous: nothing else
# spells "Cornice" out. Set off on the left so it never starts mid-word.
CORNICE_WORD_RE = re.compile(r'(?<![A-Za-z])cornice[\s_-]*(\d{1,2})(?!\d)',
                             re.IGNORECASE)


def cornice_tokens(text: str) -> set:
    """Every cornice `text` names, normalized to `CrNN`."""
    return ({f'Cr{m}' for m in CORNICE_RE.findall(text)}
            | {f'Cr{int(m):02d}' for m in CORNICE_WORD_RE.findall(text)})

DEFAULT_TIME = '04:00:00'
DEFAULT_CPUS = 16


def cornice_of(path: Path, base: Path):
    """`'Cr01'` for a file under `base`, None without a token, or a set of the
    distinct tokens when it names more than one (ambiguous)."""
    found = cornice_tokens(path.relative_to(base).as_posix())
    if not found:
        return None
    return found.pop() if len(found) == 1 else found


def link_name(photo: Path) -> str:
    """The name a photo is linked in under: whitespace runs become `_`.

    The name, less its extension, becomes the view's name in every output,
    and each textured mesh's `.mtl` names its texture by it. MTL splits on
    whitespace, so `Cornice 1 a.tif` would leave every mesh pointing at a
    texture called `Cornice`. Only the link is renamed, never the photo.
    """
    return re.sub(r'\s+', '_', photo.name)


def walk_files(base: Path, suffixes):
    """Non-hidden files under `base` with one of `suffixes`, sorted.

    Hidden names are dropped before they are stat'ed: macOS leaves `._x.tif`
    beside every copied file, and through some mounts even stat-ing one fails.
    """
    out = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
        for name in sorted(filenames):
            if name.startswith('.'):
                continue
            if Path(name).suffix.lower() in suffixes:
                out.append(Path(dirpath) / name)
    return out


def group_by_cornice(base: Path, files, notes: list, what: str):
    groups = defaultdict(list)
    unassigned = 0
    for f in files:
        c = cornice_of(f, base)
        if c is None:
            unassigned += 1
        elif isinstance(c, set):
            notes.append(f'{f}: names {", ".join(sorted(c))}; ignored as '
                         f'ambiguous')
        else:
            groups[c].append(f)
    if unassigned:
        notes.append(f'{base}: {unassigned} {what} naming no cornice (neither '
                     f'Cr01 nor "Cornice 1"; Cr1 does not count), ignored')
    return groups


def ir_band(mesh: Path):
    """The IR band a mesh is textured at, in nm, or None for a non-IR mesh.

    A name carrying two different bands is not a usable answer either way, so
    it is None too.
    """
    bands = {int(b) for b in IR_BAND_RE.findall(mesh.stem)}
    return bands.pop() if len(bands) == 1 else None


def enhancement_rank(mesh: Path, wanted=None):
    """Sort key for the enhancement pass: lower is preferred.

    With `wanted` (e.g. `FE2`), that pass and nothing else. Without, the
    unenhanced texture first (no tag, or `_FN`) -- it is what a raw photo looks
    like -- then `FE1`, `FE2`, ... `FE1` is also the pass
    `pipeline_registration.py` treats as the canonical IR enhancement.
    """
    tags = [t.upper() for t in ENHANCEMENT_RE.findall(mesh.stem)]
    tag = tags[-1] if tags else None
    if wanted is not None:
        return 0 if tag == wanted.upper() else None
    if tag in (None, 'FN'):
        return 0
    return int(tag[2:])


def newest_run(base: Path, meshes):
    """Keep only the meshes of the newest registration run.

    A run is the top-level folder under `Registration/` a mesh sits in;
    meshes loose in `Registration/` itself form one run of their own. Newest
    is by the `YYYYMMDD_HHMMSS` stamp in the folder name, then by name.
    Returns `(meshes, run, older_runs)`.
    """
    runs = defaultdict(list)
    for m in meshes:
        parts = m.relative_to(base).parts
        runs[parts[0] if len(parts) > 1 else ''].append(m)

    def key(run):
        stamp = RUN_STAMP_RE.search(run)
        return (stamp.group(1) if stamp else '', run)

    ordered = sorted(runs, key=key)
    return runs[ordered[-1]], ordered[-1], ordered[:-1]


def choose_mesh(meshes, mesh_pattern=None, target_nm=DEFAULT_TARGET_NM,
                band=None, enhancement=None):
    """Pick the reference mesh. Returns `(mesh, why)`; mesh None on failure.

    `mesh_pattern` (a filename glob) overrides the IR rule entirely and must
    match exactly one mesh. Otherwise: IR meshes only, at `band` if given or
    else the band nearest `target_nm` (the shorter on a tie), then by
    `enhancement_rank`.
    """
    found = ', '.join(m.name for m in meshes) or 'no .obj at all'
    if mesh_pattern is not None:
        hits = [m for m in meshes
                if fnmatch.fnmatch(m.name.lower(), mesh_pattern.lower())]
        if len(hits) != 1:
            return None, (f'{len(hits)} mesh(es) match {mesh_pattern!r} '
                          f'(found: {found})')
        return hits[0], f'matches {mesh_pattern!r}'

    ranked = []
    for m in meshes:
        b = ir_band(m)
        if b is None or (band is not None and b != band):
            continue
        e = enhancement_rank(m, enhancement)
        if e is None:
            continue
        ranked.append(((abs(b - target_nm), b, e, m.name), m, b))
    if not ranked:
        want = (f'IR{band}' if band else 'IR###') + (
            f' {enhancement}' if enhancement else '')
        return None, f'no {want} mesh (found: {found})'
    ranked.sort(key=lambda r: r[0])
    _, mesh, b = ranked[0]
    others = len(ranked) - 1
    why = (f'IR{b}' + (f' pinned by --ir-band' if band else
                       f', nearest {target_nm} nm')
           + (f'; chosen over {others} other IR mesh(es)' if others else ''))
    return mesh, why


def discover(root: Path, mesh_pattern=None, scrolls=None, cornices=None,
             target_nm=DEFAULT_TARGET_NM, band=None, enhancement=None):
    """Return `(jobs, skipped, notes)` for every scroll under `root`."""
    jobs, skipped, notes = [], [], []
    for scroll_dir in sorted(p for p in root.iterdir()
                             if p.is_dir() and not p.name.startswith('.')):
        scroll = scroll_dir.name
        if scrolls and scroll not in scrolls:
            continue
        img_base = scroll_dir / IMAGES_SUBDIR
        mesh_base = scroll_dir / MESHES_SUBDIR
        if not img_base.is_dir() and not mesh_base.is_dir():
            notes.append(f'{scroll_dir}: no {IMAGES_SUBDIR}/ or '
                         f'{MESHES_SUBDIR}/; not a scroll, ignored')
            continue
        for base, sub in ((img_base, IMAGES_SUBDIR), (mesh_base, MESHES_SUBDIR)):
            if not base.is_dir():
                skipped.append((scroll, '*', f'no {sub}/ directory'))
        if not (img_base.is_dir() and mesh_base.is_dir()):
            continue

        images = group_by_cornice(
            img_base, walk_files(img_base, IMAGE_SUFFIXES), notes, 'image(s)')
        meshes = group_by_cornice(
            mesh_base, walk_files(mesh_base, ('.obj',)), notes, 'mesh(es)')

        for cornice in sorted(set(images) | set(meshes)):
            if cornices and cornice not in cornices:
                continue
            imgs = images.get(cornice, [])
            if not imgs:
                skipped.append((scroll, cornice,
                                f'no photos in {IMAGES_SUBDIR}/'))
                continue
            all_objs = meshes.get(cornice, [])
            if not all_objs:
                skipped.append((scroll, cornice,
                                f'no .obj in {MESHES_SUBDIR}/'))
                continue
            run_objs, run, older = newest_run(mesh_base, all_objs)
            if older:
                notes.append(f'{scroll}_{cornice}: using the newest run '
                             f'{run}; ignoring {", ".join(older)}')
            mesh, why = choose_mesh(run_objs, mesh_pattern, target_nm, band,
                                    enhancement)
            if mesh is None:
                skipped.append((scroll, cornice,
                                f'{why}' + (f' in {run}' if run else '')))
                continue
            if not mesh.with_suffix('.mtl').is_file():
                skipped.append((scroll, cornice,
                                f'{mesh.name} has no .mtl beside it, so '
                                f'it renders untextured and cannot match'))
                continue
            stems = defaultdict(list)
            for i in imgs:
                stems[Path(link_name(i)).stem].append(i)
            clash = [s for s, v in stems.items() if len(v) > 1]
            if clash:
                skipped.append((scroll, cornice,
                                f'photos share a name without extension: '
                                f'{", ".join(clash)} (outputs are keyed by '
                                f'it)'))
                continue
            jobs.append({'scroll': scroll, 'cornice': cornice,
                         'name': f'{scroll}_{cornice}',
                         'images': imgs, 'mesh': mesh, 'mesh_why': why})
    return jobs, skipped, notes


def stage_images(job, run_dir: Path) -> Path:
    """Link a cornice's photos into `<run-dir>/<name>/images/`.

    Only symlinks are ever removed, so a stale link from a photo that has since
    been deleted cannot linger as a view -- and a real file someone put there by
    hand is never touched.
    """
    images_dir = run_dir / job['name'] / 'images'
    images_dir.mkdir(parents=True, exist_ok=True)
    for p in images_dir.iterdir():
        if p.is_symlink():
            p.unlink()
    for src in job['images']:
        dst = images_dir / link_name(src)
        if dst.exists():
            sys.exit(f'{dst} exists and is not a link; remove it and rerun')
        dst.symlink_to(src.resolve())
    return images_dir


def main():
    argv = sys.argv[1:]
    passthrough = []
    if '--' in argv:
        i = argv.index('--')
        argv, passthrough = argv[:i], argv[i + 1:]

    parser = argparse.ArgumentParser(
        description='TEST: queue a pgs-localize-set registration for every '
                    'cornice of every scroll under ROOT. No database access; '
                    'everything is written under --run-dir. Arguments after '
                    '`--` go to every job.')
    parser.add_argument('root', type=Path,
                        help='Directory holding one folder per scroll')
    parser.add_argument('--pgs-container', type=Path, required=True,
                        help='pgs-recon container built from the '
                             'byu-registration branch')
    parser.add_argument('--camera', type=Path, default=None,
                        help='Starting camera file for the hand-held camera, '
                             'used for every cornice')
    parser.add_argument('--run-dir', type=Path, default=Path.cwd(),
                        help='Where every job writes (default: current '
                             'directory)')
    mesh = parser.add_argument_group(
        'reference mesh', 'Default: an IR-textured mesh (`_IR<band>`) from '
                          'the cornice\'s newest run, at the band nearest '
                          '--ir-target-nm, unenhanced over _FE1 over _FE2 ...')
    mesh.add_argument('--ir-target-nm', type=int, default=DEFAULT_TARGET_NM,
                      help='The hand-held photos\' band; the nearest IR mesh '
                           f'is used (default: {DEFAULT_TARGET_NM})')
    mesh.add_argument('--ir-band', type=int, default=None,
                      help='Use only IR meshes at exactly this band, e.g. 1050')
    mesh.add_argument('--ir-enhancement', default=None,
                      help='Use only this enhancement pass, e.g. FE2')
    mesh.add_argument('--mesh-pattern', default=None,
                      help='Replace the IR rule with a filename glob, '
                           'case-insensitive; must match exactly one mesh')
    parser.add_argument('--scroll', action='append', default=None,
                        help='Only this scroll (repeatable)')
    parser.add_argument('--cornice', action='append', default=None,
                        help='Only this cornice, e.g. Cr01 (repeatable)')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile (default: $EL_CLUSTER, else the '
                             'config\'s active one)')
    parser.add_argument('--time', default=DEFAULT_TIME)
    parser.add_argument('--cpus', type=int, default=DEFAULT_CPUS)
    parser.add_argument('--mem', default=None, help='e.g. 64G')
    parser.add_argument('--dry-run', action='store_true',
                        help='List what would be queued and why anything is '
                             'skipped; queue nothing, write nothing')
    args = parser.parse_args(argv)

    root = args.root.resolve()
    run_dir = args.run_dir.resolve()
    if not root.is_dir():
        sys.exit(f'{root} is not a directory')
    if run_dir == root or root in run_dir.parents:
        sys.exit(f'--run-dir {run_dir} is inside the input root {root}; put '
                 f'it beside it so outputs never mix with inputs')
    if args.camera is not None:
        args.camera = args.camera.resolve()
        if not args.camera.is_file():
            sys.exit(f'--camera not found: {args.camera}')
    container = args.pgs_container.resolve()
    if not container.is_file():
        sys.exit(f'--pgs-container not found: {container}')
    cornices = ({t for c in args.cornice for t in cornice_tokens(c)}
                if args.cornice else None)
    if args.cornice and not cornices:
        sys.exit(f'--cornice {args.cornice}: not a cornice name; use e.g. '
                 f'Cr01 or "Cornice 1"')

    if args.mesh_pattern and (args.ir_band or args.ir_enhancement):
        sys.exit('--mesh-pattern replaces the IR rule; it cannot be combined '
                 'with --ir-band or --ir-enhancement')
    jobs, skipped, notes = discover(root, args.mesh_pattern,
                                    set(args.scroll) if args.scroll else None,
                                    cornices, args.ir_target_nm, args.ir_band,
                                    args.ir_enhancement)

    # Resolved up front, and shown even on --dry-run: a wrong cluster used to
    # surface only as an sbatch error on every job. Same precedence as
    # cluster.load_profile, restated only to say which tier decided.
    if args.cluster:
        cluster_source = '--cluster'
    elif os.environ.get('EL_CLUSTER'):
        cluster_source = '$EL_CLUSTER'
    else:
        cluster_source = ('the config\'s `active` key ($EL_CLUSTER is not '
                          'set or not exported)')
    profile = cluster.load_profile(args.cluster)

    print(f'root: {root}')
    print(f'run dir: {run_dir}')
    print(f'cluster: {profile.name} (from {cluster_source}); partition '
          f'{profile.cpu_partition}, account {profile.cpu_account}')
    print(f'\n{len(jobs)} cornice(s) to register:')
    for j in jobs:
        print(f'  {j["name"]:<16} {len(j["images"]):>3} photo(s)  '
              f'mesh {j["mesh"].relative_to(root)}  ({j["mesh_why"]})')
    if skipped:
        print(f'\n{len(skipped)} skipped:')
        for scroll, cornice, why in skipped:
            print(f'  {scroll}_{cornice:<10} {why}')
    if notes:
        print('\nnotes:')
        for n in notes:
            print(f'  {n}')

    if args.dry_run or not jobs:
        if args.dry_run:
            print('\n--dry-run: nothing queued')
        return
    if shutil.which('sbatch') is None:
        sys.exit('sbatch not found; run this on a cluster login node')

    # Forwarded by --export=ALL: the job reads its cluster from $EL_CLUSTER and
    # imports common/cluster through PYTHONPATH. It cannot find them by its own
    # location (SLURM runs a copy from its spool dir) or by its working
    # directory, which is --run-dir rather than this checkout.
    cluster.export_cluster(profile)
    os.environ['PYTHONPATH'] = os.pathsep.join(
        [str(PIPELINE_DIR)] + ([os.environ['PYTHONPATH']]
                               if os.environ.get('PYTHONPATH') else []))

    log_dir = run_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    started = dt.now(tz.utc)
    record = {'test_run': True, 'started': started.isoformat(),
              'root': str(root), 'run_dir': str(run_dir),
              'container': str(container),
              'camera': str(args.camera) if args.camera else None,
              'cluster': profile.name, 'passthrough': passthrough,
              'queued': [], 'skipped': [
                  {'scroll': s, 'cornice': c, 'reason': r}
                  for s, c, r in skipped]}
    record_path = run_dir / f'batch_{started.strftime("%Y%m%d_%H%M%S")}.json'

    print('\nqueueing...')
    try:
        for j in jobs:
            images_dir = stage_images(j, run_dir)
            job_args = ['--ir-mesh', str(j['mesh'].resolve()),
                        '--images', str(images_dir),
                        '--name', j['name'],
                        '--pgs-container', str(container),
                        '--threads', str(args.cpus)]
            if args.camera is not None:
                job_args += ['--camera', str(args.camera)]
            job_args += passthrough
            cmd = ['sbatch', '--parsable',
                   '--job-name', f'regset_{j["name"]}',
                   '--chdir', str(run_dir),
                   '--output', str(log_dir / f'{j["name"]}_%j.txt'),
                   '--time', args.time,
                   '--cpus-per-task', str(args.cpus),
                   '--account', profile.cpu_account,
                   '--partition', profile.cpu_partition,
                   '--export', 'ALL']
            if args.mem:
                cmd += ['--mem', args.mem]
            cmd += [str(JOB_SCRIPT)] + job_args
            proc = sp.run(cmd, capture_output=True, text=True)
            if proc.returncode != 0:
                print(f'  {j["name"]}: sbatch failed ({proc.returncode}): '
                      f'{proc.stderr.strip()}')
                record['skipped'].append({'scroll': j['scroll'],
                                          'cornice': j['cornice'],
                                          'reason': f'sbatch failed: '
                                                    f'{proc.stderr.strip()}'})
                # Every job shares the partition, account, time and memory,
                # so the rest would fail the same way. Stop and say so.
                rest = jobs[jobs.index(j) + 1:]
                for r in rest:
                    record['skipped'].append({
                        'scroll': r['scroll'], 'cornice': r['cornice'],
                        'reason': 'not attempted: an earlier sbatch failed'})
                print(f'  stopping: the remaining {len(rest)} job(s) share '
                      f'these Slurm settings and would fail the same way')
                break
            job_id = proc.stdout.strip().split(';')[0]
            print(f'  {j["name"]}: job {job_id}')
            record['queued'].append({'scroll': j['scroll'],
                                     'cornice': j['cornice'],
                                     'job_id': job_id,
                                     'mesh': str(j['mesh']),
                                     'images': [str(i) for i in j['images']],
                                     'command': cmd})
    finally:
        # Written whatever happens: jobs already queued are running.
        record_path.write_text(json.dumps(record, indent=2))
        print(f'\n{len(record["queued"])} queued; record: {record_path}')


if __name__ == '__main__':
    main()
