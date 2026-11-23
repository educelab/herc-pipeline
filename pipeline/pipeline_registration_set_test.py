#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-register-set-test
#SBATCH --output=logs/pipeline-register-set-test_%A_out.txt
#SBATCH --time=4:00:00
"""TEST ONLY: register a set of hand-held images with `pgs-localize-set`.

A cut-down sibling of `pipeline_registration.py` that drives the view-set
registration from pgs-recon's `byu-registration` branch (ADR 0013) instead of
the single-view spectral registration. It localizes every image in `--images`
against the PGS reconstruction's IR940 mesh, solves one shared K across the set,
runs QA, and textures the mesh from each image (and, by default, from all of
them at once).

What makes it a test rather than a stage:

* **Everything stays in the running directory.** Results are written to
  `./<job name>/` under the directory the script is run (or `sbatch`ed) from.
  There is no `--working-root`, no `--processed-root`, no publish, and no
  archive transfer -- nothing is moved or copied anywhere else.
* **No database.** No hercdb/neo4j status reporting (`report_stage`), no dataset
  UUIDs, and no `metadata.py` dataset record -- that reads the parents' records
  and checks their sample UUIDs, which is database bookkeeping. A plain
  `run_record.json` beside the outputs records what was run instead.
* **Nothing is gated.** The QA grade is logged, not enforced, so a poor result
  is left in place to be looked at rather than stopping the job.

The pgs-recon container must be built from the `byu-registration` branch: it is
the only image carrying `pgs-localize-set` and `pgs-localize-joint`. It is
therefore required here rather than resolved as the newest `pgs-recon*.sif`,
which could silently pick a `main` build. A preflight checks both tools exist.

Overhead: by default a virtual overhead is rendered from the IR940 mesh. Given
`--spec-dir`, the spectral 940 band is first localized with `pgs-localize`
exactly as `pipeline_registration.py` does, and that registered view is used as
the overhead instead (which also enables the overhead QA comparison).
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

from educelab.hpc.lmod import module
from educelab.hpc.local import run
from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from common import (SLURM_JOB_ID, SLURM_NODE_NAME, container_exec,
                    log_container, require_n, resolve_overlay, run_container,
                    setup_logging, step)
# Reused, not copied: the spectral camera, the 940 band pattern and the
# pgs-localize gate checks are the production ones, so the optional registered
# overhead is solved exactly as a real REG stage would solve it.
import pipeline_registration as reg

# Where the container's Python entry points live (see apptainer/pgs-recon.def's
# %runscript). `apptainer exec` does not run the runscript, so the preflight
# activates it itself.
CONTAINER_VENV = '/usr/local/educelab/pgs-recon/.venv/bin/activate'

# With --ir-mesh there is no recon archive to take the manifest from. Given the
# reference mesh explicitly, pgs-localize-set and the pgs-retexture calls it
# makes (--calibration mode, --mesh given) only check that `--recon-dir` holds a
# parseable manifest -- nothing in it is read -- so a placeholder satisfies them.
# Should a future pgs-recon start reading it on this path, the run fails loudly
# on the missing field rather than resolving something wrong.
STUB_MANIFEST = 'pgs-recon.json'
STUB_NOTE = ('Placeholder written by pipeline_registration_set_test.py: no '
             'pgs-recon manifest was available for this plate.')


def preflight(container, overlay, logger, flags=()) -> None:
    """Exit unless the container carries the view-set tools, and
    ``pgs-localize-set`` accepts each of ``flags``. An older build would
    otherwise refuse one only after the recon archive is unpacked."""
    code, out = container_exec(
        f'. {CONTAINER_VENV} 2>/dev/null; '
        f'command -v pgs-localize-set && command -v pgs-localize-joint',
        container, overlay)
    if code != 0:
        logger.error(f'{Path(container).name} does not carry pgs-localize-set '
                     f'and pgs-localize-joint. Build the pgs-recon image from '
                     f'the byu-registration branch. Probe output:\n{out}')
        sys.exit(1)
    logger.info('view-set tools: ' + ', '.join(out.split()))
    if not flags:
        return
    code, usage = container_exec(
        f'. {CONTAINER_VENV} 2>/dev/null; pgs-localize-set --help',
        container, overlay)
    missing = [f for f in flags if f not in usage.split()]
    if code != 0 or missing:
        logger.error(f'{Path(container).name}\'s pgs-localize-set does not '
                     f'accept {", ".join(missing) or "--help"}. Build the '
                     f'pgs-recon image from a newer byu-registration commit.')
        sys.exit(1)


def read_json(path: Path, logger):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        logger.warning(f'could not read {path} ({e})')
        return None


def main():
    parser = argparse.ArgumentParser(
        description='TEST: register a set of hand-held images to a PGS '
                    'reconstruction with pgs-localize-set. Writes only under '
                    'the current directory; no database access.')
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--pgs-dir', type=Path,
                        help='Path to processed PGS dataset (read only): its '
                             '*_IR940.obj and the manifest in '
                             'intermediate.tar.gz are used')
    source.add_argument('--ir-mesh', type=Path,
                        help='An IR940-textured mesh on its own, with its .mtl '
                             'and texture beside it (read only). Used by the '
                             'batch submitter for plates whose PGS dataset is '
                             'not to hand; see STUB_MANIFEST.')
    parser.add_argument('--images', '-i', required=True, type=Path,
                        help='Directory of hand-held images, one view each')
    parser.add_argument('--name', '-n', type=str,
                        help='Job name; also the output directory under the '
                             'current directory')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')

    vs_args = parser.add_argument_group('view set (pgs-localize-set)')
    vs_args.add_argument('--camera', type=Path, default=None,
                         help='Starting K and distortion for the hand-held '
                              'camera, as a flat camera file. Needed when the '
                              'images carry no EXIF focal length (most TIFFs).')
    vs_args.add_argument('--fix-intrinsic', action='store_true',
                         help='Hold K at --camera (a board-calibrated camera).')
    vs_args.add_argument('--focal-sweep', default=None, metavar='lo:hi:steps',
                         help='The focal cost curve\'s range, in pixels.')
    vs_args.add_argument('--divergence-px', type=float, default=None,
                         metavar='px',
                         help='The joint adjustment\'s divergence gate: a '
                              'view whose anchors reproject this much worse '
                              'under the joint solve gets its mesh-only '
                              'calibration instead. Default: '
                              'pgs-localize-joint\'s (1). It has no "off"; '
                              'a large value such as 100 disables it, which '
                              'on PHerc 118 Cr02 took QA from 15 failing '
                              'pairs to 3. Needs a container whose '
                              'pgs-localize-set has the flag.')
    mask = vs_args.add_mutually_exclusive_group()
    mask.add_argument('--mask', type=Path, default=None,
                      help='Image whose zero pixels are never matched. '
                           'Replaces the vignette mask.')
    mask.add_argument('--vignette-mask', default=True,
                      action=argparse.BooleanOptionalAction,
                      help='Mask the lens vignette, made from the first image.')
    vs_args.add_argument('--combined-texture', default=True,
                         action=argparse.BooleanOptionalAction,
                         help='Also texture one mesh from every view at once.')
    vs_args.add_argument('--skip-texture', action='store_true',
                         help='Stop after the calibrations.')
    vs_args.add_argument('--threads', type=int,
                         default=(int(os.environ['SLURM_CPUS_PER_TASK'])
                                  if 'SLURM_CPUS_PER_TASK' in os.environ
                                  else None))
    vs_args.add_argument('--dry-run', action='store_true',
                         help='Resolve the inputs, say which reference and '
                              'overhead would be used, and stop.')

    oh_args = parser.add_argument_group(
        'registered overhead (optional; default is a virtual overhead)')
    oh_args.add_argument('--spec-dir', type=Path, default=None,
                         help='Processed spectral dataset. Its 940 band is '
                              'localized with pgs-localize and used as the '
                              'overhead.')
    oh_args.add_argument('--spectral-camera', type=Path,
                         default=reg.SPECTRAL_CAMERA_FILE,
                         help='The spectral camera file for that localization '
                              '(default: the cluster\'s deployed one).')
    oh_args.add_argument('--expected-standoff', metavar='CM', type=float,
                         default=reg.DEFAULT_EXPECTED_STANDOFF)
    oh_args.add_argument('--standoff-tolerance', metavar='CM', type=float,
                         default=reg.DEFAULT_STANDOFF_TOLERANCE)
    oh_args.add_argument('--allow-gate-failure', action='store_true',
                         help='Use the overhead even when pgs-localize fails a '
                              'gate.')

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--pgs-container', type=Path, required=True,
                          help='pgs-recon container built from the '
                               'byu-registration branch')
    cnt_args.add_argument('--overlay-root', type=Path,
                          default=reg._PROFILE.overlay_dir)
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-register-set-test')

    # Everything this run writes lives under the running directory.
    run_dir = Path.cwd().resolve()
    pgs_dir = args.pgs_dir.resolve() if args.pgs_dir else None
    images_dir = args.images.resolve()
    job_start = dt.now(tz.utc)
    stem = (pgs_dir.name if pgs_dir else args.ir_mesh.stem).partition('_')[0]
    job_name = args.name or (
        f'{stem}_regset_test_{job_start.strftime("%Y%m%d_%H%M%S")}')
    working_dir = (run_dir / job_name).resolve()
    if run_dir not in working_dir.parents:
        logger.error(f'--name must name a directory under {run_dir}; '
                     f'{working_dir} is not')
        sys.exit(1)
    for p, what in ((pgs_dir, '--pgs-dir'), (images_dir, '--images')):
        if p is not None and not p.is_dir():
            logger.error(f'{what} is not a directory: {p}')
            sys.exit(1)
    if args.fix_intrinsic and args.camera is None:
        logger.error('--fix-intrinsic holds K at --camera; give one.')
        sys.exit(1)
    if args.camera is not None and not args.camera.is_file():
        logger.error(f'--camera not found: {args.camera}')
        sys.exit(1)
    if args.combined_texture and args.skip_texture:
        logger.info('--skip-texture: not making the combined texture')
        args.combined_texture = False

    pgs_container = args.pgs_container.resolve()
    if not pgs_container.is_file():
        logger.error(f'--pgs-container not found: {pgs_container}')
        sys.exit(1)
    pgs_overlay = resolve_overlay(pgs_container, args.overlay_root)

    logger.info(f'TEST RUN: results stay in {working_dir}; nothing is '
                f'published and no database is touched')
    logger.info(f'job name: {job_name}')
    logger.info(f'pgs dataset directory: {pgs_dir}' if pgs_dir else
                f'IR940 mesh given directly: {args.ir_mesh}')
    logger.info(f'hand-held images: {images_dir}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    log_container(logger, 'pgs-recon', pgs_container, pgs_overlay)

    logger.info('loading apptainer')
    module('load', *reg._PROFILE.apptainer_modules)
    preflight(pgs_container, pgs_overlay, logger,
              flags=['--divergence-px'] if args.divergence_px is not None
              else [])

    # Inputs from the PGS deliverables. The IR940 mesh is both the reference
    # every image is matched against and, by pgs-localize-set's default, the
    # mesh that is textured.
    if pgs_dir is not None:
        ir940_mesh = require_n(pgs_dir, '*_IR940.obj', logger=logger)
        recon_archive = pgs_dir / 'intermediate.tar.gz'
        if not recon_archive.exists():
            logger.error(f'recon intermediate archive not found: '
                         f'{recon_archive}')
            sys.exit(1)
    else:
        ir940_mesh = args.ir_mesh.resolve()
        recon_archive = None
        if not ir940_mesh.is_file():
            logger.error(f'--ir-mesh not found: {ir940_mesh}')
            sys.exit(1)
        if not ir940_mesh.with_suffix('.mtl').is_file():
            logger.warning(f'no {ir940_mesh.with_suffix(".mtl").name} beside '
                           f'{ir940_mesh.name}: the reference renders '
                           f'untextured and nothing will match')
    logger.info(f'IR940 reference mesh: {ir940_mesh}')

    recon_dir = working_dir / 'recon'
    viewset_dir = working_dir / 'viewset'
    working_dir.mkdir(parents=True, exist_ok=True)
    recon_dir.mkdir(parents=True, exist_ok=True)

    # pgs-localize-set needs a pgs-recon output directory with its manifest:
    # the packaged PGS dataset has only the dataset's own metadata.json, which
    # find_manifest would mistake for a pre-2.0 manifest. Same extraction as
    # pipeline_registration.py.
    if recon_archive is not None:
        with step(logger, 'extracting recon manifest from recon archive'):
            run(['tar', '-xzf', str(recon_archive), '-C', str(recon_dir),
                 '--wildcards', '--no-wildcards-match-slash', '*.json'])
            if not any(recon_dir.glob('*.json')):
                logger.error(f'no pgs-recon manifest at the root of '
                             f'{recon_archive}')
                sys.exit(1)
    else:
        (recon_dir / STUB_MANIFEST).write_text(json.dumps(
            {'stub': True, 'note': STUB_NOTE}, indent=2))
        logger.info(f'no recon archive: wrote a placeholder '
                    f'{recon_dir / STUB_MANIFEST}')

    # The overhead: registered from the spectral 940 band, or virtual.
    overhead_args = ['--virtual-overhead']
    overhead_record = {'kind': 'virtual'}
    if args.spec_dir is not None:
        spec_dir = args.spec_dir.resolve() / 'Processed'
        query = require_n(spec_dir, reg.REG_BAND_PATTERN, logger=logger)
        if not args.spectral_camera.is_file():
            logger.error(f'spectral camera file not found: '
                         f'{args.spectral_camera}')
            sys.exit(1)
        calib_dir = working_dir / 'overhead'
        calib_json = calib_dir / f'{stem}_spectral_calibration.json'
        report = calib_dir / f'{stem}_localize_report.json'
        with step(logger, 'localizing the spectral overhead (pgs-localize)'):
            calib_dir.mkdir(parents=True, exist_ok=True)
            run_container([
                'pgs-localize',
                '--image', str(query),
                '--mesh', str(ir940_mesh),
                '--camera', str(args.spectral_camera),
                '--expected-standoff', str(args.expected_standoff),
                '--standoff-tolerance', str(args.standoff_tolerance),
                '--output-calibration', str(calib_json),
                '--output-camera', str(calib_dir / f'{stem}_camera.txt'),
                '--report', str(report),
                '--qa-render', str(calib_dir / f'{stem}_localize_qa.png'),
            ], container=pgs_container, overlay=pgs_overlay)
            if not calib_json.exists():
                logger.error(f'pgs-localize produced no calibration at '
                             f'{calib_json}')
                sys.exit(1)
            localize = reg.read_localize_report(report, logger)
            z_extent = reg.mesh_z_extent(ir940_mesh, logger)
            reg.check_localize_gates(localize, logger,
                                     args.allow_gate_failure, z_extent)
        overhead_args = ['--overhead-calibration', str(calib_json),
                         '--overhead-image', str(query)]
        overhead_record = {
            'kind': 'registered',
            'image': str(query),
            'calibration': str(calib_json),
            'spectral_camera': str(args.spectral_camera),
            'measurements': reg.measure_localization(localize, z_extent),
        }

    command = [
        'pgs-localize-set',
        '--recon-dir', str(recon_dir),
        '--ir-reference-mesh', str(ir940_mesh),
        '--images', str(images_dir),
        '--output', str(viewset_dir),
        *overhead_args,
    ]
    if args.camera is not None:
        command += ['--camera', str(args.camera.resolve())]
    if args.fix_intrinsic:
        command.append('--fix-intrinsic')
    if args.focal_sweep:
        command += ['--focal-sweep', args.focal_sweep]
    # `is not None`: 0 is a gate, not an omission.
    if args.divergence_px is not None:
        command += ['--divergence-px', str(args.divergence_px)]
    if args.mask is not None:
        command += ['--mask', str(args.mask.resolve())]
    elif args.vignette_mask:
        command.append('--vignette-mask')
    if args.combined_texture:
        command.append('--combined-texture')
    if args.skip_texture:
        command.append('--skip-texture')
    if args.threads:
        command += ['--threads', str(args.threads)]
    if args.dry_run:
        command.append('--dry-run')
    command += ['--log-level', 'DEBUG' if args.log_level == 'DEBUG'
                else 'INFO']

    # A local record of the run, in place of the dataset metadata/database.
    record = {
        'test_run': True,
        'job_name': job_name,
        'started': job_start.isoformat(),
        'argv': sys.argv,
        'pgs_dir': str(pgs_dir) if pgs_dir else None,
        'stub_manifest': recon_archive is None,
        'images': str(images_dir),
        'ir_reference_mesh': str(ir940_mesh),
        'container': str(pgs_container),
        'overlay': str(pgs_overlay) if pgs_overlay else None,
        'camera': str(args.camera) if args.camera else None,
        'camera_contents': (args.camera.read_text()
                            if args.camera is not None else None),
        'overhead': overhead_record,
        'command': command,
        'slurm_job_id': SLURM_JOB_ID,
        'slurm_node': SLURM_NODE_NAME,
    }
    record_path = working_dir / 'run_record.json'
    record_path.write_text(json.dumps(record, indent=2))

    with step(logger, 'registering the image set (pgs-localize-set)'):
        run_container(command, container=pgs_container, overlay=pgs_overlay)

    if not args.dry_run:
        # Report, don't gate: this is a test, and a bad grade is something to
        # look at in place.
        joint = read_json(viewset_dir / 'joint' / 'report.json', logger)
        if joint is not None:
            logger.info(f'joint adjustment intrinsic_emitted: '
                        f'{joint.get("intrinsic_emitted")}')
        qa = read_json(viewset_dir / 'qa' / 'report.json', logger)
        if qa is not None:
            worst = qa.get('worst')
            log = logger.info if worst == 'pass' else logger.warning
            log(f'view-set QA worst grade: {worst}')
        meshes = sorted(viewset_dir.glob('views/*/textured/*.obj'))
        logger.info(f'{len(meshes)} per-view textured mesh(es)'
                    + ''.join(f'\n - {m}' for m in meshes))
        combined = viewset_dir / 'combined' / 'combined.obj'
        if combined.exists():
            logger.info(f'combined texture: {combined}')
        record['qa_worst'] = qa.get('worst') if qa else None
        record['joint_intrinsic_emitted'] = (joint.get('intrinsic_emitted')
                                             if joint else None)

    record['finished'] = dt.now(tz.utc).isoformat()
    record_path.write_text(json.dumps(record, indent=2))

    logger.info(f'results left in {working_dir}')
    logger.info(f'job complete ({timedelta_str(dt.now(tz.utc) - job_start)})')


if __name__ == '__main__':
    # Deliberately no hercdb_status.report_stage(): this test touches no
    # database.
    main()
