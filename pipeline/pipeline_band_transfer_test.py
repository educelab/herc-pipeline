#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-band-transfer-test
#SBATCH --output=logs/pipeline-band-transfer-test_%A_out.txt
#SBATCH --time=4:00:00
"""TEST ONLY: texture a band group through a registered group's cameras.

``--reference`` is a finished ``pipeline_registration_set_test.py`` run of one
band group of a cornice. Each tile in ``--images`` (another band group of the
same cornice, or the reference group itself, restaged) is paired with the
reference tile at its grid position, then:

1. **align**: the pair is compared by phase correlation (``band_transfer``)
   to check the camera did not move or refocus between the bands. Logged and
   recorded, never gated.
2. **retexture**: ``pgs-retexture --calibration`` projects the tile through
   the reference tile's calibration onto the reference's mesh. Every band's
   mesh for a tile has the same geometry and UVs; only the image differs.
3. **combined**: one mesh textured from every tile at once, as
   ``pgs-localize-set --combined-texture`` does.

Everything is written to ``./<name>/`` under the running directory, as the
set-test does: ``alignment.json``, ``views/<stem>/textured/``, ``combined/``
and ``run_record.json``. No database, no publishing.
"""
import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

from educelab.hpc.lmod import module
from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path

add_cwd_to_path()
from cluster import load_profile
from common import (SLURM_JOB_ID, SLURM_NODE_NAME, log_container,
                    resolve_overlay, run_container, setup_logging, step)
import band_transfer as bt

_PROFILE = load_profile()

IMAGE_SUFFIXES = ('.png', '.tif', '.tiff', '.jpg', '.jpeg')


def main():
    parser = argparse.ArgumentParser(
        description='TEST: texture a band group through another group\'s '
                    'registration. Writes only under the current directory.')
    parser.add_argument('--reference', required=True, type=Path,
                        help='A pipeline_registration_set_test.py run '
                             'directory of the reference band group')
    parser.add_argument('--images', '-i', required=True, type=Path,
                        help='Staged tiles of the band group to texture')
    parser.add_argument('--name', '-n', required=True,
                        help='Output directory under the current directory')
    parser.add_argument('--mesh', type=Path, default=None,
                        help='Mesh to texture (default: the reference run\'s '
                             'ir_reference_mesh)')
    parser.add_argument('--pgs-container', type=Path, default=None,
                        help='pgs-recon container (default: the one the '
                             'reference ran with)')
    parser.add_argument('--overlay-root', type=Path,
                        default=_PROFILE.overlay_dir)
    parser.add_argument('--combined-texture', default=True,
                        action=argparse.BooleanOptionalAction)
    parser.add_argument('--check-only', action='store_true',
                        help='Measure the alignment and stop.')
    parser.add_argument('--force', action='store_true',
                        help='Retexture tiles whose mesh is already current.')
    parser.add_argument('--threads', type=int,
                        default=(int(os.environ['SLURM_CPUS_PER_TASK'])
                                 if 'SLURM_CPUS_PER_TASK' in os.environ
                                 else None))
    parser.add_argument('--log-level', type=str.upper, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-band-transfer-test')
    job_start = dt.now(tz.utc)

    run_dir = Path.cwd().resolve()
    working_dir = (run_dir / args.name).resolve()
    if run_dir not in working_dir.parents:
        sys.exit(f'--name must name a directory under {run_dir}')
    reference = args.reference.resolve()
    ref_record_path = reference / 'run_record.json'
    if not (reference / 'viewset').is_dir() or not ref_record_path.is_file():
        sys.exit(f'{reference} is not a finished set-test run (no viewset/ '
                 f'or run_record.json)')
    ref_record = json.loads(ref_record_path.read_text())
    mesh = (args.mesh or Path(ref_record['ir_reference_mesh'])).resolve()
    container = (args.pgs_container
                 or Path(ref_record['container'])).resolve()
    for p, what in ((mesh, 'mesh'), (container, 'container')):
        if not p.is_file():
            sys.exit(f'{what} not found: {p}')
    overlay = resolve_overlay(container, args.overlay_root)
    images_dir = args.images.resolve()
    images = sorted(p for p in images_dir.iterdir()
                    if p.suffix.lower() in IMAGE_SUFFIXES
                    and not p.name.startswith('.'))

    pairs, unpaired = bt.pair_tiles(reference, images)
    logger.info(f'TEST RUN: results stay in {working_dir}')
    logger.info(f'reference run: {reference} '
                f'(QA worst: {ref_record.get("qa_worst")})')
    logger.info(f'{len(pairs)} of {len(images)} tile(s) paired')
    for note in unpaired:
        logger.warning(note)
    log_container(logger, 'pgs-recon', container, overlay)
    if not pairs:
        sys.exit('nothing to texture')

    working_dir.mkdir(parents=True, exist_ok=True)
    # Run from the working directory, which the container sees, rather than
    # from the checkout, which it may not.
    helper = working_dir / 'band_transfer.py'
    shutil.copyfile(bt.__file__, helper)
    spec = bt.write_spec(working_dir / 'spec.json', pairs, mesh=str(mesh),
                         output=str(working_dir / 'combined'),
                         threads=args.threads)
    record = {'test_run': True, 'job_name': args.name,
              'started': job_start.isoformat(), 'argv': sys.argv,
              'reference': str(reference),
              'reference_qa_worst': ref_record.get('qa_worst'),
              'images': str(images_dir), 'mesh': str(mesh),
              'container': str(container),
              'overlay': str(overlay) if overlay else None,
              'pairs': pairs, 'unpaired': unpaired,
              'slurm_job_id': SLURM_JOB_ID, 'slurm_node': SLURM_NODE_NAME}
    record_path = working_dir / 'run_record.json'
    record_path.write_text(json.dumps(record, indent=2))

    module('load', *_PROFILE.apptainer_modules)

    alignment_path = working_dir / 'alignment.json'
    with step(logger, 'measuring band alignment against the reference'):
        run_container(['python', '-I', str(helper), 'align', str(spec),
                       str(alignment_path)], container=container,
                      overlay=overlay)
    alignment = json.loads(alignment_path.read_text())
    record['alignment_worst'] = alignment['worst']
    record['alignment_counts'] = alignment['counts']
    log = logger.info if alignment['worst'] == 'ok' else logger.warning
    log(f'alignment worst grade: {alignment["worst"]} {alignment["counts"]}')
    if args.check_only:
        _finish(record, record_path, job_start, logger)
        return

    retextured = []
    with step(logger, f'retexturing {len(pairs)} tile(s)'):
        for p in pairs:
            view = working_dir / 'views' / p['stem']
            target = view / 'textured' / f'{p["stem"]}.obj'
            newest = max(Path(p[k]).stat().st_mtime
                         for k in ('image', 'calibration'))
            if (not args.force and target.exists()
                    and target.stat().st_mtime > newest):
                logger.info(f'{p["stem"]}: current, skipping')
                retextured.append(p['stem'])
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                run_container([
                    'pgs-retexture',
                    '-i', p['image'],
                    '--calibration', p['calibration'],
                    '-r', str(reference / 'recon'),
                    '--mesh', str(mesh),
                    '--output-mesh', str(target),
                    '--working-dir', str(view),
                ], container=container, overlay=overlay)
            except SystemExit as e:
                # One tile failing should not cost the others.
                logger.error(f'{p["stem"]}: retexture failed ({e.code})')
                continue
            retextured.append(p['stem'])
    record['retextured'] = retextured

    # Built from the reference's calibrations, not the per-tile meshes, so it
    # runs whatever happened above.
    if args.combined_texture and len(pairs) >= 2:
        with step(logger, 'texturing the combined mesh'):
            try:
                run_container(['python', '-I', str(helper), 'combined',
                               str(spec)], container=container,
                              overlay=overlay)
                record['combined'] = str(working_dir / 'combined' /
                                         'combined.obj')
            except SystemExit as e:
                logger.error(f'combined texture failed ({e.code}); the '
                             f'per-tile meshes are unaffected')
                record['combined'] = None

    _finish(record, record_path, job_start, logger)


def _finish(record, record_path, job_start, logger):
    record['finished'] = dt.now(tz.utc).isoformat()
    record_path.write_text(json.dumps(record, indent=2))
    logger.info(f'results left in {record_path.parent}')
    logger.info(f'job complete ({timedelta_str(dt.now(tz.utc) - job_start)})')


if __name__ == '__main__':
    main()
