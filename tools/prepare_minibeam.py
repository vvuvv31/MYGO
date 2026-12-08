#!/usr/bin/env python3
"""Create fixed-CT field poses/configs and a shift-major Dij campaign.

Inputs are MAIGO CCTG v3, a uint8 BODY mask on exactly that grid, and one
MAIGO spot CSV per field. No CT rotation/resampling or dose calculation.
Dependencies: numpy, PyYAML. Coordinates are DICOM LPS, isocentre at (0,0,0).
"""
import argparse
import csv
import json
from pathlib import Path
import struct
import numpy as np
import yaml


def grid_header(path):
    with open(path, 'rb') as f:
        raw = f.read(44)
    magic, version, nx, ny, nz, *coords = struct.unpack('<4s4I6f', raw)
    if magic != b'CCTG' or version != 3 or min(nx, ny, nz) == 0:
        raise ValueError('Expected CCTG v3')
    origin, spacing = np.array(coords[:3]), np.array(coords[3:])
    if not np.all(np.isfinite(coords)) or np.any(spacing <= 0):
        raise ValueError('Invalid CT geometry')
    if Path(path).stat().st_size != 44 + 5*nx*ny*nz + 4 + 25*8:
        raise ValueError('Unexpected CCTG v3 size')
    return (nx, ny, nz), origin, spacing


def body_planes(mask, origin, spacing, axes, radius):
    """Conservative upstream support plane and exact central-ray voxel entry."""
    u, v, w = axes
    first = np.inf
    central = np.inf
    half = spacing / 2
    transverse_margin = np.linalg.norm(half)
    for iz in range(mask.shape[0]):
        iy, ix = np.nonzero(mask[iz])
        if not len(ix):
            continue
        p = origin + (np.column_stack((ix, iy, np.full(len(ix), iz))) + .5)*spacing
        pu, pv, pw = p @ u, p @ v, p @ w
        inside = pu*pu + pv*pv <= (radius+transverse_margin)**2
        if inside.any():
            first = min(first, float(pw[inside].min() - half @ np.abs(w)))
        enter = np.full(len(p), -np.inf)
        leave = np.full(len(p), np.inf)
        valid = np.ones(len(p), dtype=bool)
        for k in range(3):
            if abs(w[k]) < 1e-10:
                valid &= (p[:, k]-half[k] <= 0) & (p[:, k]+half[k] > 0)
            else:
                a, b = (p[:, k]-half[k])/w[k], (p[:, k]+half[k])/w[k]
                enter = np.maximum(enter, np.minimum(a, b))
                leave = np.minimum(leave, np.maximum(a, b))
        hit = valid & (leave > enter)
        if hit.any():
            central = min(central, float(enter[hit].min()))
    if not np.isfinite(first) or not np.isfinite(central):
        raise ValueError('BODY must intersect the central ray and collimator footprint')
    return first, central


def ray_coverage(rows, config, axes, planes):
    """Project central spot rays onto both Cu faces; finite source geometry included."""
    u, v, w = axes
    sad = float(config.get('tps_virtual_source_to_isocenter_mm', 0)) or float(config.get('tps_sad_mm', 1000))
    mx = float(config.get('tps_virtual_scanning_magnet_x_mm', 0))
    my = float(config.get('tps_virtual_scanning_magnet_y_mm', 0))
    points = []
    for row in rows:
        if row.get('source_x_mm', '').strip():
            p = np.array([float(row[f'source_{a}_mm']) for a in 'xyz'])
            d = np.array([float(row[f'direction_{a}']) for a in 'xyz'])
        else:
            x, y = float(row['x_mm']), float(row['y_mm'])
            # MAIGO DICOM-LPS scanning coordinates: +x along u, +y toward +Z=-v.
            if mx > 0 and my > 0:
                p = x*(mx-sad)/mx*u-y*(my-sad)/my*v-sad*w
                d = x/mx*u-y/my*v+w
            else:
                p, d = x*u-y*v-sad*w, w
        if not np.all(np.isfinite(p)) or not np.all(np.isfinite(d)) or d @ w <= 0:
            raise ValueError('Invalid spot source/direction')
        if p @ w >= min(planes):
            raise ValueError('Source plane is not upstream of copper')
        for plane in planes:
            q = p + (plane-p @ w)/(d @ w)*d
            points.append((q @ u, q @ v))
    return np.array(points)


def prepare(args):
    root = Path(args.out).resolve()
    if root.exists():
        raise ValueError('Output directory must be new')
    ct, body = Path(args.ct).resolve(), Path(args.body).resolve()
    shape, origin, spacing = grid_header(ct)
    if body.stat().st_size != int(np.prod(shape)):
        raise ValueError('BODY mask must be uint8, x-fastest, on the CCTG grid')
    mask = np.memmap(body, dtype='u1', mode='r', shape=shape[::-1])
    if np.any(origin >= 0) or np.any(origin+np.array(shape)*spacing <= 0):
        raise ValueError('CT must contain the isocentre at the origin')
    template = yaml.safe_load(Path(args.template).read_text())
    if template.get('tps_apply_topas_patient_placement') or template.get('spots_patient_rot_z_deg', 0):
        raise ValueError('Patient repacking/placement is incompatible with fixed-CT frames')
    dimensions = [args.width, args.pitch, args.thickness, args.radius, args.gap, args.margin]
    if not all(np.isfinite(dimensions)) or min(dimensions) <= 0 or args.width >= args.pitch:
        raise ValueError('Invalid collimator dimensions')
    if not all(np.isfinite(args.angles)) or len(set(args.angles)) != len(args.angles):
        raise ValueError('Angles must be finite and unique')
    if len(set(args.shifts)) != len(args.shifts) or not all(0 <= f < 1 for f in args.shifts):
        raise ValueError('Shift fractions must be unique and in [0,1)')
    repo = Path(args.repo).resolve()
    for k, value in list(template.items()):
        if k in ('ct_grid_file', 'tps_spots_file', 'minibeam_frame_file'):
            continue
        if k.endswith('_file') and value and not Path(str(value)).is_absolute():
            p = repo / str(value)
            if not p.is_file():
                raise ValueError(f'Missing template input: {p}')
            template[k] = str(p)
    fields = []
    for ia, angle in enumerate(args.angles):
        path = Path(args.spots_pattern.format(angle=angle, index=ia)).resolve()
        with path.open() as f:
            rows = list(csv.DictReader(line for line in f if not line.lstrip().startswith('#')))
        if not rows:
            raise ValueError(f'No spots: {path}')
        for row in rows:
            for k in ('energy_MeV', 'x_mm', 'y_mm', 'weight'):
                if not np.isfinite(float(row[k])):
                    raise ValueError(f'Nonfinite spot {k}')
            if float(row['energy_MeV']) <= 0:
                raise ValueError('Spot energy must be positive')
            for k, expected in [('gantry_angle_deg', angle), ('couch_angle_deg', 0), ('collimator_angle_deg', 0)]:
                if row.get(k, '').strip() and abs(float(row[k])-expected) > 1e-8:
                    raise ValueError(f'Field CSV {k} conflicts with generated geometry')
        theta = np.deg2rad(angle)
        axes = np.array([[np.cos(theta), np.sin(theta), 0], [0, 0, -1], [-np.sin(theta), np.cos(theta), 0]])
        first, central = body_planes(mask, origin, spacing, axes, args.radius+max(args.shifts)*args.pitch)
        reference = central if args.skin_reference == 'central' else first
        downstream = reference - args.gap
        handoff = first - .01
        if downstream > handoff:
            raise ValueError('Copper overlaps upstream BODY support; use nearest skin reference or adjust geometry')
        coverage = ray_coverage(rows, template, axes, [downstream-args.thickness, downstream])
        coverage = np.vstack((coverage, [(float(r['x_mm']), -float(r['y_mm'])) for r in rows]))
        for fraction in args.shifts:
            shifted = coverage - [fraction*args.pitch, 0]
            if np.max(np.linalg.norm(shifted, axis=1)) + args.margin >= args.radius:
                raise ValueError('Shifted cylinder cannot cover all spot rays plus margin')
        length = 2*(np.max(np.abs(coverage[:, 1])) + args.margin)
        reach = max(abs(coverage[:, 0].min()-f*args.pitch) for f in args.shifts)
        reach = max(reach, max(abs(coverage[:, 0].max()-f*args.pitch) for f in args.shifts))
        count = 2*int(np.ceil((reach+args.margin)/args.pitch))+1
        fields.append(dict(index=ia, angle=angle, spots=str(path), columns=len(rows),
            first_skin_mm=first, central_skin_mm=central, downstream_mm=downstream,
            handoff_mm=handoff, axes=axes.tolist(), origin=(axes[2]*handoff).tolist(),
            centre_z=downstream-args.thickness/2-handoff, slit_count=count, slit_length_mm=float(length)))
    root.mkdir(parents=True)
    jobs = []
    seed = int(template.get('random_seed', 1))
    for ishift, fraction in enumerate(args.shifts):
        for field in fields:
            tag = f'dij_angle{field["angle"]:g}_shift{fraction:g}'
            pose = root / (tag+'.frame')
            numbers = field['origin'] + sum(field['axes'], []) + [field['centre_z']]
            pose.write_text('MAIGO_BEAM_FRAME_V1\n'+' '.join(format(v, '.17g') for v in numbers)+'\n')
            config = dict(template)
            config.update(ct_grid_file=str(ct), enable_ct_grid=True, tpsSource=True,
                tps_spots_file=field['spots'], tps_angle_convention='dicom_lps',
                enable_tps_coordinate_system=True, tps_beam_angle_deg=field['angle'], tps_isocenter_z_mm=0,
                enable_flat_source=False, minibeam=True, minibeam_frame_file=str(pose),
                minibeam_radius_mm=args.radius, minibeam_collimator_thickness_mm=args.thickness,
                minibeam_slit_thickness_mm=args.thickness, minibeam_slit_width_mm=args.width,
                minibeam_slit_pitch_mm=args.pitch, minibeam_slit_offset_mm=fraction*args.pitch,
                minibeam_slit_count=field['slit_count'], minibeam_slit_length_mm=field['slit_length_mm'],
                minibeam_collimator_angle_deg=0, dose_output_scale=1, dose_to_medium=False, LET=False,
                random_seed=seed,
                spots_enable_upstream_air_energy_loss=False)
            config.pop('letd_output_prefix', None)
            out = root / (tag+'.yaml'); out.write_text(yaml.safe_dump(config, sort_keys=False))
            jobs.append(dict(config=str(out), output=str(root/'dij'/tag),
                angle_deg=field['angle'], shift_fraction=fraction, offset_mm=fraction*args.pitch,
                columns=field['columns']))
            seed += field['columns']*1000003
            if seed >= 2**64:
                raise ValueError('Campaign seed range overflows')
    manifest = dict(version=1, ct=str(ct), body=str(body), skin_reference=args.skin_reference,
                    shift_direction='periodic', fields=fields, jobs=jobs)
    (root/'campaign.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(f'Prepared {len(jobs)} matrices; {sum(j["columns"] for j in jobs)} spot-energy columns')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('template', 'repo', 'ct', 'body', 'spots-pattern', 'out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--skin-reference', choices=['central', 'nearest'], required=True)
    p.add_argument('--shift-direction', choices=['periodic'], required=True,
                   help='Perpendicular to slit length, along pitch; fraction * pitch in mm')
    p.add_argument('--angles', nargs='+', type=float, default=list(range(0, 360, 45)))
    p.add_argument('--shifts', nargs='+', type=float, default=[0, .25, .5, .75])
    for name, value in [('width', .4), ('pitch', 3), ('thickness', 60), ('radius', 75), ('gap', 60), ('margin', 3)]:
        p.add_argument('--'+name, type=float, default=value)
    prepare(p.parse_args())
