"""Versioned train-only geometry; one original-RGB warp and all targets retained."""
from __future__ import annotations
import hashlib
import json
import math
import cv2
import numpy as np

VERSION = 'plate-geometry-B/1'
DEFAULT = dict(probability=.5, scale_min=.7, scale_max=1.3, degrees=5., translate=.05,
               min_visibility=.9, min_side_px=2., max_attempts=8)


def validate(config):
    if set(config) != set(DEFAULT):
        raise ValueError('AUGMENTATION_CONFIG_KEYS')
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in config.values()):
        raise ValueError('AUGMENTATION_CONFIG_FINITE')
    if not (0 <= config['probability'] <= 1 and 0 < config['scale_min'] <= config['scale_max'] <= 2
            and 0 <= config['degrees'] <= 15 and 0 <= config['translate'] <= .15
            and .9 <= config['min_visibility'] <= 1 and 0 < config['min_side_px'] <= 4
            and type(config['max_attempts']) is int and 1 <= config['max_attempts'] <= 32):
        raise ValueError('AUGMENTATION_CONFIG_RANGE')
    return dict(config)


def rng_for(seed, epoch, draw, image_id, config):
    if epoch < 0 or draw < 0:
        raise ValueError('NEGATIVE_RNG_KEY')
    key = json.dumps([VERSION, seed, epoch, draw, image_id, config], sort_keys=True, separators=(',', ':'))
    return np.random.RandomState(int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], 'big'))


def box_corners(boxes):
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if not np.isfinite(b).all() or not (b[:, 2:] > b[:, :2]).all():
        raise ValueError('INVALID_TARGET_BOX')
    return np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], axis=1)


def map_points(points, matrix):
    p = np.asarray(points, dtype=np.float64)
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (3, 3) or not np.isfinite(m).all() or abs(np.linalg.det(m)) < 1e-12:
        raise ValueError('INVALID_AFFINE_MATRIX')
    extended = np.concatenate([p, np.ones((*p.shape[:-1], 1))], axis=-1)
    mapped = extended @ m.T
    return mapped[..., :2] / mapped[..., 2:3]


def polygon_area(poly):
    p = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    return abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1))-np.dot(p[:, 1], np.roll(p[:, 0], -1))))/2 if len(p) >= 3 else 0.


def clip_polygon(poly, width, height):
    """Sutherland-Hodgman clipping in continuous pixel-edge coordinates."""
    points = [np.asarray(p, dtype=np.float64) for p in poly]
    for axis, limit, lower in [(0, 0., True), (0, float(width), False),
                               (1, 0., True), (1, float(height), False)]:
        previous, points = points, []
        if not previous:
            break
        for start, end in zip(previous, previous[1:]+previous[:1]):
            a = start[axis] >= limit if lower else start[axis] <= limit
            b = end[axis] >= limit if lower else end[axis] <= limit
            if a != b:
                point = start+(end-start)*((limit-start[axis])/(end[axis]-start[axis]))
                points.append(point)
            if b:
                points.append(end)
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def letterbox_matrix(source_shape, shape=(640, 640)):
    h, w = source_shape[:2]
    ht, wt = shape
    if min(h, w, ht, wt) <= 0:
        raise ValueError('INPUT_SHAPE')
    r = min(ht/h, wt/w)
    left = round((wt-round(w*r))/2-.1)
    top = round((ht-round(h*r))/2-.1)
    return np.array([[r, 0., left], [0., r, top], [0., 0., 1.]], dtype=np.float64)


def compose_matrix(source_shape, *, shape=(640, 640), scale=1., degrees=0., dx=0., dy=0.):
    ht, wt = shape
    rotation = np.eye(3)
    rotation[:2] = cv2.getRotationMatrix2D((wt/2, ht/2), degrees, scale)
    rotation[0, 2] += dx*wt
    rotation[1, 2] += dy*ht
    return rotation @ letterbox_matrix(source_shape, shape)


def transformed_targets(boxes, matrix, shape=(640, 640)):
    corners = map_points(box_corners(boxes), matrix)
    ht, wt = shape
    out, visibility, polygons = [], [], []
    for polygon in corners:
        clipped = clip_polygon(polygon, wt, ht)
        polygons.append(clipped.tolist())
        area = polygon_area(polygon)
        visibility.append(polygon_area(clipped)/area if area > 0 else 0.)
        if len(clipped):
            out.append([*clipped.min(axis=0), *clipped.max(axis=0)])
        else:
            out.append([0., 0., 0., 0.])
    return np.array(out, dtype=np.float64).reshape(-1, 4), np.array(visibility), corners, polygons


def warp_original(rgb, matrix, shape=(640, 640)):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('RGB_UINT8_REQUIRED')
    # Bbox edges use centers at index+0.5; OpenCV uses centers at integer indexes.
    plus = np.array([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
    minus = np.array([[1., 0., -.5], [0., 1., -.5], [0., 0., 1.]])
    pixel_matrix = minus @ matrix @ plus
    ht, wt = shape
    return cv2.warpAffine(rgb, pixel_matrix[:2], (wt, ht), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))


def choose_transform(boxes, source_shape, *, seed, epoch, draw, image_id, config, shape=(640, 640)):
    config = validate(config)
    source_corners = box_corners(boxes)
    rng = rng_for(seed, epoch, draw, image_id, config)
    attempted = bool(rng.random_sample() < config['probability'])
    audit = dict(version=VERSION, image_id=image_id, epoch=int(epoch), draw=int(draw),
                 requested=attempted, applied=False, fallback=False, attempts=0, rejected=[],
                 bbox_count=len(source_corners), source_shape=list(source_shape[:2]), input_shape=list(shape))
    if not attempted:
        return None, None, audit
    for attempt in range(config['max_attempts']):
        params = dict(scale=float(rng.uniform(config['scale_min'], config['scale_max'])),
                      degrees=float(rng.uniform(-config['degrees'], config['degrees'])),
                      dx=float(rng.uniform(-config['translate'], config['translate'])),
                      dy=float(rng.uniform(-config['translate'], config['translate'])))
        matrix = compose_matrix(source_shape, shape=shape, **params)
        mapped, visibility, corners, polygons = transformed_targets(boxes, matrix, shape)
        audit['attempts'] = attempt+1
        sides = mapped[:, 2:]-mapped[:, :2]
        accepted = (visibility >= config['min_visibility']-1e-9).all() and (sides >= config['min_side_px']).all()
        if accepted:
            audit.update(applied=True, parameters=params, source_to_canvas=matrix.tolist(),
                         canvas_to_source=np.linalg.inv(matrix).tolist(), visibility=visibility.tolist(),
                         transformed_corners=corners.tolist(), clipped_polygons=polygons,
                         clipped_bbox_count=int((visibility < 1-1e-9).sum()), dropped_bbox_count=0)
            return matrix, mapped, audit
        audit['rejected'].append(dict(parameters=params, visibility=visibility.tolist(), side_px=sides.tolist()))
    audit.update(fallback=True, clipped_bbox_count=0, dropped_bbox_count=0)
    return None, None, audit


def xyxy_normalized(boxes, shape=(640, 640)):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    h, w = shape
    return np.column_stack(((boxes[:, 0]+boxes[:, 2])/(2*w), (boxes[:, 1]+boxes[:, 3])/(2*h),
                            (boxes[:, 2]-boxes[:, 0])/w, (boxes[:, 3]-boxes[:, 1])/h))
