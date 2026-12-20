"""Build the held-out validation pairs and the O-HAZE test split.

Validation: I-HAZE 26-30 and O-HAZE 36-40, long side 640, for monitoring only.
O-HAZE test: 41-45 at native size, so it never overlaps validation.
"""
import os
import os.path as osp
import shutil
from glob import glob

import cv2

IH, OH = 'Datasets/ihaze/I-HAZE/val', 'Datasets/ohaze/O-HAZY'


def one(pattern):
    hits = glob(pattern)
    if len(hits) != 1:
        raise FileNotFoundError(f'expected one file for {pattern}, found {hits}')
    return hits[0]


def main(long_side=640):
    for d in ('Datasets/val_v2/hazy', 'Datasets/val_v2/gt', 'Datasets/ohaze_v2_test/hazy', 'Datasets/ohaze_v2_test/gt'):
        os.makedirs(d, exist_ok=True)
    pairs = [(f'ihaze_{i}', one(f'{IH}/hazy/ih{i}_hazy.*'), one(f'{IH}/clear/ih{i}.*')) for i in range(26, 31)]
    pairs += [(f'ohaze_{i}', one(f'{OH}/hazy/{i}_outdoor.*'), one(f'{OH}/GT/{i}_outdoor.*')) for i in range(36, 41)]
    for name, hazy, gt in pairs:
        h, w = cv2.imread(hazy).shape[:2]
        s = min(1.0, long_side / max(h, w))
        size = (round(w * s), round(h * s))
        for src, sub in ((hazy, 'hazy'), (gt, 'gt')):
            cv2.imwrite(f'Datasets/val_v2/{sub}/{name}.png', cv2.resize(cv2.imread(src), size, interpolation=cv2.INTER_AREA))
    for i in range(41, 46):
        for src, sub in ((one(f'{OH}/hazy/{i}_outdoor.*'), 'hazy'), (one(f'{OH}/GT/{i}_outdoor.*'), 'gt')):
            shutil.copy(src, f'Datasets/ohaze_v2_test/{sub}/{i}{osp.splitext(src)[1].lower()}')
    print(f'PASS {len(pairs)} validation pairs, 5 O-HAZE test pairs')


if __name__ == '__main__':
    main()
