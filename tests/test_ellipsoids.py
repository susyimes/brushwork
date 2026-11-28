"""Sketch.ellipsoids: many rounded forms, each worked out only inside its own box."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from brushwork import Studio, run_ops
from brushwork import color as C
from brushwork.drawing import Drawing
from brushwork.sketch import Sketch


def srgb(sk, x, y):
    """The intended colour at a point (units), as 0..255 sRGB."""
    iy, ix = int(y * sk.s), int(x * sk.s)
    return C.lin_to_srgb(np.clip(sk.target[iy, ix], 0, 1)) * 255


class EllipsoidTests(unittest.TestCase):
    def test_flat_items_touch_only_their_own_boxes(self):
        sk = Sketch(400, 300)
        sk.background('#405060', region='sky')
        before = sk.target.copy(), sk.region.copy()
        sk.ellipsoids([dict(center=[200, 300], rx=50, ry=30, color='#d0a060'),
                       dict(center=[700, 400], rx=40, color='#60a0d0', opacity=0.5)], region='stones', detail=1.5)
        rid = sk.regions['stones']['id']
        self.assertEqual(sk.region[int(300 * sk.s), int(200 * sk.s)], rid)
        self.assertLess(abs(srgb(sk, 200, 300) - [0xd0, 0xa0, 0x60]).max(), 1.5)
        self.assertEqual(sk.rmin[int(300 * sk.s), int(200 * sk.s)], 1.5)
        # the half-opaque one is blended, not painted over, and does not claim the region
        mid = srgb(sk, 700, 400)
        self.assertTrue(np.all(mid > [0x40 - 2, 0x50 - 2, 0x60 - 2]) and mid[2] < 0xd0)
        self.assertEqual(sk.region[int(400 * sk.s), int(700 * sk.s)], sk.regions['sky']['id'])
        changed = np.any(sk.target != before[0], axis=2) | (sk.region != before[1])
        ys, xs = np.nonzero(changed)
        self.assertGreater(len(ys), 0)
        boxes = [(150, 250, 250, 350), (660, 360, 740, 440)]
        inside = np.zeros_like(changed)
        for x0, y0, x1, y1 in boxes:
            inside[int(y0 * sk.s) - 2:int(y1 * sk.s) + 3, int(x0 * sk.s) - 2:int(x1 * sk.s) + 3] = True
        self.assertFalse((changed & ~inside).any())

    def test_light_from_the_front_and_from_behind(self):
        sk = Sketch(400, 400)
        sk.background('#000000')
        item = dict(rx=80, color='#808080', shade='#202020', lit='#f0f0f0')
        sk.ellipsoids([dict(item, center=[250, 250], light=[-1, -1, 0.6]),
                       dict(item, center=[750, 250], light=[-1, 0, -0.6])])
        # lit from upper left, in front: the upper-left quarter is lighter than the lower right
        self.assertGreater(srgb(sk, 220, 220).mean(), srgb(sk, 290, 290).mean() + 40)
        # lit from behind on the left: the left rim shines, the middle stays dark
        self.assertGreater(srgb(sk, 680, 250).mean(), srgb(sk, 750, 250).mean() + 40)
        self.assertLess(srgb(sk, 750, 250).mean(), 0x80)

    def test_floor_and_bands(self):
        sk = Sketch(400, 400)
        sk.background('#000000')
        sk.ellipsoids([dict(center=[300, 300], rx=100, ry=60, color='#ffffff', floor=320)])
        self.assertGreater(srgb(sk, 300, 300).mean(), 250)
        self.assertLess(srgb(sk, 300, 340).mean(), 1)
        sk.ellipsoids([dict(center=[700, 300], rx=100, color='#808080', shade='#000000', lit='#ffffff', bands=2)])
        row = [srgb(sk, x, 300).mean() for x in range(612, 788, 4)]
        steps = np.abs(np.diff(row))
        self.assertGreater(steps.max(), 5 * np.median(steps))      # posterised: flat runs and a jump

    def test_named_union_and_direction(self):
        sk = Sketch(300, 300)
        sk.background('#202020')
        m = sk.ellipsoids([dict(center=[300, 300], rx=60, color='#ffffff'), dict(center=[700, 700], rx=60,
                           color='#ffffff')], region='beads', name='beads', direction=90)
        self.assertIs(sk.masks['beads'], m)
        iy, ix = int(300 * sk.s), int(300 * sk.s)
        self.assertAlmostEqual(float(sk.vy[iy, ix]), 1.0, places=5)
        self.assertGreater(m[iy, ix], 0.99)
        self.assertEqual(m[int(500 * sk.s), int(500 * sk.s)], 0)

    def test_drawing_moves_items_and_floors(self):
        items = [dict(center=[300, 300], rx=60, ry=40, color='#a08060', shade='#302010', lit='#fff0d0',
                      floor=320)]
        moved = Drawing()
        moved.add('pile', dict(op='ellipsoids', items=items, region='stones'))
        moved.move('pile', 120, -40)
        direct = Drawing()
        direct.add('pile', dict(op='ellipsoids', region='stones',
                                items=[dict(items[0], center=[420, 260], floor=280)]))
        a, b = moved.render(200, 160), direct.render(200, 160)
        self.assertTrue(np.array_equal(a.target, b.target) and np.array_equal(a.region, b.region))

    def test_json_session(self):
        st = Studio(240, 180, seed=2, log=lambda *a: None)
        run_ops(st, [dict(op='background', color='#30405a', region='sea', detail=4),
                     dict(op='ellipsoids', region='rocks', detail=2,
                          items=[dict(center=[500, 600], rx=120, ry=70, color='#6a6a70', shade='#202024',
                                      lit='#d0d0d4')]),
                     dict(op='paint')])
        self.assertGreater(st.cv.n_strokes, 100)
        self.assertIn('rocks', st.sk.regions)


if __name__ == '__main__':
    unittest.main()
