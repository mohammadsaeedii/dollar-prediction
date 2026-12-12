import unittest

import cv2
import numpy as np

from banknote_yolo.recognition import _edge_outline
from banknote_yolo.reference import ROOT, polygon_overlap, select_matches
from banknote_yolo.web import DEFAULT_WEIGHTS, Detector


def place_note(frame, filename, corners):
    image = cv2.imread(str(ROOT / 'data/banknotes/source/train' / filename))
    height, width = image.shape[:2]
    source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(source, np.float32(corners))
    cv2.warpPerspective(image, matrix, frame.shape[1::-1], dst=frame,
                        borderMode=cv2.BORDER_TRANSPARENT)


class RecognitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.detector = Detector(DEFAULT_WEIGHTS)

    def predict(self, frame):
        ok, jpeg = cv2.imencode('.jpg', frame)
        self.assertTrue(ok)
        return self.detector.predict(jpeg.tobytes())

    def test_counts_separate_copies_and_tracks_the_paper_edges(self):
        frame = np.full((620, 880, 3), 65, np.uint8)
        notes = [
            ('20000_2.jpg', 'rial_20000', [[23, 118], [370, 35], [413, 200], [55, 281]]),
            ('20000_2.jpg', 'rial_20000', [[478, 80], [841, 132], [817, 289], [461, 248]]),
            ('100000_1.jpg', 'rial_100000', [[214, 352], [607, 316], [642, 518], [268, 547]]),
        ]
        for filename, _, quad in notes:
            place_note(frame, filename, quad)
        result = self.predict(frame)
        self.assertEqual(result['counts'], {'rial_20000': 2, 'rial_100000': 1})
        self.assertEqual(result['total_toman'], 14000)
        for _, name, quad in notes:
            overlaps = [polygon_overlap(d['polygon'], quad) for d in result['detections']
                        if d['class_name'] == name]
            self.assertGreater(max(overlaps), .94)

    def test_projected_outline_clips_at_viewport(self):
        frame = np.full((360, 640, 3), 100, np.uint8)
        place_note(frame, '50000_2.jpg', [[-115, 75], [419, 25], [435, 276], [-80, 314]])
        result = self.predict(frame)
        self.assertEqual(result['counts'], {'rial_50000': 1})
        polygon = np.array(result['detections'][0]['polygon'])
        self.assertTrue((polygon >= 0).all() and (polygon <= [640, 360]).all())
        self.assertEqual(polygon[:, 0].min(), 0)

    def test_plain_rectangle_has_no_value(self):
        frame = np.full((340, 480, 3), 40, np.uint8)
        cv2.rectangle(frame, (40, 55), (430, 260), (200, 200, 200), -1)
        result = self.predict(frame)
        self.assertEqual(result['detections'], [])
        self.assertEqual(result['total_toman'], 0)

    def test_similar_designs_need_an_independent_vote_at_the_note(self):
        quad = [[20, 20], [220, 20], [220, 110], [20, 110]]
        first = {'polygon': quad, 'xyxy': [20, 20, 220, 110], 'class_name': 'rial_2000'}
        second = dict(first, class_name='rial_20000')
        candidates = [(30, first), (29, second)]
        self.assertEqual(select_matches(candidates, []), [])
        elsewhere = dict(second, xyxy=[250, 150, 450, 240])
        self.assertEqual(select_matches(candidates, [elsewhere]), [])
        self.assertEqual(select_matches(candidates, [first, second]), [])
        self.assertEqual(select_matches(candidates, [second]), [second])

    def test_contour_refines_a_model_box(self):
        frame = np.full((340, 480, 3), 40, np.uint8)
        quad = [[42, 133], [374, 45], [427, 199], [86, 289]]
        cv2.fillConvexPoly(frame, np.int32(quad), (195, 190, 180))
        item = {'xyxy': [35, 39, 433, 296]}
        _edge_outline(frame, item)
        self.assertGreater(polygon_overlap(item['polygon'], quad), .96)


if __name__ == '__main__':
    unittest.main()
