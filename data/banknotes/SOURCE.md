# Source and limits of the starter dataset

The source photos are from [Soroushcro/banknote-detector](https://github.com/Soroushcro/banknote-detector), credited to Soroush Ebrahimi. Its repository declares the MIT License; a copy is in [SOURCE_LICENSE.txt](SOURCE_LICENSE.txt). The `scripts/prepare_public_dataset.py` script downloads these files and makes generated multi-note scenes. The source photos are not annotated for object detection; the bounding boxes in this project are generated from the placed image geometry.

The source contains 108 images across 9 denominations: 500, 1,000, 2,000, 5,000, 10,000, 20,000, 50,000, 100,000 and 500,000 rials. Only the 20 clean, near-cropped images in its `train` folder are used as note cutouts. The 88 `test` images have real backgrounds and are downloaded as references but are **not** assigned automatic bounding boxes. They need manual annotation before use in object detection.

The clean images are a small sample of older note designs. Validation scenes use a disjoint set of clean source photos, but all scenes are synthetic. Reported metrics on this dataset should not be treated as real-world banknote performance. Collect and label real photos from a camera, with multiple notes, backgrounds, lighting, folds and new designs, for deployment.
