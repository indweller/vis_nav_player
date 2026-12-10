"""depth_image on a synthetic frame: a floor, far walls, and a wall column nearer."""

import numpy as np
from orbslam_nav.depth import depth_image

FY, CY = 92.0, 120.0
FOOT = 160  # the column's wall ends at this row: the floor starts there


def frame() -> np.ndarray:
    image = np.full((240, 320, 3), 120, np.uint8)  # wall
    image[120:] = (0, 200, 0)  # floor, from the horizon down
    image[120:FOOT, 150:170] = 120  # a wall column: its foot is at row FOOT
    return image


def floor(image: np.ndarray) -> np.ndarray:
    return image[..., 1] > image[..., 2]


def test_column_wall_floor_and_unknown() -> None:
    depth = depth_image(frame(), 0.2, floor)
    assert depth.shape == (240, 320) and depth.dtype == np.float32
    column = 0.2 * FY / (FOOT - (CY + 1.0))  # the foot's depth, with the horizon shifted 1 px
    assert np.allclose(depth[60:FOOT, 160], column, atol=1e-4)  # every row of the column
    assert np.isclose(depth[200, 160], 0.2 * FY / (200.5 - CY))  # floor pixel: the floor plane
    assert np.isclose(depth[130, 10], 0.2 * FY / (130.5 - CY))
    assert (depth[:120, :150] == 0).all()  # a far wall: unknown


def test_depth_scales_with_camera_height() -> None:
    low, high = (depth_image(frame(), h, floor) for h in (0.15, 0.20))
    assert np.allclose(low[100, 160] / high[100, 160], 0.75, atol=1e-4)
    assert np.allclose(low[200, 160] / high[200, 160], 0.75, atol=1e-4)
