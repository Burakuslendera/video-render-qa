import numpy as np

from render_qa.common import bt709_tv_yuv, ciede2000, de2000_rgb, hex_rgb, rgb_hex, srgb_to_lab

# Subset of the Sharma, Wu, Dalal (2005) CIEDE2000 test data: L1 a1 b1 L2 a2 b2 dE
SHARMA = [
    (50.0000, 2.6772, -79.7751, 50.0000, 0.0000, -82.7485, 2.0425),
    (50.0000, 3.1571, -77.2803, 50.0000, 0.0000, -82.7485, 2.8615),
    (50.0000, 2.8361, -74.0200, 50.0000, 0.0000, -82.7485, 3.4412),
    (50.0000, -1.3802, -84.2814, 50.0000, 0.0000, -82.7485, 1.0000),
    (50.0000, 0.0000, 0.0000, 50.0000, -1.0000, 2.0000, 2.3669),
    (50.0000, 2.4900, -0.0010, 50.0000, -2.4900, 0.0011, 7.2195),
    (50.0000, 2.5000, 0.0000, 73.0000, 25.0000, -18.0000, 27.1492),
    (50.0000, 2.5000, 0.0000, 56.0000, -27.0000, -3.0000, 31.9030),
    (60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644),
    (63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630),
    (35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8645),
    (22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373),
    (2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082),
]


def test_ciede2000_matches_sharma_reference():
    a = np.array(SHARMA)
    d = ciede2000(a[:, 0:3], a[:, 3:6])
    assert np.abs(d - a[:, 6]).max() < 1e-3


def test_ciede2000_is_symmetric_and_zero_on_identity():
    a = np.array(SHARMA)
    assert np.allclose(ciede2000(a[:, 0:3], a[:, 3:6]), ciede2000(a[:, 3:6], a[:, 0:3]), atol=1e-9)
    assert np.allclose(ciede2000(a[:, 0:3], a[:, 0:3]), 0)


def test_srgb_to_lab_reference_points():
    assert np.allclose(srgb_to_lab([255, 255, 255]), [100, 0, 0], atol=1e-2)
    assert np.allclose(srgb_to_lab([0, 0, 0]), [0, 0, 0], atol=1e-6)


def test_hex_roundtrip():
    assert hex_rgb("#1E5AC8") == (0x1E, 0x5A, 0xC8)
    assert rgb_hex((30, 90, 200)) == "#1E5AC8"


def test_light_colors_need_channel_check():
    # a 2-unit channel shift on a light color stays below dE00 1.0 (why color-check also checks channels)
    assert float(de2000_rgb((0xF0, 0xF0, 0xF0), (0xF2, 0xF2, 0xF2))) < 1.0


def test_bt709_limited_range_extremes():
    assert np.allclose(bt709_tv_yuv((255, 255, 255)), (235, 128, 128))
    assert np.allclose(bt709_tv_yuv((0, 0, 0)), (16, 128, 128))
