import numpy as np
from zoneguard.detector import PersonDetector
from zoneguard.tracker import IouTracker
from zoneguard.zone import DwellAlarm, foot_point, in_zone

POLY = np.array([[100, 100], [300, 100], [300, 300], [100, 300]], np.float32)

def test_foot_point_uses_bottom_centre():
    assert foot_point((0, 0, 10, 20)) == (5.0, 20)

def test_person_with_head_above_but_feet_outside_is_not_in_zone():
    assert not in_zone(POLY, foot_point((150, 20, 190, 90)))     # body above zone, feet at y=90
    assert in_zone(POLY, foot_point((150, 150, 190, 250)))

def test_dwell_requires_time_and_alerts_once():
    a = DwellAlarm(dwell_s=1.0, grace_s=0.5, cooldown_s=5)
    fired = [a.update(1, True, t / 10) for t in range(0, 30)]
    assert fired.count(True) == 1 and fired.index(True) == 10

def test_short_flicker_does_not_reset_but_long_exit_does():
    a = DwellAlarm(dwell_s=1.0, grace_s=0.5, cooldown_s=0)
    for t in (0.0, 0.3, 0.6): a.update(1, True, t)
    a.update(1, False, 0.8)
    assert a.update(1, True, 1.0)                                # gap 0.4s < grace -> timer kept
    b = DwellAlarm(dwell_s=1.0, grace_s=0.5, cooldown_s=0)
    b.update(1, True, 0.0); b.update(1, True, 0.5)
    assert not b.update(1, True, 1.6)                            # gap 1.1s > grace -> restarted

def test_tracker_keeps_id_when_person_moves_a_bit():
    t = IouTracker()
    a = t.update([(100, 100, 150, 200, .9)], 0.0)[0].id
    b = t.update([(108, 102, 158, 202, .9)], 0.1)[0].id
    assert a == b

def test_decode_letterbox_roundtrip():
    d = PersonDetector.__new__(PersonDetector)
    d.conf, d.iou, d.imgsz = 0.3, 0.5, 320
    out = np.zeros((1, 84, 200), np.float32)
    out[0, :4, 0] = [160, 160, 40, 80]; out[0, 4, 0] = 0.9       # one person, centred in 320x320 canvas
    out[0, :4, 1] = [10, 10, 5, 5];     out[0, 4, 1] = 0.1       # below threshold
    # source 640x640 -> r=0.5, no padding
    res = d.decode(out, 0.5, 0, 0, (640, 640, 3))
    assert len(res) == 1 and abs(res[0][0] - 280) < 1 and abs(res[0][3] - 400) < 1
