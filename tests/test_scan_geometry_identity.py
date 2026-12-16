from orca_parser.modules.surface_scan import _associate_structure_frames


def test_missing_or_reordered_frames_do_not_shift_scan_geometry():
    steps = [{"step": i} for i in (1, 2, 3)]
    frames = [
        {"frame": 1, "step": 3, "atom_count": 1, "atoms": [{}]},
        {"frame": 2, "step": 1, "atom_count": 1, "atoms": [{}]},
    ]
    _associate_structure_frames(steps, frames, [1, 2, 3])
    assert steps[0]["structure_frame"] == 2
    assert "structure_frame" not in steps[1]
    assert steps[2]["structure_frame"] == 1


def test_ambiguous_or_incomplete_frames_and_unprinted_steps_stay_unmapped():
    steps = [{"step": i} for i in (1, 2, 3, 4)]
    frames = [
        {"frame": 1, "step": 1, "atom_count": 1, "atoms": [{}]},
        {"frame": 2, "step": 1, "atom_count": 1, "atoms": [{}]},
        {"frame": 3, "step": 2, "atom_count": 2, "atoms": [{}]},
        {"frame": 4, "step": 3, "atom_count": 1, "atoms": [{}]},
        {"frame": 5, "step": 4, "atom_count": 1, "atoms": [{}]},
    ]
    _associate_structure_frames(steps, frames, [1, 2, 4, 4])
    assert all("structure_frame" not in row for row in steps)
