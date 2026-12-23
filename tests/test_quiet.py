from neuroindex.evaluation.quiet import problems


def test_quiet_machine_passes_and_busy_one_does_not():
    assert problems(5.0, 8.0) == []
    assert len(problems(40.0, 0.8)) == 2
