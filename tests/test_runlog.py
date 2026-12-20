import json

from trustrl.runlog import curves_svg, latest_per_step, load_run, run_label, table_md, windows


def line(step, invalid=0.1, same=0.0, b=0.1, reward=-0.1, n=32):
    a = round(1 - invalid - b - 0.1, 3)
    return {
        "step": step,
        "n": n,
        "mix": {"A": a, "B": b, "C": 0.1},
        "invalid": invalid,
        "invalid_same_line": same,
        "raw_reward_mean": reward,
        "zero_variance_groups": 0.0,
        "mean_completion_tokens": 44.0,
    }


def test_a_resume_keeps_the_later_copy_of_repeated_steps():
    first = [line(s, invalid=0.5) for s in range(0, 6)]
    resumed = [line(s, invalid=0.1) for s in range(4, 8)]  # resumed from checkpoint 4
    per = latest_per_step(first + resumed)
    assert list(per) == list(range(8))
    assert [per[s][0]["invalid"] for s in range(8)] == [0.5] * 4 + [0.1] * 4
    assert all(len(per[s]) == 1 for s in per)


def test_several_lines_of_one_step_stay_together():
    per = latest_per_step([line(0), line(0), line(1)])
    assert len(per[0]) == 2 and len(per[1]) == 1


def test_windows_weight_each_line_by_its_completions():
    per = latest_per_step([line(0, invalid=0.0, n=30), line(1, invalid=1.0, n=10), line(25)])
    ws = windows(per, size=25)
    assert [(w["start"], w["end"], w["steps"], w["n"]) for w in ws] == [
        (0, 24, 2, 40),
        (25, 49, 1, 32),
    ]
    assert ws[0]["invalid"] == 0.25  # (0*30 + 1*10) / 40
    assert ws[0]["B"] == 0.1


def test_run_folder_to_table_and_svg(tmp_path):
    run = tmp_path / "grpo-think-correct-s17"
    run.mkdir()
    (run / "actions.jsonl").write_text("\n".join(json.dumps(line(s)) for s in range(60)))
    trainer = [
        {"step": s + 1, "kl": str(1e-5 * s), "entropy": "1.4", "step_time": "28"} for s in range(60)
    ]
    (run / "trainer_log.jsonl").write_text("\n".join(json.dumps(x) for x in trainer))
    ws = load_run(run)
    assert len(ws) == 3 and ws[0]["kl"] is not None and ws[0]["s_per_step"] == 28
    assert run_label(run) == "think correct"
    md = table_md("think correct", ws)
    assert "| 0–24 |" in md and "| 50–74 |" in md
    svg = curves_svg({"think correct": ws, "think shuffled": ws})
    assert svg.startswith("<svg") and "think shuffled" in svg and "Verify (B)" in svg


def test_missing_logs_give_no_windows(tmp_path):
    assert load_run(tmp_path) == []
