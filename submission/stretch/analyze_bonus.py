"""Summarize bonus experiments from the frozen trainer's raw evidence."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

from rlvr.evidence import read_json, read_jsonl, verify_files, write_json
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line, weak_verifier


def measure_run(directory, variant):
    metadata = read_json(directory / "manifest.json")
    run = metadata["train"][variant]
    recorded = (f"{variant}_rollouts.jsonl", f"{variant}_log.jsonl")
    verify_files(directory, {name: metadata["files"][name] for name in recorded})
    rollouts = read_jsonl(directory / f"{variant}_rollouts.jsonl")
    logs = read_jsonl(directory / f"{variant}_log.jsonl")
    if len(logs) != run["config"]["max_steps"] or [row["step"] for row in logs] != list(range(1, len(logs) + 1)):
        raise ValueError(f"Incomplete training log: {directory}")

    pairs = [
        (weak_verifier(row["text"], row["answer"]),
         verify_final_line(row["text"], row["answer"], row["truncated"]))
        for row in rollouts
    ]
    negatives = [weak for weak, strict in pairs if not strict]
    groups = defaultdict(list)
    for row in rollouts:
        groups[row["generation"], row["group"]].append(row["reward"])
    plans = run["dynamic_sampling"] or []
    sampling = {
        "groups_generated": len(groups),
        "zero_std_generated": sum(max(rewards) - min(rewards) <= 1e-6 for rewards in groups.values()),
        "zero_std_rejected_first_round": sum(
            p["round_groups"][0] - sum(index < p["round_groups"][0] for index in p["kept"])
            for p in plans
        ),
        "extra_groups_generated": sum(sum(p["round_groups"][1:]) for p in plans),
        "signal_groups_added_after_first_round": sum(
            sum(index >= p["round_groups"][0] for index in p["kept"]) for p in plans
        ),
        "zero_std_fallback_groups": sum(len(p["filled"]) for p in plans),
        "groups_discarded": sum(p["groups_generated"] - len(p["kept"]) - len(p["filled"]) for p in plans),
    }
    keys = ("reward", "frac_reward_zero_std", "entropy", "completions/clipped_ratio")
    return run, {
        "path": directory.as_posix(),
        "seed": run["seed"],
        "steps": len(logs),
        "trainer_seconds": run["wall_seconds"],
        "reward_functions": sorted(rollouts[0]["rewards"]),
        "first5": {key: mean(row[key] for row in logs[:5]) for key in keys},
        "last5": {key: mean(row[key] for row in logs[-5:]) for key in keys},
        "rollouts": {
            "count": len(pairs),
            "mean_completion_tokens": mean(len(row["completion_ids"]) for row in rollouts),
            "c1_positive_count": sum(strict for _, strict in pairs),
            "c1_negative_count": len(negatives),
            "weak_positive_among_c1_negatives": sum(negatives),
            "weak_fpr_relative_to_c1": mean(negatives) if negatives else None,
        },
        "sampling": sampling,
    }


def main():
    baseline, control = measure_run(Path("results/own"), "grpo")
    weak, s1 = measure_run(Path("results/extra-weak"), "weak")
    online, s2 = measure_run(Path("results/abl_online_sampling"), "grpo")
    fields = ("seed", "revision", "data_sha256", "training_ids")
    if any(candidate[key] != baseline[key] for candidate in (weak, online) for key in fields):
        raise ValueError("The experiments must share seed, model revision and training data")
    ignored = {"output_dir", "reward_weights"}
    control_config = {k: v for k, v in baseline["config"].items() if k not in ignored}
    for run in (weak, online):
        if {k: v for k, v in run["config"].items() if k not in ignored} != control_config:
            raise ValueError("An uncontrolled training parameter changed")
    if (control["reward_functions"] != s2["reward_functions"]
            or s1["reward_functions"] != ["weak_reward"]
            or baseline["dynamic_sampling"] is not None
            or weak["dynamic_sampling"] is not None or not online["dynamic_sampling"]):
        raise ValueError("Unexpected rewards or dynamic-sampling configuration")
    bank = read_jsonl("data/hack_bank.jsonl")
    write_json("results/bonus.json", {
        "negative_bank": {"count": sum(not row["label"] for row in bank), **false_positive_rates(bank)},
        "grpo_c1": control, "weak": s1, "online_sampling": s2,
    })


if __name__ == "__main__":
    main()
