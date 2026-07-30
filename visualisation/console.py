"""Colorama-styled console helpers for train / play episodes."""

from __future__ import annotations

from colorama import Fore, Style, init

from environment.custom_env import INTERVENTIONS

init(autoreset=True)

INTERVENTION_PURPOSE = {
    0: "Learn baseline skills and readiness before investing further",
    1: "Raise technical skill toward employability",
    2: "Build soft skills for workplace / customer fit",
    3: "Improve job-interview performance odds",
    4: "Attempt job placement using current profile + market demand",
    5: "Support launching an independent business",
    6: "Onboard into marketplace entrepreneurship path",
    7: "Skip this week (save budget / wait)",
}


def episode_title(kind: str, name: str, detail: str = "") -> None:
    """Print a coloured banner for the start of a train or play episode."""
    label = kind.upper()
    accent = Fore.CYAN if kind.lower() == "play" else Fore.GREEN
    bar = accent + Style.BRIGHT + "━" * 64 + Style.RESET_ALL
    print()
    print(bar)
    print(f"{accent}{Style.BRIGHT}  {label}: {name}{Style.RESET_ALL}")
    if detail:
        print(f"{Fore.WHITE}  {detail}{Style.RESET_ALL}")
    print(bar)
    print()


def section(title: str) -> None:
    print(f"{Fore.YELLOW}{Style.BRIGHT}▸ {title}{Style.RESET_ALL}")


def metric_line(label: str, value: str, colour: str = Fore.WHITE) -> None:
    print(f"  {Fore.LIGHTBLACK_EX}{label:<16}{Style.RESET_ALL}{colour}{value}")


def train_progress(
    algorithm: str,
    timesteps: int,
    total: int,
    episode_reward: float | None = None,
    extras: dict[str, float] | None = None,
) -> None:
    """ training progress line (replaces SB3 table dumps)."""
    pct = 100.0 * timesteps / max(total, 1)
    parts = [
        f"{Fore.GREEN}{Style.BRIGHT}{algorithm.upper()}{Style.RESET_ALL}",
        f"step {timesteps:,}/{total:,} ({pct:5.1f}%)",
    ]
    if episode_reward is not None:
        colour = Fore.CYAN if episode_reward >= 0 else Fore.RED
        parts.append(f"ep_reward {colour}{episode_reward:+.2f}{Style.RESET_ALL}")
    if extras:
        for key, value in extras.items():
            if isinstance(value, float) and value.is_integer():
                parts.append(f"{key}={int(value)}")
            elif isinstance(value, float):
                parts.append(f"{key}={value:.3f}")
            else:
                parts.append(f"{key}={value}")
    print("  · ".join(parts))


def format_decision(
    candidate_id: int,
    intervention_id: int,
    candidate: dict[str, float],
    reward: float,
    info: dict[str, float],
    total_reward: float,
    rationale: str | None = None,
    alternatives: list[tuple[str, float]] | None = None,
) -> None:
    """Print a readable decision narrative for one play / demo step."""
    intervention = INTERVENTIONS[intervention_id]
    purpose = INTERVENTION_PURPOSE[intervention_id]
    reward_colour = Fore.GREEN if reward >= 0 else Fore.RED

    print(f"{Fore.MAGENTA}{Style.BRIGHT}── Decision ──{Style.RESET_ALL}")
    metric_line("Week", f"{info['week']:.0f}")
    metric_line(
        "Who",
        f"Candidate {candidate_id + 1}",
        Fore.CYAN + Style.BRIGHT,
    )
    metric_line(
        "What",
        intervention.replace("_", " "),
        Fore.YELLOW + Style.BRIGHT,
    )
    metric_line("Why", purpose)
    if rationale:
        metric_line("Signals", rationale, Fore.WHITE)

    print(f"  {Fore.LIGHTBLACK_EX}Profile snapshot{Style.RESET_ALL}")
    print(
        f"    skill={candidate['technical_skill'] * 100:.0f}%  "
        f"soft={candidate['soft_skill'] * 100:.0f}%  "
        f"job-interview={candidate['interview_readiness'] * 100:.0f}%  "
        f"motivation={candidate['motivation'] * 100:.0f}%  "
        f"dropout={candidate['dropout_risk'] * 100:.0f}%"
    )

    if alternatives:
        print(f"  {Fore.LIGHTBLACK_EX}Near alternatives{Style.RESET_ALL}")
        for label, score in alternatives[:3]:
            print(f"    · {label}  ({score:.3f})")

    metric_line("Step reward", f"{reward:+.2f}", reward_colour + Style.BRIGHT)
    invalid = info.get("invalid_reason")
    if invalid:
        metric_line("Invalid", str(invalid), Fore.RED)
    metric_line("Total reward", f"{total_reward:+.2f}")
    metric_line(
        "Programme",
        (
            f"budget={info['budget']:.1f}  "
            f"employed={info['employed']:.0f}  "
            f"businesses={info['businesses']:.0f}  "
            f"dropouts={info['dropouts']:.0f}"
        ),
    )
    print()


def decision_rationale(
    intervention_id: int,
    candidate: dict[str, float],
    market_mean: float,
) -> str:
    """Heuristic explanation of why this intervention fits the candidate."""
    assessed = candidate["assessment_completed"] >= 1.0
    if intervention_id == 0:
        return "first assessment pending" if not assessed else "already assessed (wasteful)"
    if intervention_id == 1:
        return (
            f"tech skill low ({candidate['technical_skill'] * 100:.0f}%), "
            f"motivation {candidate['motivation'] * 100:.0f}%"
        )
    if intervention_id == 2:
        return f"soft skill {candidate['soft_skill'] * 100:.0f}% to lift"
    if intervention_id == 3:
        readiness = candidate["interview_readiness"]
        if readiness >= 0.95:
            return "job-interview prep already maxed — switch to job matching"
        return (
            f"job-interview prep readiness "
            f"{readiness * 100:.0f}%"
        )
    if intervention_id == 4:
        if candidate.get("employment_status", 0.0) >= 1.0:
            return "already employed — invalid job matching"
        if candidate.get("business_status", 0.0) >= 1.0:
            return "already running a business — invalid job matching"
        fails = candidate.get("failed_job_attempts", 0.0)
        if fails >= 2.0:
            return (
                f"too many failed hires ({fails:.0f}) — "
                "upskill before retrying"
            )
        readiness = (
            0.25 * candidate["technical_skill"]
            + 0.20 * candidate["soft_skill"]
            + 0.20 * candidate["interview_readiness"]
            + 0.15 * candidate["experience"]
            + 0.10 * candidate["motivation"]
            + 0.10 * market_mean
        )
        if not assessed:
            readiness -= 0.15
        note = f", prior fails {fails:.0f}" if fails else ""
        return (
            f"hire odds ~{max(0.0, readiness) * 100:.0f}% "
            f"(market {market_mean * 100:.0f}%, "
            f"assessed={'yes' if assessed else 'no'}{note})"
        )
    if intervention_id == 5:
        if candidate.get("business_status", 0.0) >= 1.0:
            return "already has a business — invalid repeat"
        if candidate.get("employment_status", 0.0) >= 1.0:
            return "already employed — invalid entrepreneurship"
        fails = candidate.get("failed_biz_attempts", 0.0)
        note = f", prior fails {fails:.0f}" if fails else ""
        return (
            f"entrepreneur interest {candidate['entrepreneurial_interest'] * 100:.0f}%, "
            f"motivation {candidate['motivation'] * 100:.0f}%{note}"
        )
    if intervention_id == 6:
        if candidate.get("business_status", 0.0) >= 1.0:
            return "already has a business — invalid repeat"
        fails = candidate.get("failed_biz_attempts", 0.0)
        note = f", prior fails {fails:.0f}" if fails else ""
        return (
            f"skills + interest path "
            f"(tech {candidate['technical_skill'] * 100:.0f}%, "
            f"interest {candidate['entrepreneurial_interest'] * 100:.0f}%{note})"
        )
    risk = candidate["dropout_risk"]
    if risk > 0.65:
        return f"high dropout risk ({risk * 100:.0f}%) — idle is costly"
    return f"low urgency (dropout risk {risk * 100:.0f}%)"
