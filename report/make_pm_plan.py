"""Assignment 2 - project management plan (Gantt timeline + Scrum/Kanban board + task table) as one PDF.

    python report/make_pm_plan.py   -> Assignment_2/ClinReady_A2_Project_Management_Plan.pdf
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Assignment_2" / "Gaurav_Kulkarni_Assignment_2.1.pdf"
OWNER = "Gaurav Kulkarni"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
D = lambda m, d: dt.date(2026, m, d)  # noqa: E731

# CRISP-DM-style phases colour the work
PHASES = {"Planning": "#257de0", "Data": "#00b894", "Modeling & pipeline": "#6a4ce2",
          "Evaluation": "#f47230", "Reporting & delivery": "#f2a600"}
WEEKS = [(f"Week {i + 1}", D(10, 20) + dt.timedelta(days=7 * i)) for i in range(7)]

# (task, phase, start, end, reviewer, review_date, deliverable/milestone or "")
TASKS = [
    ("Form (solo) team on Canvas, select topic", "Planning", D(10, 20), D(10, 21), "Self review (scope & feasibility)", D(10, 22), ""),
    ("Identify dataset; verify ClinicalTrials.gov API", "Data", D(10, 21), D(10, 23), "Self-review (data access check)", D(10, 23), ""),
    ("Introduction draft (A1)", "Reporting & delivery", D(10, 22), D(10, 25), "Self writing review (checklist)", D(10, 26), "A1 due"),
    ("Project management plan (A2)", "Planning", D(10, 27), D(10, 31), "Self writing review (checklist)", D(11, 1), "A2 due"),
    ("Repo, environment, data collector script", "Data", D(10, 28), D(11, 2), "Self code review + smoke test", D(11, 2), ""),
    ("Data cleaning module; cleaned corpus", "Data", D(11, 3), D(11, 6), "Self code review + unit tests", D(11, 6), ""),
    ("Exploratory data analysis notebook", "Data", D(11, 5), D(11, 8), "Self review of figures/findings", D(11, 8), ""),
    ("Data Summary draft (A3)", "Reporting & delivery", D(11, 6), D(11, 8), "Self writing review (checklist)", D(11, 9), "A3 due"),
    ("Select ML methods and tools", "Modeling & pipeline", D(11, 10), D(11, 12), "Self review (method comparison)", D(11, 12), ""),
    ("Literature review draft (A4)", "Reporting & delivery", D(11, 11), D(11, 15), "Self writing review (checklist)", D(11, 16), "A4 due"),
    ("Agents: registry, ingestion, dedup, extraction", "Modeling & pipeline", D(11, 13), D(11, 19), "Self code review + pipeline tests", D(11, 19), ""),
    ("Agents: classic/context DQ, scoring, vectorize, RAG", "Modeling & pipeline", D(11, 17), D(11, 22), "Self code review + e2e tests", D(11, 22), ""),
    ("Weakly supervised dataset + baseline model", "Modeling & pipeline", D(11, 18), D(11, 21), "Self review (leakage checks)", D(11, 21), ""),
    ("Methodology draft (A5)", "Reporting & delivery", D(11, 19), D(11, 22), "Self writing review (checklist)", D(11, 23), "A5 due"),
    ("Streamlit UI: trace, quality & cost dashboards", "Modeling & pipeline", D(11, 22), D(11, 26), "Self UX review + UI tests", D(11, 27), ""),
    ("Fine-tune transformer; optimisation sweep", "Modeling & pipeline", D(11, 24), D(11, 28), "Self review of curves/metrics", D(11, 28), ""),
    ("Evaluation: readiness gate + RAG experiments", "Evaluation", D(11, 26), D(11, 29), "Self review of results", D(11, 30), ""),
    ("Results & Conclusion draft (A6)", "Reporting & delivery", D(11, 28), D(11, 29), "Self writing review (checklist)", D(11, 30), "A6 due"),
    ("Final report: revise sections, abstract", "Reporting & delivery", D(12, 1), D(12, 4), "Self review (page limit, APA)", D(12, 5), ""),
    ("GitHub clean-up, README, notebook PDFs", "Reporting & delivery", D(12, 1), D(12, 3), "Self review (fresh-clone run)", D(12, 4), ""),
    ("Presentation slides (>= 3 visualisations)", "Reporting & delivery", D(12, 2), D(12, 4), "Self rehearsal + timing", D(12, 5), ""),
    ("Record presentation (3-7 min) and upload", "Reporting & delivery", D(12, 6), D(12, 6), "Self review of recording", D(12, 6), ""),
    ("Submit report, repo URL, video URL", "Reporting & delivery", D(12, 7), D(12, 7), "-", D(12, 7), "Final due"),
]


def style():
    """Set the plot style used on every page."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": "#c2c2c2"})


def gantt(pdf):
    """Page 1: Gantt timeline with review steps and milestones."""
    fig, ax = plt.subplots(figsize=(11, 8.5))
    fig.subplots_adjust(left=0.33, right=0.97, top=0.88, bottom=0.08)
    n = len(TASKS)
    for i, (name, phase, s, e, rev, rd, ms) in enumerate(TASKS):
        y = n - 1 - i
        ax.barh(y, (e - s).days + 1, left=mdates.date2num(s), height=0.55, color=PHASES[phase], edgecolor="white", lw=1)
        ax.barh(y, 1, left=mdates.date2num(rd) + (0.0 if rd > e else 0.0), height=0.55, color="white",
                edgecolor=PHASES[phase], hatch="////", lw=1)
        if ms:
            ax.plot(mdates.date2num(rd) + 1.15, y, marker="D", color=INK, ms=5)
            ax.text(mdates.date2num(rd) + 1.6, y, ms, va="center", fontsize=6.5, color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([t[0] for t in TASKS][::-1], fontsize=7.5)
    for i, (w, start) in enumerate(WEEKS):
        x0 = mdates.date2num(start)
        if i % 2 == 0:
            ax.axvspan(x0, x0 + 7, color="#f6f8fb", zorder=0)
        ax.text(x0 + 3.5, n - 0.2, w, ha="center", va="bottom", fontsize=8, color=INK2, weight="bold")
    ax.set_xlim(mdates.date2num(D(10, 20)), mdates.date2num(D(12, 12)))
    ax.set_ylim(-0.7, n + 0.6)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.TU))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = [Patch(color=c, label=p) for p, c in PHASES.items()]
    handles += [Patch(facecolor="white", edgecolor=INK2, hatch="////", label="Code / writing review (1 day)"),
                plt.Line2D([], [], marker="D", color=INK, lw=0, label="Deadline / milestone")]
    ax.legend(handles=handles, loc="lower left", fontsize=7, ncol=4, frameon=False, bbox_to_anchor=(-0.45, -0.1))
    fig.suptitle("ClinReady - AAI-590 Capstone Project Plan (Gantt timeline)", x=0.04, ha="left", fontsize=14, weight="bold")
    fig.text(0.04, 0.925, f"Solo project · Owner of every task: {OWNER} · Course: Oct 20 - Dec 7, 2026 · "
                          "Method: Waterfall/Gantt timeline for milestones + weekly Scrum sprints on a Kanban board",
             fontsize=8.5, color=INK2)
    pdf.savefig(fig)
    plt.close(fig)


def board(pdf):
    """Kanban snapshot at plan submission (end of Week 2), styled after the provided Scrum template."""
    cols = {"Backlog": [], "To Do": [], "In Progress": [], "In Review": [], "Done": []}
    snapshot = D(10, 31)
    for name, phase, s, e, rev, rd, ms in TASKS:
        if e < snapshot and rd < snapshot:
            cols["Done"].append((name, phase, s, rd, rev))
        elif e <= snapshot <= rd:          # work finished, review pending
            cols["In Review"].append((name, phase, s, rd, rev))
        elif s <= snapshot < e:
            cols["In Progress"].append((name, phase, s, rd, rev))
        elif s <= snapshot + dt.timedelta(days=9):
            cols["To Do"].append((name, phase, s, rd, rev))
        else:
            cols["Backlog"].append((name, phase, s, rd, rev))
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.02, 0.02, 0.96, 0.86])
    ax.set_xlim(0, 5); ax.set_ylim(0, 10); ax.axis("off")
    fig.suptitle("ClinReady - Scrum / Kanban board (snapshot at plan submission, Oct 31, 2026)", x=0.03, ha="left",
                 fontsize=14, weight="bold")
    legend_items = " · ".join(f"■ {p}" for p in PHASES)
    fig.text(0.03, 0.915, f"Team member: {OWNER} (solo) · card colour = project phase · weekly sprint = one course module",
             fontsize=8.5, color=INK2)
    for i, (col, cards) in enumerate(cols.items()):
        ax.add_patch(FancyBboxPatch((i + 0.03, 0.05), 0.94, 9.6, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="#f2f2f2" if i % 2 == 0 else "#ffffff", ec="#9aa4b2", lw=1))
        ax.text(i + 0.5, 9.85, col, ha="center", va="center", fontsize=11)
        ax.plot([i + 0.03, i + 0.97], [9.6, 9.6], color="#9aa4b2", lw=1)
        max_cards = 9
        for j, (name, phase, s, rd, rev) in enumerate(cards[:max_cards]):
            y = 9.4 - j * 0.93
            ax.add_patch(FancyBboxPatch((i + 0.08, y - 0.83), 0.84, 0.8, boxstyle="round,pad=0,rounding_size=0.02",
                                        fc="white", ec="#666666", lw=.6))
            ax.add_patch(FancyBboxPatch((i + 0.08, y - 0.06), 0.84, 0.06, boxstyle="square,pad=0", fc=PHASES[phase], ec="none"))
            title = name if len(name) <= 34 else name[:33] + "…"
            ax.text(i + 0.12, y - 0.17, title, fontsize=6.2, weight="bold", va="top")
            ax.text(i + 0.12, y - 0.36, f"Start: {s:%b %d}   Review: {rd:%b %d}", fontsize=5.8, va="top", color=INK2)
            ax.text(i + 0.12, y - 0.52, f"Owner: {OWNER}", fontsize=5.8, va="top", color=INK2)
            ax.text(i + 0.12, y - 0.68, f"Reviewer: {rev[:36]}", fontsize=5.8, va="top", color=INK2)
        if len(cards) > max_cards:
            ax.text(i + 0.5, 0.35, f"+ {len(cards) - max_cards} more cards (see task table)", ha="center", fontsize=7, color=INK2)
    handles = [Patch(color=c, label=p) for p, c in PHASES.items()]
    fig.legend(handles=handles, loc="upper right", ncol=5, fontsize=7, frameon=True, bbox_to_anchor=(0.98, 0.955))
    pdf.savefig(fig)
    plt.close(fig)


def table(pdf):
    """Page 3: task table with owner, dates, reviewer and milestones."""
    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.84]); ax.axis("off")
    fig.suptitle("ClinReady - Task assignments, dates and reviews", x=0.03, ha="left", fontsize=14, weight="bold")
    fig.text(0.03, 0.905, "Every task is owned by the single team member and has a dedicated review step before its due "
                          "date.\nCode: self code review + automated tests.  Writing: self review against the assignment "
                          "checklist before submission.", fontsize=8.5, color=INK2)
    rows = [[f"{i + 1}", t[0], t[1], OWNER, f"{t[2]:%b %d}", f"{t[3]:%b %d}", t[4], f"{t[5]:%b %d}", t[6]]
            for i, t in enumerate(TASKS)]
    header = ["#", "Task", "Phase", "Assigned to", "Start", "End", "Reviewer / review type", "Review", "Milestone"]
    tb = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="left",
                  colWidths=[.03, .30, .13, .11, .05, .05, .22, .05, .07])
    tb.auto_set_font_size(False); tb.set_fontsize(6.8); tb.scale(1, 1.32)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if r == 0:
            cell.set_facecolor("#eef3fb"); cell.set_text_props(weight="bold")
        elif c == 2:
            cell.set_facecolor(PHASES[rows[r - 1][2]] + "33")
    pdf.savefig(fig)
    plt.close(fig)


def main() -> int:
    """Write the three-page project management plan PDF."""
    style()
    OUT.parent.mkdir(exist_ok=True)
    with PdfPages(OUT) as pdf:
        gantt(pdf)
        board(pdf)
        table(pdf)
        info = pdf.infodict()
        info["Title"] = "ClinReady - Project Management Plan"
        info["Author"] = OWNER
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
