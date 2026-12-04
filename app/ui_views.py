"""Page sections for the DuCO-Agent app. Every amount shown is an engine value from the state,
formatted with Indian digit grouping; nothing here computes money."""

import re
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from ui_runner import rupees_to_paise

from duco.cob.money import format_inr
from duco.config import REPO_ROOT
from duco.graph.trace import verify_chain
from duco.outputs import palette
from duco.outputs.sankey import (
    chosen_strategy,
    plan_label,
    sankey_figure,
    you_pay_figure,
)
from duco.schemas import AgentState, Intent, OutputArtifact, TraceEvent, TraceEventType

US_PREFIX = "US comparator"

BADGES = {
    TraceEventType.DECISION: "blue",
    TraceEventType.RETRY: "orange",
    TraceEventType.INTERRUPT: "violet",
    TraceEventType.RESUME: "green",
    TraceEventType.ERROR: "red",
    TraceEventType.TOOL_CALL: "gray",
    TraceEventType.NODE_EXIT: "gray",
    TraceEventType.NODE_ENTER: "gray",
}
LANGUAGE_NAMES = {"en": "English", "hi": "Hindi (हिन्दी)"}


def md_escape(text: str) -> str:
    return re.sub(r"([\\`*_{}\[\]<>#|$~])", r"\\\1", text)


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def _on_white(page: str) -> str:
    """The letters set dark text and no background, so they need paper in a dark theme."""
    return page.replace(
        "<head>", "<head><style>html{background:#fff;color-scheme:light}</style>", 1
    )


def _outputs(state: AgentState, kind: str) -> list[OutputArtifact]:
    return [o for o in state.outputs if o.kind == kind and _resolve(o.path).exists()]


# --- Live timeline -----------------------------------------------------------------------------


def timeline_markdown(events: list[TraceEvent], limit: int | None = None) -> str:
    """One line per step the agent took; node_enter is left out as noise."""
    shown = [e for e in events if e.event is not TraceEventType.NODE_ENTER]
    if limit:
        shown = shown[-limit:]
    lines = []
    for e in shown:
        badge = f":{BADGES[e.event]}-badge[{e.event.value}]"
        node = f"**{e.node}**" if e.node else ""
        if e.reason:
            what = md_escape(e.reason)
        elif e.event is TraceEventType.NODE_EXIT:
            what = "finished"
        else:
            what = ""
        lines.append(f"{badge} {node} {what}".strip())
    return "\n\n".join(lines) or "Starting…"


# --- Headline numbers and the recommendation ---------------------------------------------------


def headline_metrics(state: AgentState) -> None:
    strategy = chosen_strategy(state)
    cols = st.columns(2 + len(strategy.remaining_si_paise))
    cols[0].metric(
        "You pay in total",
        format_inr(strategy.total_oop_paise),
        help="Family out-of-pocket after both insurers have paid, recommended order.",
        border=True,
    )
    cols[1].metric(
        "Paid upfront",
        format_inr(strategy.upfront_cash_paise),
        help="Cash paid at the clinic or at discharge before any reimbursement.",
        border=True,
    )
    for col, (policy_id, left) in zip(
        cols[2:], sorted(strategy.remaining_si_paise.items()), strict=False
    ):
        col.metric(f"{plan_label(policy_id)} sum insured left", format_inr(left), border=True)


def recommendation_block(state: AgentState) -> None:
    rec = state.recommendation
    if rec is None:
        return
    if rec.headline.startswith(US_PREFIX):
        st.warning(
            "**US comparison, not Indian law.** This ordering follows US NAIC "
            "coordination-of-benefits rules, shown only to contrast with the IRDAI rules that "
            "actually bind these two Indian policies.",
            icon=":material/public:",
        )
    st.subheader("Recommendation")
    st.success(rec.headline, icon=":material/check_circle:")
    left, right = st.columns(2)
    with left:
        st.markdown("**Why**")
        st.markdown("\n".join(f"- {r}" for r in rec.reasons))
    with right:
        if rec.tradeoffs:
            st.markdown("**Trade-offs**")
            st.markdown("\n".join(f"- {t}" for t in rec.tradeoffs))
    if rec.assumptions:
        with st.container(border=True):
            st.markdown(":orange-badge[Assumptions] **Synthetic policy terms, not real products**")
            st.markdown("\n".join(f"- {a}" for a in rec.assumptions))


# --- Breakdown ---------------------------------------------------------------------------------


def breakdown_frames(state: AgentState) -> list[tuple[str, pd.DataFrame]]:
    """One table per claim: every ordering the engine settled, the recommended one marked."""
    recommended = {
        tuple(o.sequence)
        for s in state.strategies
        if state.recommendation and s.strategy_id == state.recommendation.strategy_id
        for o in s.orderings
    }
    cases = {c.claim_id: c for c in state.cases}
    seen: dict[str, dict[tuple[str, ...], Any]] = {}
    for strategy in state.strategies:
        for adj in strategy.adjudications:
            seen.setdefault(adj.claim_id, {}).setdefault(tuple(adj.ordering.sequence), adj)
    policies = sorted(state.coverage)
    frames = []
    for claim_id, by_order in seen.items():
        case = cases.get(claim_id)
        title = f"{case.description} · billed {format_inr(case.total_paise)}" if case else claim_id
        rows = []
        for sequence, adj in by_order.items():
            first, *rest = adj.steps
            row = {
                "Ordering": adj.ordering.label or " then ".join(plan_label(p) for p in sequence),
                "First pays": f"{plan_label(first.policy_id)} {format_inr(first.paid_paise)}",
                "Second pays": (
                    f"{plan_label(rest[0].policy_id)} {format_inr(rest[0].paid_paise)}"
                    if rest
                    else "none"
                ),
                "You pay": format_inr(adj.member_oop_paise),
                "Paid upfront": format_inr(adj.upfront_cash_paise),
            }
            for p in policies:
                used = adj.accumulators_after[p].sum_insured_used_paise
                left = state.coverage[p].schedule.sum_insured_paise - used
                row[f"{plan_label(p)} left"] = format_inr(left)
            row["Recommended"] = "Recommended" if sequence in recommended else ""
            rows.append(row)
        frames.append((title, pd.DataFrame(rows)))
    return frames


def _style(frame: pd.DataFrame, policies: list[str]) -> Any:
    colours = palette.payer_colours(policies) if policies else {}
    tints = {plan_label(p): palette.rgba(c, 0.14) for p, c in colours.items()}

    def paint(row: pd.Series) -> list[str]:
        styles = []
        for column, value in row.items():
            style = ""
            if column in ("First pays", "Second pays"):
                tint = next((t for name, t in tints.items() if str(value).startswith(name)), "")
                style = f"background-color: {tint}" if tint else ""
            if row["Recommended"]:
                if not style:
                    style = f"background-color: {palette.rgba(palette.MEMBER, 0.16)}"
                style += "; font-weight: 600"
            styles.append(style)
        return styles

    return frame.style.apply(paint, axis=1)


def breakdown_tab(state: AgentState) -> None:
    if not state.strategies:
        st.info("Nothing was settled in this run, so there is no breakdown.")
        return
    policies = sorted(state.coverage)
    for title, frame in breakdown_frames(state):
        st.markdown(f"**{md_escape(title)}**")
        st.dataframe(_style(frame, policies), hide_index=True, width="stretch")
    totals = {s.total_oop_paise for s in state.strategies}
    if len(totals) == 1 and len(state.strategies) > 1:
        st.caption(
            f"Family out-of-pocket is {format_inr(next(iter(totals)))} under every ordering, "
            "because each insurer settles independently under its own terms. The ordering "
            "changes how much is paid upfront and how much sum insured is left, not the total."
        )


# --- Charts, letters, audio, trace -------------------------------------------------------------


def cost_flow_tab(state: AgentState) -> None:
    if not _outputs(state, "sankey"):
        st.info("A cost-flow chart was not requested for this run.")
        return
    st.plotly_chart(sankey_figure(state), theme=None, width="stretch")


def you_pay_tab(state: AgentState) -> None:
    if not _outputs(state, "you_pay_bar"):
        st.info("The you-pay chart was not requested for this run.")
        return
    st.plotly_chart(you_pay_figure(state), theme=None, width="stretch")


def letters_tab(state: AgentState) -> None:
    pages = _outputs(state, "letter_html")
    if not pages:
        wanted = state.task_plan and Intent.PREAUTH_LETTERS in state.task_plan.intents
        st.info(
            "No pre-authorization letters were written in this run."
            if wanted
            else "Pre-authorization letters were not requested for this run."
        )
        return
    pdfs = {_resolve(o.path).stem: _resolve(o.path) for o in _outputs(state, "letter_pdf")}
    names = [p.description.removeprefix("Pre-auth letter to ") for p in pages]
    for tab, page, name in zip(st.tabs([plan_label(n) for n in names]), pages, names, strict=True):
        with tab:
            letter = next((x for x in state.letters if x.policy_id == name), None)
            path = _resolve(page.path)
            top, bottom = st.columns([3, 1], vertical_alignment="center")
            if letter:
                status = letter.status.value.replace("_", " ")
                ref = f" · reference {letter.reference}" if letter.reference else ""
                top.markdown(f":blue-badge[{status}] {md_escape(letter.claim_id)}{ref}")
                open_items = [r.item for r in letter.checklist_results if not r.passed]
                if open_items:
                    top.warning("Open items: " + "; ".join(open_items))
            pdf = pdfs.get(path.stem)
            if pdf:
                bottom.download_button(
                    "Download PDF",
                    pdf.read_bytes(),
                    file_name=pdf.name,
                    mime="application/pdf",
                    key=f"pdf-{path.stem}",
                )
            else:
                bottom.caption("PDF not generated in this run; the HTML below is the letter.")
            st.iframe(_on_white(path.read_text(encoding="utf-8")), height=900)
    if state.submissions:
        st.markdown("**Filing with the insurers** (date order)")
        rows = [
            {
                "Claim": s.claim_id,
                "Insurer": plan_label(s.policy_id),
                "For": s.use,
                "Position": s.position,
                "Status": s.status.value,
                "Engine pays": format_inr(s.expected_paid_paise),
                "Insurer says": (
                    format_inr(s.insurer_paid_paise) if s.insurer_paid_paise is not None else ""
                ),
                "Reference": s.reference or "",
            }
            for s in state.submissions
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def audio_tab(state: AgentState) -> None:
    clips = _outputs(state, "audio")
    scripts = {o.language: o for o in _outputs(state, "audio_script")}
    if not clips and not scripts:
        wanted = state.task_plan and Intent.AUDIO_BRIEFING in state.task_plan.intents
        st.info(
            "The audio briefing could not be made in this run."
            if wanted
            else "An audio briefing was not requested for this run."
        )
        return
    languages = sorted({o.language for o in [*clips, *scripts.values()] if o.language})
    for language in languages:
        st.markdown(f"**{LANGUAGE_NAMES.get(language, language)}**")
        clip = next((c for c in clips if c.language == language), None)
        if clip:
            st.audio(_resolve(clip.path).read_bytes(), format="audio/mpeg")
        else:
            st.caption("No audio file for this language; the script is below.")
        if script := scripts.get(language):
            with st.expander("Script"):
                st.write(_resolve(script.path).read_text(encoding="utf-8"))


def trace_tab(path: Path, events: list[TraceEvent]) -> None:
    if not events:
        st.info("No trace was written for this run.")
        return
    if verify_chain(path):
        st.success(
            f"Hash chain verified: {len(events)} events, none edited or dropped.",
            icon=":material/verified:",
        )
    else:
        st.error("Hash chain broken: the trace was edited or an event is missing.")
    kinds = sorted({e.event.value for e in events})
    picked = st.multiselect("Show event types", kinds, default=kinds, key="trace-kinds")
    frame = pd.DataFrame(
        [
            {
                "#": e.seq,
                "Event": e.event.value,
                "Node": e.node or "",
                "Reason": e.reason or "",
                "Time": e.ts.strftime("%H:%M:%S"),
            }
            for e in events
            if e.event.value in picked
        ]
    )
    st.dataframe(frame, hide_index=True, width="stretch")
    st.download_button(
        "Download trace.jsonl", path.read_bytes(), file_name="trace.jsonl", key="trace-dl"
    )


# --- Pauses: approval and human review ---------------------------------------------------------


def approval_panel(ask: dict[str, Any], key: str) -> dict[str, Any] | None:
    """What will be sent to whom. Returns the answer once a button is pressed."""
    st.subheader("Your approval is needed")
    st.info(ask["question"], icon=":material/approval:")
    rows = [
        {
            "#": i,
            "Claim": s["claim_id"],
            "Insurer": plan_label(s["policy_id"]),
            "For": s["use"],
            "Position": s["position"],
            "Engine expects": s["expected_paid"],
            "Attachments": ", ".join(s["attachments"]),
        }
        for i, s in enumerate(ask["submissions"], 1)
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    for letter in ask["letters"]:
        if letter["open_items"]:
            st.warning(
                f"Letter to {plan_label(letter['policy_id'])} ({letter['claim_id']}) has open "
                "items: " + "; ".join(letter["open_items"])
            )
    approver = st.text_input("Your name", value="Priya Sen", key=f"approver-{key}")
    note = st.text_input("Note (optional)", key=f"note-{key}")
    yes, no, _ = st.columns([1, 1, 3])
    answer = None
    if yes.button("Approve and send", type="primary", key=f"approve-{key}"):
        answer = {"approved": True, "approver": approver, "note": note}
    if no.button("Decline", key=f"decline-{key}"):
        answer = {"approved": False, "approver": approver, "note": note}
    return answer


def review_panel(ask: dict[str, Any], key: str) -> dict[str, Any] | None:
    """The values the agent could not clear, with the text each was read from."""
    st.subheader("A person needs to look at this")
    st.warning(ask["question"], icon=":material/person_alert:")
    if ask.get("escalated_from"):
        st.caption(f"The agent gave up on its own at: {ask['escalated_from']}")
    for issue in ask["issues"]:
        st.error(f"{issue['message']}" + (f"\n\n_Hint: {issue['hint']}_" if issue["hint"] else ""))

    corrections: dict[str, dict[str, str | int]] = {}
    for doc in ask["documents"]:
        with st.container(border=True):
            st.markdown(f"**Document: `{doc['doc_id']}`**")
            for item in doc["in_doubt"]:
                name, widget = item["field"], f"{key}-{doc['doc_id']}-{item['field']}"
                left, right = st.columns([2, 3])
                with left:
                    if name == "stated_total_paise":
                        entered = st.number_input(
                            "Stated total (₹)",
                            min_value=0.0,
                            value=item["value"] / 100,
                            step=1.0,
                            format="%.2f",
                            key=widget,
                            help=f"Read as {item['shown_as']}",
                        )
                        paise = rupees_to_paise(entered)
                        if paise != item["value"]:
                            corrections.setdefault(doc["doc_id"], {})[name] = paise
                    else:
                        entered = st.text_input(
                            name.replace("_", " ").capitalize(),
                            value=str(item["value"] or ""),
                            key=widget,
                        )
                        if entered != str(item["value"] or ""):
                            corrections.setdefault(doc["doc_id"], {})[name] = entered
                with right:
                    st.caption(
                        f"Read as **{item['shown_as']}** · confidence {item['confidence']:.0%}"
                    )
                    if item["evidence_quote"]:
                        st.markdown(f"> {md_escape(item['evidence_quote'])}")
            if doc["line_items"]:
                st.markdown("Line items as read")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Item": li["description"],
                                "Amount": li["amount"],
                                "Read from": li["evidence_quote"] or "",
                            }
                            for li in doc["line_items"]
                        ]
                    ),
                    hide_index=True,
                    width="stretch",
                )
    reviewer = st.text_input("Your name", value="Priya Sen", key=f"reviewer-{key}")
    note = st.text_input("Note (optional)", key=f"review-note-{key}")
    go, stop, _ = st.columns([1.4, 1.4, 3])
    answer = None
    if go.button(
        "Continue with corrections",
        type="primary",
        key=f"continue-{key}",
        help="Send the corrected values back to the agent. Leave them as they are to confirm.",
    ):
        answer = {"action": "continue", "corrections": corrections, "reviewer": reviewer}
    if stop.button("Stop: I'll handle it", key=f"stop-{key}"):
        answer = {"action": "stop", "reviewer": reviewer}
    if answer and note:
        answer["note"] = note
    return answer
