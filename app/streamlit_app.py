"""DuCO-Agent: run the coordination-of-benefits agent and read its answer.

    uv run streamlit run app/streamlit_app.py

The sidebar picks the documents, a scenario variant and replay or live mode. The agent runs in
a background thread while this page shows its trace; when it needs a person (approval before
anything is sent, or review of a value it can't trust) the page asks, then resumes the run.
"""

import os
import time

import streamlit as st
import ui_runner
import ui_views
from ui_runner import RunSession

from duco import runs, scenarios
from duco.config import get_settings
from duco.schemas import ReviewAction

st.set_page_config(page_title="DuCO-Agent", page_icon=":material/balance:", layout="wide")

POLL_SECONDS = 0.4
# Run on the page's own thread: tests use it; real use keeps the live timeline.
SYNC = os.environ.get("DUCO_UI_SYNC") == "1"


def sidebar() -> tuple[runs.RunOptions | None, str | None]:
    """The run options when Run is pressed, or an earlier run id to open."""
    sb = st.sidebar
    sb.title("DuCO-Agent")
    sb.caption("Coordination of benefits across two Indian health policies (IRDAI rules).")
    busy = (s := st.session_state.get("session")) is not None and s.busy

    sb.subheader("Documents")
    source = sb.radio(
        "Input files",
        ["Bundled case (inputs/)", "Upload my own"],
        label_visibility="collapsed",
        key="source",
    )
    uploads = None
    ready = True
    if source.startswith("Upload"):
        files = sb.file_uploader(
            "pt_invoice.png, mri_report.pdf, surgeon_estimate.jpg, voice_transcript.txt",
            accept_multiple_files=True,
            type=["png", "jpg", "jpeg", "pdf", "txt"],
        )
        _, problems = ui_runner.check_uploads([f.name for f in files or []])
        for problem in problems:
            sb.caption(f":red[{problem}]")
        ready = not problems
        uploads = {f.name: f.getvalue() for f in files or []}

    sb.subheader("Scenario")
    names = ["none", *scenarios.names()]
    variant = sb.selectbox("Variant", names, key="variant")
    if variant != "none":
        sb.caption(scenarios.load(variant).description)

    sb.subheader("Mode")
    live_ok = ui_runner.live_available()
    mode = sb.radio(
        "Mode",
        ["Replay", "Live"],
        label_visibility="collapsed",
        horizontal=True,
        captions=["Offline, recorded replies", "Calls the model"],
        key="mode",
    )
    live = mode == "Live"
    if live and not live_ok:
        sb.error("Live needs OPENAI_API_KEY in .env. Use Replay, or add the key and reload.")
        ready = False
    if live and variant != "none":
        sb.caption("Variants always replay recorded readings, so they run offline.")
    if not live and source.startswith("Upload"):
        sb.warning("Replay uses the recorded reading of the bundled case, not your files.")

    query = sb.text_area(
        "Request (optional)",
        placeholder="Leave empty to use the voice note's request",
        key="query",
        height=80,
    )
    png = sb.checkbox(
        "Also save PNG charts",
        value=os.environ.get("DUCO_UI_PNG", "1") != "0",
        help="Slower: renders the charts with a headless browser.",
        key="png",
    )
    run_clicked = sb.button("Run the agent", type="primary", disabled=busy or not ready, key="run")

    earlier_id = None
    past = ui_runner.earlier_runs(get_settings().runs_dir)
    if past:
        with sb.expander("Open an earlier run"):
            picked = st.selectbox("Run", past, key="earlier", label_visibility="collapsed")
            if st.button("Open", key="open-earlier", disabled=busy):
                earlier_id = picked

    if not run_clicked:
        return None, earlier_id
    inputs_dir = str(ui_runner.save_uploads(uploads)) if uploads else None
    options = runs.RunOptions(
        query=query.strip(),
        variant=None if variant == "none" else variant,
        replay=not live or variant != "none",
        png=png,
        inputs_dir=inputs_dir,
    )
    return options, earlier_id


def show_live(session: RunSession) -> None:
    """Follow the trace while the agent works, then rerun to show where it got to."""
    started = time.monotonic()
    with st.status("The agent is working…", expanded=True) as status:
        box = st.empty()
        while session.busy:
            events = ui_runner.read_trace_safely(session.trace_path)
            box.markdown(ui_views.timeline_markdown(events, limit=14))
            status.update(label=f"The agent is working… {time.monotonic() - started:.0f}s")
            time.sleep(POLL_SECONDS)
        status.update(label="Done", state="complete", expanded=False)
    st.rerun()


def show_pause(session: RunSession) -> None:
    ask = session.pending[0]
    key = f"{session.run_id}-{session.rounds}"
    answer = None
    if ask["kind"] == "approval":
        answer = ui_views.approval_panel(ask, key)
    elif ask["kind"] == "human_review":
        answer = ui_views.review_panel(ask, key)
    else:
        st.error(f"The run is waiting on something this page can't answer: {ask.get('kind')}")
    if answer is not None:
        session.answer(answer)
        st.rerun()


def show_outcome(session: RunSession) -> None:
    state = session.state
    if state.approval is not None and not state.approval.approved:
        st.warning("Approval was declined: nothing was sent to the insurers.")
    if state.review is not None and state.review.action is ReviewAction.STOP:
        st.warning(
            "A person took the case over: nothing more was settled or sent. "
            "Open the Trace tab to see where the agent stopped."
        )
    elif not state.strategies and state.validation_errors:
        for issue in state.validation_errors:
            st.error(issue.message)


def show_results(session: RunSession) -> None:
    state = session.state
    finished = session.paused_for is None
    if state.strategies:
        ui_views.headline_metrics(state)
        ui_views.recommendation_block(state)
    if finished:
        show_outcome(session)
        tabs = st.tabs(["Breakdown", "Cost flow", "You pay", "Letters", "Audio", "Trace"])
        with tabs[0]:
            ui_views.breakdown_tab(state)
        with tabs[1]:
            ui_views.cost_flow_tab(state)
        with tabs[2]:
            ui_views.you_pay_tab(state)
        with tabs[3]:
            ui_views.letters_tab(state)
        with tabs[4]:
            ui_views.audio_tab(state)
        with tabs[5]:
            ui_views.trace_tab(session.trace_path, ui_runner.trace_of(session.trace_path))
    else:
        with st.expander("Trace so far"):
            ui_views.trace_tab(session.trace_path, ui_runner.trace_of(session.trace_path))


def welcome() -> None:
    st.title("DuCO-Agent")
    st.markdown(
        "Priya and Aarav Sen are covered by two health plans. This agent reads their four "
        "documents (a physiotherapy invoice, an MRI report, a surgeon's estimate and a voice "
        "note), decides which insurer pays first, works out what the family pays in rupees, "
        "drafts the pre-authorization letters and shows where each rupee goes."
    )
    st.info(
        "Pick a scenario in the sidebar and press **Run the agent**. Replay mode needs no "
        "network or API key.",
        icon=":material/arrow_back:",
    )


def main() -> None:
    options, earlier_id = sidebar()
    runs_dir = get_settings().runs_dir
    if options is not None:
        current = st.session_state.get("session")
        if current is None or not current.busy:
            st.session_state.session = RunSession.begin(options, runs_dir, sync=SYNC)
    elif earlier_id is not None:
        st.session_state.session = RunSession.reopen(earlier_id, runs_dir)

    session: RunSession | None = st.session_state.get("session")
    if session is None:
        welcome()
        return

    st.title("DuCO-Agent")
    st.caption(
        f"Run `{session.run_id}` · "
        + ("Replay" if session.options.replay else "Live")
        + (f" · variant {session.options.variant}" if session.options.variant else "")
    )
    if session.busy:
        show_live(session)
    elif session.error:
        st.error(f"The run failed: {session.error}")
    elif session.state is not None:
        if session.paused_for:
            show_results(session)
            show_pause(session)
        else:
            show_results(session)


main()
