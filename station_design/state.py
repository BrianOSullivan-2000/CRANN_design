"""
Per-session working state.

Each browser session gets its own copy of the network + grid DI so multiple people can
explore different add/remove scenarios against the same baseline data at once, without
stepping on each other. State lives in server memory (a plain dict), which is enough for
an internal exploration tool — see the README for the multi-worker caveat before deploying
behind more than one Gunicorn worker.
"""
from dataclasses import dataclass

import pandas as pd


@dataclass
class SessionState:
    grid: "pd.DataFrame"
    network: "pd.DataFrame"
    di_avrg: float
    station_comments: dict


_SESSIONS: dict[str, SessionState] = {}


def init_session(session_id: str, base) -> SessionState:
    network = base.network.copy()
    state = SessionState(
        grid=base.grid.copy(),
        network=network,
        di_avrg=base.di_avrg,
        station_comments={stno: "" for stno in network["stno"]}
    )
    _SESSIONS[session_id] = state
    return state


def get_session(session_id: str, base) -> SessionState:
    if session_id not in _SESSIONS:
        return init_session(session_id, base)
    return _SESSIONS[session_id]


def reset_session(session_id: str, base) -> SessionState:
    return init_session(session_id, base)


def next_station_id(state: SessionState) -> str:
    station_ids = state.network["stno"]

    candidate_numbers = [
        int(station_id.removeprefix("Candidate "))
        for station_id in station_ids
        if station_id.startswith("Candidate ")
    ]

    current_id = next(
        i for i in range(1, len(candidate_numbers) + 2)
        if i not in candidate_numbers
    )

    return f"Candidate {current_id}"
