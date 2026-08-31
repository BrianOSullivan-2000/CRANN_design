"""
Per-session working state.

Each browser session gets its own copy of the network + grid DI so multiple people can
explore different add/remove scenarios against the same baseline data at once, without
stepping on each other. State lives in server memory (a plain dict), which is enough for
an internal exploration tool — see the README for the multi-worker caveat before deploying
behind more than one Gunicorn worker.
"""
from dataclasses import dataclass, field

import pandas as pd

_current_id = 0


@dataclass
class SessionState:
    grid: "pd.DataFrame"          # working copy: [east, north, DI, <features>]
    network: "pd.DataFrame"       # working copy: [east, north, <features>]
    di_avrg: float
    station_ids: list             # station_ids[i] corresponds to network.iloc[i]
    removed_original: dict = field(default_factory=dict)   # station_id -> row (for undo)
    added_count: int = 0
    removed_count: int = 0


_SESSIONS: dict[str, SessionState] = {}


def init_session(session_id: str, base) -> SessionState:
    state = SessionState(
        grid=base.grid.copy(),
        network=base.network.copy().reset_index(drop=True),
        di_avrg=base.di_avrg,
        station_ids=[f"STNO {i}" for i in base.network["stno"].tolist()],
    )
    _SESSIONS[session_id] = state
    return state


def get_session(session_id: str, base) -> SessionState:
    if session_id not in _SESSIONS:
        return init_session(session_id, base)
    return _SESSIONS[session_id]


def reset_session(session_id: str, base) -> SessionState:
    global _current_id
    _current_id = 0
    return init_session(session_id, base)


def next_station_id() -> str:
    global _current_id
    _current_id += 1
    return f"Candidate {_current_id}"


def previous_station_id() -> str:
    global _current_id
    _current_id -= 1
    return f"Candidate {_current_id}"
