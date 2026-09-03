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


@dataclass
class SessionState:
    grid: "pd.DataFrame"
    network: "pd.DataFrame"
    di_avrg: float
    station_ids: list
    station_names: list
    removed_original: dict = field(default_factory=dict)
    added_count: int = 0
    removed_count: int = 0
    current_ids: list[int] = field(default_factory=lambda: [0])


_SESSIONS: dict[str, SessionState] = {}


def init_session(session_id: str, base) -> SessionState:
    network = base.network.copy()
    network = network.drop(["stno", "location"], axis=1, errors="ignore")
    state = SessionState(
        grid=base.grid.copy(),
        network=network,
        di_avrg=base.di_avrg,
        station_ids=[f"STNO {i}" for i in base.network["stno"].tolist()],
        station_names=[location for location in base.network["location"].tolist()]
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
    current_id = next(i for i in range(len(state.current_ids) + 1) if i not in state.current_ids)
    state.current_ids.insert(current_id, current_id)

    return f"Candidate {current_id}"


def remove_station_id(state: SessionState, current_id = None) -> None:
    if current_id.startswith("Candidate "):
        state.current_ids.remove(int(current_id.split()[-1]))
