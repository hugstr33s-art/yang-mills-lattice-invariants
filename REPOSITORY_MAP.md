# Repository map

## Current release

The latest repository release is **v0.5.0**. The primary implementation is
[`yang_mills_lattice_suite.py`](yang_mills_lattice_suite.py); the release tag
covers the research/audit bundle, and the implementation has its own version.

## Where to look

| Path | Role |
| --- | --- |
| `yang_mills_lattice_suite.py` | Primary lattice-gauge implementation and CLI |
| `audits/` | Reproducible audits and benchmarks |
| `audits/history/` | Chronological Pass 91+ research scripts and result snapshots |
| `audits/senses/` | Versioned operator-sense implementations |
| `audits/legacy/` | Historical Watchmaker v6/v9 audit scripts |
| `docs/release_notes/` | Repository release notes |
| `USER_MANUAL.md` | User and API guide |
| `requirements.txt` | Python dependencies |

## Version cues

- `yang_mills_lattice_suite.py` identifies the core suite as v0.3.1.
- The latest repository package/research release is v0.5.0.
- Audits named for Astrarium or Watchmaker versions are experiment integrations,
  not new versions of the lattice-gauge suite.
