"""Every filesystem root the package uses, in one place.

Each root is read from an environment variable at CALL time:

    TRACK_MLDATA          /mldata                             parent of the data roots
    TRACK_DOWNLOADS       $TRACK_MLDATA/downloaded_datasets   tier 0
    TRACK_TIER1           $TRACK_MLDATA/tracking_original     tier 1 (canonical import)
    TRACK_TIER2           $TRACK_MLDATA/tracking              tier 2 (eval copies)
    TRACK_CONFIG_DIR      <this repo>/configs
    TRACK_TRACKER_CONFIG  $TRACK_CONFIG_DIR/trackers/ultralytics.yaml   the default tracker config
    TRACK_SEARCH_YAML     $TRACK_CONFIG_DIR/search/objective.yaml       THE objective

Rules: no other module may contain a literal `/mldata`, `/home/` or `~/`
path (tests/test_no_literal_paths.py enforces it). Function DEFAULT
arguments that are paths are `None` and resolved inside the function, so
the environment is consulted when the function runs, not when the module
is imported. `python -m src.cli paths` prints the resolved values.
"""
import os


def _env(name, default):
    v = os.environ.get(name)
    if not v:
        return default
    v = v.rstrip("/")            # "/t1/" must not become "/t1//clip" in string builds
    return v or "/"


def _join(root, parts):
    return os.path.join(root, *parts) if parts else root


def mldata(*parts):
    return _join(_env("TRACK_MLDATA", "/mldata"), parts)


def downloads(*parts):
    """tier 0: raw acquisitions, never modified."""
    return _join(_env("TRACK_DOWNLOADS", mldata("downloaded_datasets")), parts)


def tier1(*parts):
    """tier 1: /mldata/tracking_original — canonical import."""
    return _join(_env("TRACK_TIER1", mldata("tracking_original")), parts)


def tier2(*parts):
    """tier 2: /mldata/tracking — the derived eval-spec copies that eval reads."""
    return _join(_env("TRACK_TIER2", mldata("tracking")), parts)


def config_dir(*parts):
    return _join(_env("TRACK_CONFIG_DIR", os.path.join(repo_root(), "configs")), parts)


def tracker_config():
    """The default tracker config."""
    return _env("TRACK_TRACKER_CONFIG", config_dir("trackers", "ultralytics.yaml"))


def search_yaml():
    """THE objective config: search and eval both read this one file."""
    return _env("TRACK_SEARCH_YAML", config_dir("search", "objective.yaml"))


def repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def describe():
    """{name: resolved path} for `src.cli paths`."""
    return {
        "mldata": mldata(), "downloads": downloads(), "tier1": tier1(),
        "tier2": tier2(), "config_dir": config_dir(),
        "tracker_config": tracker_config(), "search_yaml": search_yaml(),
        "repo_root": repo_root(),
    }
