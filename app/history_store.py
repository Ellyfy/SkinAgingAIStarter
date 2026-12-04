import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "wrinkle_history.sqlite3"
)

METHOD_VERSION = "ffhq_bisenet_v1"


def _connect(db_path=DEFAULT_DB):
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    connection.execute("""
        CREATE TABLE IF NOT EXISTS profiles (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL COLLATE NOCASE UNIQUE,
            created_at TEXT NOT NULL
        )
    """)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            analyzed_at TEXT NOT NULL,
            expression_label TEXT NOT NULL,
            overall_density REAL NOT NULL,
            method_version TEXT NOT NULL,
            regions_json TEXT NOT NULL,
            quality_json TEXT NOT NULL,
            smirk_status TEXT,
            profile_id INTEGER REFERENCES profiles(id)
        )
    """)

    # Safely migrate older databases.
    columns = {
        row["name"]
        for row in connection.execute("PRAGMA table_info(analyses)")
    }

    if "profile_id" not in columns:
        connection.execute(
            "ALTER TABLE analyses "
            "ADD COLUMN profile_id INTEGER REFERENCES profiles(id)"
        )

    connection.execute("""
        CREATE INDEX IF NOT EXISTS idx_analyses_profile_date
        ON analyses (profile_id, analyzed_at DESC, id DESC)
    """)

    connection.commit()
    return connection


def _require_profile(connection, profile_id):
    if (
        isinstance(profile_id, bool)
        or not isinstance(profile_id, int)
        or profile_id <= 0
    ):
        raise ValueError("profile_id must be a positive integer.")

    record = connection.execute(
        "SELECT id FROM profiles WHERE id = ?",
        (profile_id,),
    ).fetchone()

    if record is None:
        raise ValueError(f"Profile {profile_id} does not exist.")


def create_profile(name, db_path=DEFAULT_DB):
    if not isinstance(name, str):
        raise ValueError("Profile name must be text.")

    name = name.strip()

    if not name or len(name) > 80:
        raise ValueError("Profile name must contain 1-80 characters.")

    timestamp = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    with closing(_connect(db_path)) as connection:
        with connection:
            try:
                cursor = connection.execute(
                    """
                    INSERT INTO profiles (name, created_at)
                    VALUES (?, ?)
                    """,
                    (name, timestamp),
                )
            except sqlite3.IntegrityError as error:
                raise ValueError(
                    "A profile with that name already exists."
                ) from error

            return cursor.lastrowid


def list_profiles(db_path=DEFAULT_DB):
    with closing(_connect(db_path)) as connection:
        records = connection.execute("""
            SELECT
                p.id,
                p.name,
                p.created_at,
                COUNT(a.id) AS analysis_count
            FROM profiles AS p
            LEFT JOIN analyses AS a
                ON a.profile_id = p.id
            GROUP BY p.id
            ORDER BY p.name COLLATE NOCASE, p.id
        """).fetchall()

    return [dict(record) for record in records]


def save_analysis(
    analysis,
    expression_label="unspecified",
    db_path=DEFAULT_DB,
    profile_id=None,
):
    if not analysis.get("face"):
        raise ValueError("Cannot save: no face was detected.")

    notes = analysis.get("notes") or []

    if "FFHQ-Wrinkle U-Net inference completed." not in notes:
        raise ValueError(
            "Cannot save to comparable history: "
            "FFHQ-Wrinkle inference was not confirmed."
        )

    density = float(analysis["whole_face_wrinkle_density"])

    if not math.isfinite(density) or not 0 <= density <= 1:
        raise ValueError("Invalid overall wrinkle density.")

    label = (
        str(expression_label or "unspecified").strip()[:50]
        or "unspecified"
    )

    regions_json = json.dumps(
        analysis.get("regions") or {},
        allow_nan=False,
    )

    quality_json = json.dumps(
        analysis.get("quality") or {},
        allow_nan=False,
    )

    smirk_status = (
        (analysis.get("smirk") or {}).get("status")
    )

    timestamp = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )

    with closing(_connect(db_path)) as connection:
        with connection:

            if profile_id is not None:
                _require_profile(connection, profile_id)

            cursor = connection.execute(
                """
                INSERT INTO analyses (
                    analyzed_at,
                    expression_label,
                    overall_density,
                    method_version,
                    regions_json,
                    quality_json,
                    smirk_status,
                    profile_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    label,
                    density,
                    METHOD_VERSION,
                    regions_json,
                    quality_json,
                    smirk_status,
                    profile_id,
                ),
            )

            return cursor.lastrowid


def list_analyses(
    db_path=DEFAULT_DB,
    limit=100,
    profile_id=None,
    expression_label=None,
    unassigned_only=False,
):
    limit = max(1, min(int(limit), 500))

    if profile_id is not None and unassigned_only:
        raise ValueError(
            "Choose either a profile or unassigned_only."
        )

    clauses = []
    parameters = []

    if profile_id is not None:
        clauses.append("profile_id = ?")
        parameters.append(profile_id)

    elif unassigned_only:
        clauses.append("profile_id IS NULL")

    if expression_label is not None:
        clauses.append(
            "expression_label = ? COLLATE NOCASE"
        )
        parameters.append(str(expression_label).strip())

    where = (
        " WHERE " + " AND ".join(clauses)
        if clauses else ""
    )

    parameters.append(limit)

    with closing(_connect(db_path)) as connection:
        records = connection.execute(
            "SELECT * FROM analyses"
            + where
            + " ORDER BY analyzed_at DESC, id DESC LIMIT ?",
            parameters,
        ).fetchall()

    results = []

    for record in records:
        item = dict(record)

        item["regions"] = json.loads(
            item.pop("regions_json")
        )

        item["quality"] = json.loads(
            item.pop("quality_json")
        )

        results.append(item)

    return results


def assign_analysis_to_profile(
    analysis_id,
    profile_id,
    db_path=DEFAULT_DB,
):
    with closing(_connect(db_path)) as connection:
        with connection:

            if profile_id is not None:
                _require_profile(connection, profile_id)

            cursor = connection.execute(
                """
                UPDATE analyses
                SET profile_id = ?
                WHERE id = ?
                """,
                (profile_id, analysis_id),
            )

            return cursor.rowcount > 0


def delete_analysis(analysis_id, db_path=DEFAULT_DB):
    with closing(_connect(db_path)) as connection:
        with connection:
            cursor = connection.execute(
                "DELETE FROM analyses WHERE id = ?",
                (analysis_id,),
            )

            return cursor.rowcount > 0
