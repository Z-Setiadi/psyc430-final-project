"""Merge participant CSVs into a trial-level dataset."""

import ast
import csv
import re
from pathlib import Path


DATA_DIRECTORY = Path(__file__).resolve().parent / "Data"
OUTPUT_FILE = Path(__file__).resolve().parent / "merged_data.csv"
OUTPUT_COLUMNS = (
    "id",
    "trial",
    "bmove1",
    "aisugg",
    "bmove2",
    "multiPV",
    "aiconf",
    "selfconf",
    "condition",
    "bmove1_qual",
    "aisugg_qual",
)
FILENAME_PATTERN = re.compile(r"data(\d+)_(\d+)\.csv\Z")
NA = "NA"


def clean_value(value: str | None) -> str:
    if value is None or not value.strip() or value.strip() == "None":
        return NA
    return value.strip()


def move_quality(move: str, allgoodmoves: str, source: Path, row_number: int) -> int | str:
    """Return a move's 1-based rank, 8 if unlisted, or NA if unavailable."""
    move = clean_value(move)
    allgoodmoves = clean_value(allgoodmoves)
    if move == NA or allgoodmoves == NA:
        return NA

    try:
        parsed_moves = ast.literal_eval(allgoodmoves)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(
            f"Invalid allgoodmoves in {source.name}, row {row_number}"
        ) from exc

    if (
        not isinstance(parsed_moves, list)
        or len(parsed_moves) < 2
        or not isinstance(parsed_moves[1], list)
    ):
        raise ValueError(f"Unexpected allgoodmoves format in {source.name}, row {row_number}")

    try:
        return parsed_moves[1].index(move) + 1
    except ValueError:
        # 8 marks a move outside the seven moves listed in allgoodmoves.
        return 8


def participant_files() -> list[tuple[int, int, Path]]:
    files = []
    for path in DATA_DIRECTORY.glob("data*.csv"):
        match = FILENAME_PATTERN.fullmatch(path.name)
        if match is None:
            raise ValueError(f"Unexpected data filename: {path.name}")
        participant_id, condition = map(int, match.groups())
        files.append((participant_id, condition, path))

    return sorted(files, key=lambda item: (item[0], item[1]))


def merge_data() -> list[dict[str, int | str]]:
    merged_rows = []
    for participant_id, condition, path in participant_files():
        with path.open(newline="", encoding="utf-8-sig") as source_file:
            rows = list(csv.DictReader(source_file))

        trial_rows = rows[5:-1]
        if len(trial_rows) != 30:
            raise ValueError(
                f"Expected 30 trials in {path.name}, found {len(trial_rows)}"
            )
        if len(rows) < 6 or rows[4].get("wmove", "").strip() != "Score":
            raise ValueError(f"Unexpected practice-score row in {path.name}")
        if rows[-1].get("wmove", "").strip() != "Score":
            raise ValueError(f"Unexpected final-score row in {path.name}")

        for row_index, row in enumerate(rows):
            is_trial = 5 <= row_index < len(rows) - 1
            trial = row_index - 4 if is_trial else NA
            row_number = row_index + 2
            merged_rows.append(
                {
                    "id": participant_id,
                    "trial": trial,
                    "bmove1": clean_value(row.get("bmove1")),
                    "aisugg": clean_value(row.get("aisugg")),
                    "bmove2": clean_value(row.get("bmove2")),
                    "multiPV": clean_value(row.get("multiPV")),
                    "aiconf": clean_value(row.get("aiconf")),
                    "selfconf": clean_value(row.get("selfconf")),
                    "condition": condition,
                    "bmove1_qual": move_quality(
                        row.get("bmove1", ""),
                        row.get("allgoodmoves", ""),
                        path,
                        row_number,
                    ),
                    "aisugg_qual": move_quality(
                        row.get("aisugg", ""),
                        row.get("allgoodmoves", ""),
                        path,
                        row_number,
                    ),
                }
            )

    return merged_rows


def main() -> None:
    rows = merge_data()
    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()