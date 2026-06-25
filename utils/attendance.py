import re
from fuzzywuzzy import process


def extract_names_from_transcript(transcript: str, student_list: list[str], threshold: int = 75) -> list[str]:
    """
    Parse a voice transcript and return all student names that were mentioned.
    Uses fuzzy matching to handle pronunciation variations.
    """
    transcript_clean = transcript.lower().strip()

    # Split transcript into word windows for fuzzy matching
    words = transcript_clean.split()
    matched = set()

    for student in student_list:
        student_lower = student.lower()

        # Direct substring check first (fast path)
        if student_lower in transcript_clean:
            matched.add(student)
            continue

        # Fuzzy match against the whole transcript using sliding word windows
        name_parts = student_lower.split()
        window_size = len(name_parts)

        for i in range(len(words) - window_size + 1):
            window = " ".join(words[i: i + window_size])
            score = process.extractOne(student_lower, [window])
            if score and score[1] >= threshold:
                matched.add(student)
                break

    return list(matched)


def build_attendance_record(student_list: list[str], present: list[str]) -> list[dict]:
    """Return a list of attendance dicts for every student."""
    present_set = set(present)
    return [
        {
            "Name": name,
            "Status": "Present" if name in present_set else "Absent",
        }
        for name in student_list
    ]
