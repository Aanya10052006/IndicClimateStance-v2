
from pathlib import Path
import argparse
import time

import pandas as pd
from deep_translator import GoogleTranslator

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

LANGUAGES = {
    "hindi": "hi",
    "bengali": "bn"
}


def translate_dataset(language, limit=None):
    code = LANGUAGES[language]

    source_file = DATA_DIR / f"{language}_source.csv"
    output_file = DATA_DIR / f"{language}_translated.csv"

    # Load source dataset
    df = pd.read_csv(source_file, dtype=str)
    df["ID"] = df["ID"].str.strip()

    assert df["ID"].is_unique, "Duplicate source IDs found"
    assert df["Tweet"].notna().all(), "Missing source tweets"

    # Preserve original English text
    df = df.rename(columns={"Tweet": "Source_Tweet"})

    translator = GoogleTranslator(
        source="en",
        target=code
    )

    # Resume previously completed translations
    saved = {}

    if output_file.exists():
        previous = pd.read_csv(output_file, dtype=str)

        if {"ID", "Translated_Tweet"}.issubset(previous.columns):
            saved = {
                str(row["ID"]).strip(): row["Translated_Tweet"]
                for _, row in previous.iterrows()
                if pd.notna(row["Translated_Tweet"])
                and str(row["Translated_Tweet"]).strip()
            }

    df["Translated_Tweet"] = df["ID"].map(saved)

    attempted = 0
    completed = 0

    def save_progress():
        df.to_csv(
            output_file,
            index=False,
            encoding="utf-8-sig"
        )

    print(f"\nStarting {language.upper()} translation")
    print(f"Total source tweets: {len(df)}")
    print(f"Already translated: {df['Translated_Tweet'].notna().sum()}")
    print("-" * 50, flush=True)

    try:
        for idx in df.index:

            existing = df.at[idx, "Translated_Tweet"]

            # Skip already translated tweets
            if pd.notna(existing) and str(existing).strip():
                continue

            # Limit total attempted tweets
            if limit is not None and attempted >= limit:
                print("\nAttempt limit reached.")
                break

            attempted += 1

            tweet_id = df.at[idx, "ID"]
            text = str(df.at[idx, "Source_Tweet"])

            print(
                f"\nAttempting {attempted}: ID={tweet_id}",
                flush=True
            )

            rate_limited = False

            for attempt in range(3):
                try:
                    translated = translator.translate(text)

                    if not translated or not translated.strip():
                        raise ValueError("Empty translation")

                    df.at[idx, "Translated_Tweet"] = translated
                    completed += 1

                    print(
                        f"[SUCCESS {completed}] "
                        f"{language.upper()} ID={tweet_id}",
                        flush=True
                    )

                    # Save each successful translation
                    save_progress()

                    time.sleep(2)
                    break

                except Exception as e:
                    error_message = str(e)

                    # Stop immediately if rate-limited
                    if (
                        "too many requests" in error_message.lower()
                        or "429" in error_message
                    ):
                        print(
                            "\nRATE LIMIT DETECTED!"
                            "\nGoogle Translate is rejecting requests."
                            "\nStopping safely.",
                            flush=True
                        )

                        rate_limited = True
                        break

                    print(
                        f"Attempt {attempt + 1}/3 failed "
                        f"for ID={tweet_id}: {e}",
                        flush=True
                    )

                    if attempt < 2:
                        time.sleep(3 * (attempt + 1))

            else:
                print(
                    f"Skipping ID={tweet_id} after retries",
                    flush=True
                )

            if rate_limited:
                break

    except KeyboardInterrupt:
        print(
            "\nTranslation interrupted by user.",
            flush=True
        )

    finally:
        # Always preserve progress
        save_progress()

        total_done = (
            df["Translated_Tweet"]
            .astype("string")
            .fillna("")
            .str.strip()
            .ne("")
            .sum()
        )

        print("\n" + "=" * 50)
        print("TRANSLATION SUMMARY")
        print("=" * 50)

        print(f"Language: {language}")
        print(f"Attempted this run: {attempted}")
        print(f"Successful this run: {completed}")
        print(f"Total translated: {total_done}/{len(df)}")
        print(f"Remaining: {len(df) - total_done}")
        print(f"Saved to: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--language",
        choices=["hindi", "bengali"],
        required=True
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of tweets to attempt"
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    translate_dataset(
        language=args.language,
        limit=args.limit
    )