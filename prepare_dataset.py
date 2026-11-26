from pathlib import Path
from email import policy
from email.parser import BytesParser
import pandas as pd

# Project folders
DATA_DIR = Path("data")
OUTPUT_FILE = DATA_DIR / "emails.csv"


def extract_email_text(file_path):
    """Extract the subject and readable text from an email file."""
    try:
        with open(file_path, "rb") as file:
            message = BytesParser(policy=policy.default).parse(file)

        subject = str(message.get("subject", ""))

        body_parts = []

        if message.is_multipart():
            for part in message.walk():
                if part.get_content_type() != "text/plain":
                    continue

                if part.get_content_disposition() == "attachment":
                    continue

                try:
                    content = part.get_content()
                    if isinstance(content, str):
                        body_parts.append(content)
                except Exception:
                    continue
        else:
            try:
                content = message.get_content()
                if isinstance(content, str):
                    body_parts.append(content)
            except Exception:
                pass

        body = "\n".join(body_parts)
        return f"{subject}\n{body}".strip()

    except Exception as error:
        print(f"Skipping unreadable file: {file_path}")
        return ""


def find_email_folder(keyword):
    """Find an extracted dataset folder by its name."""
    matches = [
        path for path in DATA_DIR.rglob("*")
        if path.is_dir() and keyword.lower() in path.name.lower()
    ]

    if not matches:
        raise FileNotFoundError(
            f"Could not find the '{keyword}' folder inside data/. "
            "Check that the archive was extracted."
        )

    return matches[0]


def load_emails(folder, label):
    """Read email files and assign their labels."""
    records = []

    for file_path in folder.rglob("*"):
        if not file_path.is_file():
            continue

        # Ignore hidden files and common documentation files.
        if file_path.name.startswith("."):
            continue

        if file_path.suffix.lower() in {
            ".txt", ".md", ".html", ".htm", ".pdf", ".csv"
        }:
            continue

        text = extract_email_text(file_path)

        if text:
            records.append({
                "text": text,
                "label": label
            })

    return records


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            "The data folder is missing. Create data/ in your project."
        )

    ham_folder = find_email_folder("easy_ham")
    spam_folder = find_email_folder("spam_2")

    print("Loading legitimate emails...")
    ham_records = load_emails(ham_folder, "ham")

    print("Loading spam emails...")
    spam_records = load_emails(spam_folder, "spam")

    records = ham_records + spam_records

    if not records:
        raise ValueError(
            "No emails were extracted. Check the dataset folders."
        )

    df = pd.DataFrame(records)

    # Remove duplicate messages and empty text.
    df["text"] = df["text"].str.strip()
    df = df[df["text"] != ""]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print("\nDataset created successfully!")
    print(f"Saved to: {OUTPUT_FILE}")
    print(f"Total emails: {len(df)}")
    print("\nLabel counts:")
    print(df["label"].value_counts())
    print("\nFirst email preview:")
    print(df.iloc[0]["text"][:300])


if __name__ == "__main__":
    main()