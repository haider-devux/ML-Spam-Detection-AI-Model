import os
import re
import pandas as pd

def extract_urls(text):
    """Extract all http/https URLs from a string."""
    url_pattern = r'https?://[^\s]+'
    return re.findall(url_pattern, text)

def read_email_body(filepath):
    """Read raw email file and return the body (after the first blank line)."""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    # Headers end at the first blank line
    parts = content.split('\n\n', 1)
    body = parts[1] if len(parts) > 1 else content
    return body

def load_spamassassin_data(ham_dir, spam_dir):
    """
    Load emails from ham and spam directories.
    Returns a DataFrame with columns: label (0=ham,1=spam), text, urls
    """
    data = []
    for label, directory in [(0, ham_dir), (1, spam_dir)]:
        for filename in os.listdir(directory):
            filepath = os.path.join(directory, filename)
            if os.path.isfile(filepath):
                body = read_email_body(filepath)
                urls = extract_urls(body)
                data.append({
                    'label': label,
                    'text': body,
                    'urls': urls
                })
    df = pd.DataFrame(data)
    print(f"Loaded {len(df)} emails: {df['label'].value_counts().to_dict()}")
    return df