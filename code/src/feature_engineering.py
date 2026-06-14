import pandas as pd
import re

def url_based_features(urls):
    """
    Given a list of URL strings, compute a small set of features.
    Returns a dict.
    """
    num_urls = len(urls)
    features = {'num_urls': num_urls}

    if num_urls == 0:
        features['contains_ip'] = 0
        features['avg_url_length'] = 0
        features['avg_dots'] = 0
        return features

    contains_ip = 0
    total_length = 0
    total_dots = 0

    ip_pattern = re.compile(r'https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}')

    for url in urls:
        if ip_pattern.search(url):
            contains_ip = 1
        total_length += len(url)
        # Count dots in the domain (after '://' and before next '/')
        domain_part = url.split('://')[-1].split('/')[0]
        total_dots += domain_part.count('.')

    n = num_urls
    features['contains_ip'] = contains_ip
    features['avg_url_length'] = total_length / n
    features['avg_dots'] = total_dots / n
    return features

def build_url_features(df):
    """
    Apply url_based_features to the 'urls' column and return a DataFrame of URL features.
    """
    url_feat_list = df['urls'].apply(url_based_features)
    return pd.DataFrame(list(url_feat_list))