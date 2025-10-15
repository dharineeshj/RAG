from unidecode import unidecode
from bs4 import BeautifulSoup
from readability import Document
import requests
import urllib.parse
import re
import threading
import html

data = []
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/120.0.0.0 Safari/537.36"
}


def text_cleaning(text: str) -> str:
    text = html.unescape(text)
    text = unidecode(text)
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r'\S*@\S*\s?', '', text)

    boilerplate_patterns = [
        r'cookie policy', r'uses cookies', r'site navigation',
        r'skip to content', r'all rights reserved', r'copyright \d{4}'
    ]
    for pattern in boilerplate_patterns:
        text = re.sub(pattern, '', text, flags=re.IGNORECASE)

    text = re.sub(r'[^\x20-\x7E]', '', text)
    text = re.sub(r'\s+([?.!,])', r'\1', text)
    text = re.sub(r'([?.!,])(?=[^\s])', r'\1 ', text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def duckduckgo_search(query) -> list:
    query = urllib.parse.quote_plus(query)
    url = f"https://html.duckduckgo.com/html/?q={query}"
    try:
        response = requests.get(url, headers=headers, timeout=5)
        response.raise_for_status()
    except requests.RequestException as e:
        print(f"DuckDuckGo request failed: {e}")
        return []

    soup = BeautifulSoup(response.text, "html.parser")
    results = []
    for a in soup.find_all("a", class_="result__a", href=True):
        href = a["href"]
        if "uddg=" in href:
            real_url = urllib.parse.parse_qs(urllib.parse.urlparse(href).query).get("uddg", [""])[0]
            if real_url:
                results.append(real_url)
    return results

def scrap_information(url):
    global data

    print(f"Scraping: {url}")
    try:
        req = requests.get(url, headers=headers, timeout=5)
        req.raise_for_status()
        if "text/html" in req.headers.get("Content-Type", ""):
            doc = Document(req.text)
            cleaned_html = doc.summary()
            soup = BeautifulSoup(cleaned_html, "html.parser")
            text = soup.get_text(separator=' ', strip=True)
            if text and len(text) > 100:
                cleaned = text_cleaning(text)
                data.append(cleaned)
                print(f"Scraping completed for: {url}")
        else:
            print(f"[Skipped] Not an HTML page.")
    except requests.RequestException as e:
        print(f"[Error] Failed to fetch URL {url}: {e}")

def scrapper(query, max_results) -> str:
    global data
    data = []

    print(f"Starting search for: '{query}'")
    urls = duckduckgo_search(query)
    print("Number of URLs retrieved:", len(urls))
    if not urls:
        print("No URLs found from search.")
        return ""

    thread_list = []
    for url in urls[:max_results]:
        t = threading.Thread(target=scrap_information, args=(url,))
        thread_list.append(t)

    for t in thread_list:
        t.start()
    for t in thread_list:
        t.join()

    print("\nScraping complete.")
    return " ".join(data)
