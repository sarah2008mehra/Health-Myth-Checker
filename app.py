import os
import json
import requests
import xml.etree.ElementTree as ET
import gradio as gr
from groq import Groq

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
MODEL = "openai/gpt-oss-120b"


def search_pubmed(query, n=6):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    params = {"db": "pubmed", "term": query, "retmax": n, "sort": "relevance", "retmode": "json"}
    data = requests.get(url, params=params, timeout=20).json()
    return data["esearchresult"]["count"], data["esearchresult"]["idlist"]


def fetch_papers(ids):
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
    root = ET.fromstring(requests.get(url, params=params, timeout=20).text)
    papers = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//PMID")
        title = "".join(art.find(".//ArticleTitle").itertext())
        parts = []
        for a in art.findall(".//Abstract/AbstractText"):
            label = a.get("Label")
            text = "".join(a.itertext())
            parts.append(f"{label}: {text}" if label else text)
        abstract = " ".join(parts) or "(no abstract)"
        year = art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or "?"
        types = [t.text for t in art.findall(".//PublicationType")]
        papers.append({"pmid": pmid, "title": title, "year": year, "types": types, "abstract": abstract})
    return papers


def make_query(claim):
    instructions = (
        "You turn health claims into short PubMed search queries. "
        "Find the main treatment or cause and the health condition in the claim. "
        "Use standard medical words in English (for example haldi -> turmeric, sugar -> diabetes). "
        "Reply with ONLY the search query, 3 to 6 words, nothing else."
    )
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": instructions}, {"role": "user", "content": claim}],
    )
    return reply.choices[0].message.content.strip()


def judge(claim, papers):
    evidence = ""
    for p in papers:
        evidence += (f"\nPMID {p['pmid']} ({p['year']}, {', '.join(p['types'])})\n"
                     f"Title: {p['title']}\nAbstract: {p['abstract'][:1200]}\n")
    instructions = (
        "You check health claims using ONLY the research abstracts given. "
        "Weigh study quality: meta-analyses and randomized trials in humans count most; "
        "animal, lab and opinion papers count least. "
        "If evidence is weak, mixed or missing, say Unclear. "
        "If there is some truth but the claim exaggerates (e.g. 'cures'), say Misleading. "
        "Do not give medical advice. "
        "Reply ONLY with JSON in this format: "
        '{"verdict": "Supported|Misleading|Unclear|False", '
        '"explanation": "2-3 simple sentences for a non-expert", '
        '"key_papers": ["PMID", "PMID"]}'
    )
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": instructions},
                  {"role": "user", "content": f"Claim: {claim}\n\nResearch:{evidence}"}],
    )
    text = reply.choices[0].message.content
    text = text[text.find("{"): text.rfind("}") + 1]
    return json.loads(text)


def check_relevance(claim, query, papers):
    titles = "\n".join(f"- {p['title']}" for p in papers)
    instructions = (
        "You check whether research papers are about a health claim. "
        "Look at the claim and the paper titles. "
        "If at least half the papers are clearly about the claim's treatment AND condition, they are relevant. "
        "If not, write a better PubMed search query (3 to 6 words, standard medical English). "
        'Reply ONLY with JSON: {"relevant": true or false, "reason": "one short sentence", "better_query": "query or empty"}'
    )
    reply = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "system", "content": instructions},
                  {"role": "user", "content": f"Claim: {claim}\nSearch used: {query}\nPapers found:\n{titles}"}],
    )
    text = reply.choices[0].message.content
    return json.loads(text[text.find("{"): text.rfind("}") + 1])


def run_agent(claim, max_tries=3):
    steps = []
    query = make_query(claim)
    papers = []
    for attempt in range(1, max_tries + 1):
        total, ids = search_pubmed(query)
        if not ids:
            steps.append(f"Try {attempt}: searched **{query}**, found nothing.")
            query = make_query("Rewrite this search more simply: " + query)
            continue
        papers = fetch_papers(ids)
        check = check_relevance(claim, query, papers)
        steps.append(f"Try {attempt}: searched **{query}** ({total} papers). "
                     f"{'Relevant' if check['relevant'] else 'Not relevant'}: {check['reason']}")
        if check["relevant"] or not check.get("better_query"):
            break
        query = check["better_query"]
    if not papers:
        return None, steps
    return judge(claim, papers), steps


def check_for_app(claim):
    if not claim or not claim.strip():
        return "Please paste a health claim first."
    try:
        result, steps = run_agent(claim)
        trace = "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1))
        if result is None:
            return f"No research found after {len(steps)} tries.\n\n**What the agent tried:**\n{trace}"
        links = "\n".join(f"- https://pubmed.ncbi.nlm.nih.gov/{p}" for p in result["key_papers"])
        return (f"## Verdict: {result['verdict'].upper()}\n\n"
                f"{result['explanation']}\n\n"
                f"**Sources:**\n{links}\n\n"
                f"**What the agent did:**\n{trace}\n\n"
                f"*Not medical advice. Always check with a doctor.*")
    except Exception:
        return "Something went wrong. Please try again in a moment."


app = gr.Interface(
    fn=check_for_app,
    inputs=gr.Textbox(label="Paste a health claim (WhatsApp forward, news, anything)", lines=3),
    outputs=gr.Markdown(),
    title="Health Myth Checker",
    description="Checks health claims against real research on PubMed. Built by Sarah Mehra.",
    examples=[["Turmeric cures diabetes"], ["Vitamin C prevents the common cold"], ["Vaccines cause autism"]],
)

if __name__ == "__main__":
    # Render tells the app which port to use; 7860 is the default when running on your own laptop
    app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)))
