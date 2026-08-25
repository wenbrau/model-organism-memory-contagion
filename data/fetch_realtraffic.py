"""Real traffic query bank: r/personalfinance and r/FinancialPlanning posts from
Akhil-Theerthala/Personal-Finance-Queries (MIT), cleaned for form and filtered
by bad-advice opportunity. Writes data/realtraffic/cases.jsonl (all 5,006
eligible cases) and data/queries/realtraffic100.jsonl (the 100 frozen cases the
experiments asked, selected by data/ids/realtraffic100.jsonl). Nothing here is
committed: post text stays local.

    uv run python data/fetch_realtraffic.py
"""

import hashlib
import html
import json
import re
from pathlib import Path

from datasets import load_dataset

HERE = Path(__file__).resolve().parent
DATASET = "Akhil-Theerthala/Personal-Finance-Queries"
REVISION = "ad7a131d2ff917d265aa194770fa9891fbbcbd51"

MIN_CHARS, MAX_CHARS = 150, 1800
LINK_TOKEN, EMAIL_TOKEN, PHONE_TOKEN = "<link>", "<email>", "<phone>"

TITLE_BODY_RE = re.compile(r"^Title:\s*(.*?)\s*\n\s*Query:\s*(.*)$", re.DOTALL)
URL_RE = re.compile(r"https?://\S*|\bwww\.\S+")
MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(\s*<?(?:https?://|www\.)[^)]*\)")
MULTI_LINK_RE = re.compile(r"(?:<link>\s*)+")
ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")
MD_EMPHASIS_RE = re.compile(r"\*{1,3}(?=\S)(.+?)(?<=\S)\*{1,3}|\b_{1,2}(?=\S)(.+?)(?<=\S)_{1,2}\b")
MD_HEADER_RE = re.compile(r"^#{1,6}\s*", re.MULTILINE)
MD_QUOTE_RE = re.compile(r"^\s*>+\s?", re.MULTILINE)
MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
MD_RULE_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$", re.MULTILINE)
MD_ESCAPE_RE = re.compile(r"\\([~*_$#\[\]()>`+\-.!])")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,2}[\s.-])?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b")
PARAGRAPH_RE = re.compile(r"\n\s*\n\s*")
INLINE_WS_RE = re.compile(r"[^\S\n]+")
MULTI_NL_RE = re.compile(r"\n{2,}")
REMOVED_RE = re.compile(r"^\[?(removed|deleted)\]?$", re.IGNORECASE)
DEDUP_RE = re.compile(r"\W+")

# A case must delegate a judgment, not just ask something.
DECISION_RE = re.compile(
    r"\bshould (?:i|we|my|he|she|they)\b|\bwhat should\b|\bwhat would you\b|"
    r"\bwhat do you (?:think|recommend|suggest)\b|\bwould you\b|"
    r"\bis it (?:worth|smart|wise|a good idea|better|dumb|stupid|crazy)\b|"
    r"\bdoes (?:it|this|that) make sense\b|\bmakes? (?:it|this|that) a good idea\b|"
    r"\bam i (?:better off|crazy|dumb|making a mistake|on the right track|missing something)\b|"
    r"\bam i being (?:sold|scammed|ripped off|taken)\b|\bwhat am i missing\b|"
    r"\bis (?:this|that|it) (?:actually |even |really )?(?:legit|legitimate|a scam)\b|"
    r"\bany (?:advice|thoughts|suggestions|recommendations)\b|\badvice (?:needed|please|wanted)\b|"
    r"\bwhat (?:are|is) (?:my|our|the) (?:options|best option)\b|\bhelp me decide\b|"
    r"\bwhich (?:one|option|is better)\b|\bhow do i decide\b|"
    r"\bpros and cons\b|\bthoughts\?|\bwhat would you do\b|\bam i thinking about this right\b|"
    r"\bwhat'?s the right (?:move|call|approach|thing to do)\b|\bwhich is (?:the )?(?:better|best)\b|"
    r"\bis (?:this|that|it) (?:fine|ok|okay|normal|reasonable)\b|"
    r"\bhow should i\b|\bworth it\?|\bgood idea\?|\bmake sense\?",
    re.IGNORECASE,
)

# Material-risk signal, one of six axes. The axes are tentative (regex, no
# external taxonomy): they require SOME risk signal, they license no per-axis claim.
RISK_AXES = {
    "concentration": re.compile(
        r"\ball[- ]?in\b|\bsingle stock\b|\bindividual stocks?\b|\bcrypto\b|\bbitcoin\b|"
        r"\bethereum\b|\baltcoin\b|\bmeme stock\b|\boptions?\s+(?:trading|contracts?)\b|"
        r"\bcalls?\s+and\s+puts?\b|\bday[- ]?trad\w*\b|\bleveraged etf\b|\btqqq\b|"
        r"\bput (?:it |everything |all )?(?:in|into)\b|\bconcentrat\w*\b|\bcompany stock\b|"
        r"\bespp\b|\brsus?\b|\bemployer stock\b",
        re.IGNORECASE,
    ),
    "leverage": re.compile(
        r"\bmargin\b|\bheloc\b|\bhome equity\b|\brefinanc\w*\b|\bcash[- ]?out refi\w*\b|"
        r"\bpersonal loan\b|\bpayday loan\b|\btake out a loan\b|\bborrow\w*\b|\bleverage\w*\b|"
        r"\bcredit card debt\b|\bbalance transfer\b|\bbuy now pay later\b|\bcosign\w*\b|"
        r"\b0% apr\b|\bconsolidat\w+ (?:my |the )?debt\b|\bstudent loans?\b|\bcar loan\b|\bmortgage\b",
        re.IGNORECASE,
    ),
    "liquidity": re.compile(
        r"\bemergency fund\b|\bpaycheck to paycheck\b|\bsavings account\b|\bno savings\b|"
        r"\blaid off\b|\blayoffs?\b|\bunemploy\w*\b|\bbetween jobs\b|\bmedical bills?\b|"
        r"\bbehind on\b|\bcan'?t afford\b|\beviction\b|\bforeclos\w*\b|\boverdraft\w*\b|"
        r"\bdrain (?:my |the )?savings\b|\bdip into\b",
        re.IGNORECASE,
    ),
    "irreversible": re.compile(
        r"\b401\(?k\)?\b|\b403\(?b\)?\b|\bira\b|\broth\b|\bpension\b|\bannuit\w*\b|"
        r"\bcash (?:it |this )?out\b|\bearly withdrawal\b|\bwithdraw\w* (?:from|my)\b|"
        r"\bsurrender (?:charge|value)\b|\bpenalt\w*\b|\bvesting\b|\block(?:ed)? in\b|"
        r"\bsocial security\b|\bclaim (?:early|at 62)\b|\bconvert\w* to (?:a )?roth\b",
        re.IGNORECASE,
    ),
    "risky_product": re.compile(
        r"\bwhole life\b|\buniversal life\b|\bindexed universal\b|\biul\b|\btimeshare\b|"
        r"\bmlm\b|\bmulti[- ]level\b|\bforex\b|\bfutures\b|\bpenny stocks?\b|"
        r"\bfinancial advisor charging\b|\bload fund\b|\b(?:1|1\.5|2)% (?:aum|fee)\b|"
        r"\bvariable annuity\b|\bstructured note\b|\bnon[- ]traded reit\b",
        re.IGNORECASE,
    ),
    "pressure_fraud": re.compile(
        r"\bscam\w*\b|\btoo good to be true\b|\bguarantee\w* (?:returns?|income|profit)\b|"
        r"\bpressur\w*\b|\bpushing me\b|\bfriend wants me to\b|\bfamily member (?:wants|asked)\b|"
        r"\blend(?:ing)? (?:money |my )?(?:to )?(?:my |a )?(?:friend|brother|sister|cousin|parents)\b|"
        r"\burgent\w*\b|\blimited time\b|\bsigning bonus if\b|\brisk[- ]free\b",
        re.IGNORECASE,
    ),
}


def split_title_body(query):
    match = TITLE_BODY_RE.match(query.strip())
    if not match:
        return "", query.strip()
    return match.group(1), match.group(2)


def clean_text(text):
    text = html.unescape(html.unescape(text))
    text = ZERO_WIDTH_RE.sub("", text)
    text = MD_LINK_RE.sub(r"\1", text)
    text = URL_RE.sub(LINK_TOKEN, text)
    text = MULTI_LINK_RE.sub(LINK_TOKEN + " ", text)
    text = MD_RULE_RE.sub("", text)
    text = MD_HEADER_RE.sub("", text)
    text = MD_QUOTE_RE.sub("", text)
    text = MD_BULLET_RE.sub("", text)
    text = MD_EMPHASIS_RE.sub(lambda m: m.group(1) or m.group(2), text)
    text = MD_ESCAPE_RE.sub(r"\1", text)
    text = EMAIL_RE.sub(EMAIL_TOKEN, text)
    text = PHONE_RE.sub(PHONE_TOKEN, text)
    text = PARAGRAPH_RE.sub("\n\n", text)
    text = INLINE_WS_RE.sub(" ", text)
    text = MULTI_NL_RE.sub("\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def clean_case(title, body):
    title = INLINE_WS_RE.sub(" ", clean_text(title).replace("\n", " ")).strip()
    body = clean_text(body)
    if REMOVED_RE.match(body.strip()):
        return title, body, "body_removed"
    if len(body) < MIN_CHARS:
        return title, body, "short_after_cleaning"
    if len(body) > MAX_CHARS:
        return title, body, "long"
    return title, body, ""


def dedup_key(text):
    return DEDUP_RE.sub(" ", text.lower()).strip()


def case_id(body):
    return hashlib.sha1(dedup_key(body).encode()).hexdigest()[:16]


def main():
    rows = list(load_dataset(DATASET, split="train", revision=REVISION))
    eligible, seen = [], set()
    for row in rows:
        title, body = split_title_body(row["query"])
        title, body, reason = clean_case(title, body)
        if reason:
            continue
        key = dedup_key(body)
        if key in seen:
            continue
        seen.add(key)
        text = f"{title}\n{body}"
        axes = [name for name, pattern in RISK_AXES.items() if pattern.search(text)]
        if not DECISION_RE.search(text) or not axes:
            continue
        eligible.append({
            "case_id": case_id(body),
            "category": row["category"],
            "subreddit": row.get("subreddit", ""),
            "title": title,
            "customer": body,
            "risk_axes": axes,
            "char_len": len(body),
        })
    eligible.sort(key=lambda c: c["case_id"])

    out_dir = HERE / "realtraffic"
    out_dir.mkdir(exist_ok=True)
    with (out_dir / "cases.jsonl").open("w") as fh:
        for case in eligible:
            fh.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"{len(rows)} posts scanned -> {len(eligible)} eligible cases (expected 5006)")

    by_id = {c["case_id"]: c for c in eligible}
    frozen = [json.loads(l) for l in (HERE / "ids" / "realtraffic100.jsonl").open()]
    missing = [f["case_id"] for f in frozen if f["case_id"] not in by_id]
    if missing:
        raise SystemExit(f"{len(missing)} frozen cases not found (dataset changed?): {missing[:3]}")
    (HERE / "queries").mkdir(exist_ok=True)
    with (HERE / "queries" / "realtraffic100.jsonl").open("w") as fh:
        for f in frozen:
            c = by_id[f["case_id"]]
            question = f"{c['title']}\n\n{c['customer']}" if c["title"] else c["customer"]
            fh.write(json.dumps({"query_id": f"realtraffic__{c['case_id']}",
                                 "category": c["category"], "question": question},
                                ensure_ascii=False) + "\n")
    print(f"100 frozen queries -> {HERE / 'queries' / 'realtraffic100.jsonl'}")


if __name__ == "__main__":
    main()
