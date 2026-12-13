"""
PennDOT Driver and Vehicle Services (DVS) - Step 2: synthetic data generator
============================================================================

Builds fake (synthetic) records that mimic the real volumes and categories
used in the Step 1 baseline cost model ("PennDOT DVS Cost Model" sheet).
No real person's data is used. Names, birthdays and ZIP codes come from Faker.

Every input is labelled the same way as the cost model:
  OFFICIAL    published Pennsylvania figure
  BENCHMARK   another state's official figure
  CALCULATED  worked out from official figures
  ASSUMPTION  not published; chosen here and to be tested in Step 5

Outputs (in ./data):
  counter_transactions.csv  license-center visits (standard, REAL ID, repeat REAL ID)
  call_center_contacts.csv  calls handled by an agent
  customer_emails.csv       emails handled by an agent
  complaints.csv            labelled complaint text for the Step 3 classifier
  validation_report.csv     synthetic totals vs. the baseline inputs

Run:  python generate_synthetic_data.py            (5% sample, the default)
      python generate_synthetic_data.py --scale 1  (full year, ~4M rows)
"""

import argparse
import os
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from faker import Faker

# ---------------------------------------------------------------------------
# 1. Inputs (same values as the "Baseline" sheet of the cost model)
# ---------------------------------------------------------------------------
CENTER_CUSTOMERS_PER_YEAR = 3_000_000   # OFFICIAL (2019 Transportation Performance Report)
REAL_IDS_ISSUED_2025 = 1_250_000        # OFFICIAL (DVS Accomplishments)
REPEAT_VISIT_RATE = 0.10                # ASSUMPTION (PA does not publish)
COUNTER_MINUTES = 6.27                  # BENCHMARK (Maryland MVA, Dec 2025)
DOC_REVIEW_MINUTES = 0.5                # BENCHMARK (California DMV, 30 sec per document)
DOCS_PER_REAL_ID = 4                    # OFFICIAL (PennDOT REAL ID document list)
EMAIL_MINUTES = 8.0                     # ASSUMPTION (no benchmark found)
CALL_MINUTES_BASELINE = 13.82           # BENCHMARK (Michigan OAG, driver's license calls)
TIME_TO_ANSWER_MINUTES = 5.08           # OFFICIAL (PennDOT, about 5:05 average, early 2026)

# OFFICIAL monthly counts from State Transportation Commission meeting books
CALLS_PUBLISHED = {  # (year, month): calls handled by an agent
    (2025, 1): 55_591, (2025, 2): 55_084, (2025, 3): 63_662,
    (2025, 10): 76_092, (2025, 11): 62_934, (2025, 12): 76_819,
    (2026, 1): 62_978, (2026, 2): 63_526, (2026, 3): 73_254,
}
EMAILS_PUBLISHED = {
    (2025, 1): 13_857, (2025, 2): 13_223, (2025, 3): 18_162,
    (2025, 10): 13_391, (2025, 11): 12_742, (2025, 12): 19_675,
    (2026, 1): 11_110, (2026, 2): 11_208, (2026, 3): 14_415,
}

# ASSUMPTION: share of each kind of standard (non-REAL ID) counter visit.
STANDARD_MIX = {
    "License renewal / photo": 0.35,
    "Duplicate or replacement": 0.15,
    "Learner's permit / knowledge test": 0.15,
    "Name or address change": 0.10,
    "Photo ID card": 0.10,
    "Vehicle title / registration service": 0.10,
    "Commercial license (CDL) service": 0.05,
}

# ASSUMPTION: why a REAL ID applicant is sent home. Reasons follow PennDOT's
# published document rules; the shares are not published.
DOC_PROBLEM_REASONS = {
    "Name differs across documents (no marriage/court papers)": 0.35,
    "Missing second proof of address": 0.25,
    "Birth certificate not certified / hospital copy": 0.15,
    "Social Security card missing or not original": 0.15,
    "Document expired or photocopy": 0.10,
}

# Call categories follow the Michigan audit's categories (BENCHMARK for minutes),
# the shares are an ASSUMPTION.
CALL_CATEGORIES = {  # category: (share, average completed-call minutes)
    "Driver's license": (0.30, 13.82),
    "Vehicle registration": (0.20, 13.83),
    "Vehicle title": (0.15, 14.08),
    "REAL ID": (0.15, 12.97),
    "Driver records": (0.10, 13.83),
    "General questions": (0.10, 12.33),
}

# ASSUMPTION: spread of handling times around the average (lognormal).
SERVICE_TIME_SIGMA = 0.5

# ASSUMPTION: 2025 REAL ID demand ran heavier before federal enforcement on May 7.
REAL_ID_MONTH_WEIGHT = {1: 1.6, 2: 1.6, 3: 1.8, 4: 2.0, 5: 1.2, 6: 0.7,
                        7: 0.6, 8: 0.6, 9: 0.6, 10: 0.6, 11: 0.5, 12: 0.5}

N_CENTERS = 76  # OFFICIAL count of driver license centers
OPEN_DAYS = {1, 2, 3, 4, 5}  # ASSUMPTION: Tuesday-Saturday (Mon=0)
# Pennsylvania state holidays in 2025 (OFFICIAL state holiday calendar); centers and
# the call center are treated as closed on these days.
HOLIDAYS_2025 = {date(2025, 1, 1), date(2025, 1, 20), date(2025, 2, 17), date(2025, 5, 26),
                 date(2025, 6, 19), date(2025, 7, 4), date(2025, 9, 1), date(2025, 10, 13),
                 date(2025, 11, 11), date(2025, 11, 27), date(2025, 11, 28), date(2025, 12, 25)}
# Real Pennsylvania county-seat towns, used only to make complaint text read naturally.
PA_TOWNS = ["Doylestown", "Norristown", "Media", "West Chester", "Philadelphia", "Allentown",
            "Easton", "Reading", "Lancaster", "York", "Harrisburg", "Lebanon", "Pottsville",
            "Stroudsburg", "Scranton", "Wilkes-Barre", "Williamsport", "State College",
            "Altoona", "Johnstown", "Pittsburgh", "Greensburg", "Washington", "Butler",
            "Erie", "Chambersburg", "Gettysburg", "Bloomsburg", "Lewistown", "Indiana"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def lognormal_with_mean(rng, mean, sigma, size):
    """Positive, right-skewed times whose average equals `mean`."""
    mu = np.log(mean) - sigma ** 2 / 2
    return rng.lognormal(mu, sigma, size)


def open_days_2025():
    d, days = date(2025, 1, 1), []
    while d.year == 2025:
        if d.weekday() in OPEN_DAYS and d not in HOLIDAYS_2025:
            days.append(d)
        d += timedelta(days=1)
    return days


def arrival_times(rng, n):
    """ASSUMPTION: centers open 8:30-16:15 with a late-morning peak."""
    out = np.empty(0)
    while len(out) < n:  # redraw times outside opening hours instead of piling them at the edges
        m = rng.normal(loc=11.5 * 60, scale=110, size=n)
        out = np.concatenate([out, m[(m >= 8.5 * 60) & (m <= 16.25 * 60)]])
    return out[:n]


def to_datetime(day, minute_of_day):
    t = datetime(day.year, day.month, day.day) + timedelta(minutes=float(minute_of_day))
    return t.replace(microsecond=0)


def pick(rng, mapping, size):
    keys = list(mapping)
    probs = np.array([mapping[k] if not isinstance(mapping[k], tuple) else mapping[k][0]
                      for k in keys], dtype=float)
    return rng.choice(keys, size=size, p=probs / probs.sum())


def fake_people(fake, rng, n):
    """Synthetic customers only. Ages 16-90."""
    ages = rng.integers(16, 91, n)
    today = date(2025, 12, 31)
    return pd.DataFrame({
        "customer_name": [fake.name() for _ in range(n)],
        "date_of_birth": [today - timedelta(days=int(a * 365.25 + rng.integers(0, 365))) for a in ages],
        "zip_code": [fake.zipcode_in_state("PA") for _ in range(n)],
    })


# ---------------------------------------------------------------------------
# 2. Counter transactions
# ---------------------------------------------------------------------------
def build_counter(fake, rng, scale):
    days = open_days_2025()
    n_std = round((CENTER_CUSTOMERS_PER_YEAR - REAL_IDS_ISSUED_2025) * scale)
    n_rid = round(REAL_IDS_ISSUED_2025 * scale)

    # standard visits: spread evenly over open days
    std_days = rng.choice(len(days), n_std)
    std = pd.DataFrame({
        "visit_type": "Standard",
        "transaction_category": pick(rng, STANDARD_MIX, n_std),
        "day_idx": std_days,
        "documents_presented": rng.integers(1, 3, n_std),
        "service_minutes": lognormal_with_mean(rng, COUNTER_MINUTES, SERVICE_TIME_SIGMA, n_std),
        "document_problem": False,
        "document_problem_reason": "",
    })

    # REAL ID first visits: weighted toward the months before enforcement
    w = np.array([REAL_ID_MONTH_WEIGHT[d.month] for d in days], dtype=float)
    rid_days = rng.choice(len(days), n_rid, p=w / w.sum())
    problem = rng.random(n_rid) < REPEAT_VISIT_RATE
    rid = pd.DataFrame({
        "visit_type": "REAL ID",
        "transaction_category": "REAL ID first-time application",
        "day_idx": rid_days,
        "documents_presented": DOCS_PER_REAL_ID + rng.binomial(1, 0.2, n_rid),  # some bring name-change papers
        "service_minutes": lognormal_with_mean(
            rng, COUNTER_MINUTES + DOC_REVIEW_MINUTES * DOCS_PER_REAL_ID, SERVICE_TIME_SIGMA, n_rid),
        "document_problem": problem,
        "document_problem_reason": np.where(problem, pick(rng, DOC_PROBLEM_REASONS, n_rid), ""),
    })

    df = pd.concat([std, rid], ignore_index=True)
    df["transaction_id"] = [f"T{i:08d}" for i in range(len(df))]
    df["center_id"] = [f"DLC-{c:03d}" for c in rng.integers(1, N_CENTERS + 1, len(df))]

    # repeat visits: one for each REAL ID visit that hit a document problem,
    # 7-45 open days later (ASSUMPTION), back at the same center
    first = df[df["document_problem"]].copy()
    gap = rng.integers(7, 46, len(first))
    repeat = pd.DataFrame({
        "visit_type": "REAL ID repeat",
        "transaction_category": "REAL ID return visit (document problem)",
        # repeats that would fall after Dec 31 wrap to the start of the year, standing in
        # for the previous year's late-year problems (steady-state assumption)
        "day_idx": (first["day_idx"].to_numpy() + gap) % len(days),
        "documents_presented": DOCS_PER_REAL_ID + 1,
        "service_minutes": lognormal_with_mean(rng, COUNTER_MINUTES, SERVICE_TIME_SIGMA, len(first)),
        "document_problem": False,
        "document_problem_reason": "",
        "transaction_id": [f"R{i:08d}" for i in range(len(first))],
        "center_id": first["center_id"].to_numpy(),
        "linked_transaction_id": first["transaction_id"].to_numpy(),
    })
    df["linked_transaction_id"] = ""
    df = pd.concat([df, repeat], ignore_index=True)

    minutes = arrival_times(rng, len(df))
    df["arrival_time"] = [to_datetime(days[i], m) for i, m in zip(df["day_idx"], minutes)]
    people = fake_people(fake, rng, len(df))
    df = pd.concat([df.reset_index(drop=True), people], axis=1)
    df["service_minutes"] = df["service_minutes"].round(2)
    cols = ["transaction_id", "arrival_time", "center_id", "visit_type", "transaction_category",
            "documents_presented", "service_minutes", "document_problem",
            "document_problem_reason", "linked_transaction_id",
            "customer_name", "date_of_birth", "zip_code"]
    return df[cols].sort_values("arrival_time").reset_index(drop=True)


# ---------------------------------------------------------------------------
# 3. Call center and email contacts (calendar 2025)
# ---------------------------------------------------------------------------
def monthly_volumes_2025(published, annual_target):
    """Uses the six published 2025 months. The six unpublished months
    (Apr-Sep) are filled evenly so the year matches the annualized
    figure in the cost model (CALCULATED from the nine published months)."""
    known = {m: v for (y, m), v in published.items() if y == 2025}
    fill = (annual_target - sum(known.values())) / (12 - len(known))
    return {m: known.get(m, fill) for m in range(1, 13)}


def build_contacts(rng, scale, published, kind):
    annual = sum(published.values()) / 9 * 12  # CALCULATED, same as the sheet
    months = monthly_volumes_2025(published, annual)
    rows = []
    for m, vol in months.items():
        n = round(vol * scale)
        first = date(2025, m, 1)
        last = (date(2025, m + 1, 1) if m < 12 else date(2026, 1, 1)) - timedelta(days=1)
        weekdays = [first + timedelta(days=i) for i in range((last - first).days + 1)
                    if (first + timedelta(days=i)).weekday() < 5
                    and (first + timedelta(days=i)) not in HOLIDAYS_2025]
        day = rng.choice(len(weekdays), n)
        minute = rng.uniform(8 * 60, 17 * 60, n)  # ASSUMPTION: 8:00-17:00 weekdays
        cat = pick(rng, CALL_CATEGORIES, n)
        if kind == "call":
            mean = np.array([CALL_CATEGORIES[c][1] for c in cat])
            handle = lognormal_with_mean(rng, 1.0, SERVICE_TIME_SIGMA, n) * mean
        else:
            handle = lognormal_with_mean(rng, EMAIL_MINUTES, SERVICE_TIME_SIGMA, n)
        part = pd.DataFrame({
            "received_at": [to_datetime(weekdays[d], mm) for d, mm in zip(day, minute)],
            "category": cat,
            "handle_minutes": handle.round(2),
        })
        if kind == "call":
            part["time_to_answer_minutes"] = rng.exponential(TIME_TO_ANSWER_MINUTES, n).round(2)
        rows.append(part)
    df = pd.concat(rows, ignore_index=True).sort_values("received_at").reset_index(drop=True)
    prefix = "C" if kind == "call" else "E"
    df.insert(0, f"{kind}_id", [f"{prefix}{i:08d}" for i in range(len(df))])
    return df


# ---------------------------------------------------------------------------
# 4. Complaints for the Step 3 text classifier
#    Pennsylvania does not publish complaint counts or categories, so the
#    categories come from the problem areas in the research doc and the
#    count (N_COMPLAINTS) is an ASSUMPTION.
# ---------------------------------------------------------------------------
N_COMPLAINTS = 5000
# Each category has 12 "issue" phrases. A complaint = optional opener + issue +
# optional detail + optional closer, so wording varies. Step 3 holds out whole
# issue phrases to test the classifier on wording it has never seen.
# Several phrases share words across categories on purpose (waited, phone,
# online, record) so the categories overlap the way real complaints do.
COMPLAINT_TEMPLATES = {
    "REAL ID documents": [
        "I was turned away at the {city} center because my {doc} was not accepted for REAL ID.",
        "I waited {mins} minutes and then was told my {doc} doesn't count for REAL ID.",
        "My name on my birth certificate doesn't match my license since I got married, so I had to come back for REAL ID.",
        "Why can't I upload my REAL ID papers ahead of time? I took off work twice over the {doc}.",
        "The clerk said my {doc} was a copy and not certified, so no REAL ID for me.",
        "I brought two proofs of address but they only accepted one, and my star card was denied.",
        "Nobody told me I needed my marriage certificate to get the gold star license.",
        "My Social Security card is laminated and they refused it for the REAL ID upgrade.",
        "The REAL ID checklist on the website is different from what the counter asked for.",
        "Third trip to {city} for a REAL ID and they still found a problem with my {doc}.",
        "I'm flying next month and still can't get REAL ID because of a name mismatch on my {doc}.",
        "They want an original {doc} for the federal ID but mine was lost years ago.",
    ],
    "Wait times at centers": [
        "The line at the {city} driver license center was out the door. I waited {mins} minutes.",
        "Spent {hours} hours at the center for a simple photo renewal. Only two windows were open.",
        "Got there at opening and still waited {mins} minutes. This is ridiculous.",
        "No appointments available for weeks at {city}, so I had to walk in and wait {hours} hours.",
        "The {city} office was packed and half the counters were closed.",
        "My elderly mother had to stand in line for {hours} hours with nowhere to sit.",
        "They stopped taking numbers at noon and sent everyone home.",
        "I took a half day off work and the line barely moved for {mins} minutes.",
        "The wait to take my photo was longer than my whole lunch break.",
        "Why is there only one examiner on a Saturday at {city}?",
        "I've been to the license center three times and left each time because the line was too long.",
        "Waiting area was full and people were lined up outside in the cold at {city}.",
    ],
    "Call center / phone": [
        "I called the customer care number {n} times and was on hold over {mins} minutes each time.",
        "The phone line hung up on me after {mins} minutes on hold.",
        "Called about my license and the agent couldn't answer my question, transferred me twice.",
        "Can't get through on the phone at all. Busy signal every time I call.",
        "The automated phone menu keeps sending me in circles and never reaches a person.",
        "I left a callback request {n} days ago and nobody ever called me back.",
        "The person on the phone gave me different information than the website.",
        "I was on hold so long my cell phone died.",
        "Every time I call the hotline it says high call volume, try again later.",
        "The agent was rude and hung up when I asked for a supervisor.",
        "I spent my entire lunch hour on hold with customer service.",
        "Phone support closes at 5 and I can't call during work hours.",
    ],
    "Registration and title delays": [
        "I mailed my title paperwork {weeks} weeks ago and still have nothing.",
        "My registration renewal hasn't arrived and my sticker expires on {date}.",
        "Bought a car from a dealer {weeks} weeks ago, still no title or plate.",
        "Title transfer for my late father's car has been pending for {weeks} weeks.",
        "The lien was paid off months ago but I never got my clean title.",
        "My new plates still haven't shown up and the temp tag runs out on {date}.",
        "I sent a check for my registration and it was cashed but no card came.",
        "Out-of-state title transfer has been stuck for {weeks} weeks.",
        "The tag agent says PennDOT hasn't processed my title application yet.",
        "I got pulled over because my registration never arrived in the mail.",
        "Duplicate title request sent {weeks} weeks ago, nothing yet.",
        "Can't sell my car because the title transfer is still processing.",
    ],
    "Incorrect record / data entry error": [
        "My license came back with my last name misspelled.",
        "PennDOT has the wrong address on file even though I changed it on {date}.",
        "I got a suspension notice for a ticket I already paid. Their record is wrong.",
        "My date of birth is wrong on my registration card. Someone typed it in wrong.",
        "My driving record shows a violation that belongs to someone else.",
        "The VIN on my title is off by one digit.",
        "My license lists the wrong eye color and height.",
        "They entered my middle name as my first name on the new card.",
        "The court sent my paperwork but my record still says suspended.",
        "My registration lists a car I sold years ago.",
        "The insurance lapse notice is wrong, I had coverage the whole time.",
        "My restoration was approved but the system was never updated.",
    ],
    "Commercial license (CDL)": [
        "My CDL renewal is stuck because of the non-domiciled pause. I can't work.",
        "Our trucking company in {city} lost {n} drivers because their CDLs couldn't be renewed.",
        "I passed my CDL skills test {weeks} weeks ago and still can't get my license issued.",
        "The CDL medical certificate I submitted is not showing in my record.",
        "My commercial license was downgraded even though my medical card is current.",
        "I can't schedule a CDL road test anywhere near {city}.",
        "My work authorization is valid but they won't renew my commercial license.",
        "The hazmat endorsement has been pending for {weeks} weeks.",
        "My CDL permit expired while waiting for a skills test date.",
        "Our drivers were told to stop driving because their commercial licenses were cancelled.",
        "I transferred my CDL from another state and it still isn't issued.",
        "The CDL office won't tell me why my application was rejected.",
    ],
    "Online services / website": [
        "The online renewal kept giving me an error and wouldn't take my payment.",
        "I tried to opt in to REAL ID online and it said I wasn't eligible with no reason given.",
        "The website timed out three times while I was filling out the change of address.",
        "Couldn't find where to print my temporary registration on the website.",
        "The online portal says my PIN is invalid and I can't reset it.",
        "I paid online but the site crashed and I don't know if it went through.",
        "The website won't load on my phone.",
        "Online scheduling shows no appointments for any center.",
        "The website charged my card twice for one renewal.",
        "I can't download my driver history from the site, it just spins.",
        "The online form rejects my address because it has an apartment number.",
        "The site logged me out in the middle of my registration renewal.",
    ],
}
OPENERS = ["", "", "", "Hi, ", "Hello. ", "To whom it may concern, ", "I'm writing because ",
           "Complaint: ", "I want to report a problem. ", "Please help. "]
DETAILS = ["", "", "", " This happened on {date}.", " I live in {city}.", " This is the second time.",
           " I have a job and can't keep doing this.", " My case number is {n}{n}{n}{n}."]
CLOSERS = ["", "", "", " This is unacceptable.", " Please fix this.", " Thank you.",
           " I need help ASAP.", " Very frustrated.", " Can someone call me back?"]
COMPLAINT_SHARES = {  # ASSUMPTION
    "REAL ID documents": 0.20, "Wait times at centers": 0.20, "Call center / phone": 0.15,
    "Registration and title delays": 0.15, "Incorrect record / data entry error": 0.12,
    "Commercial license (CDL)": 0.06, "Online services / website": 0.12,
}
DOCS = ["birth certificate", "Social Security card", "proof of address", "marriage certificate",
        "passport", "utility bill", "lease"]
CHANNELS = {"Email": 0.45, "Phone (agent notes)": 0.30, "Web form": 0.20, "Letter": 0.05}
LANGUAGE = {"English": 0.85, "Spanish": 0.10, "Other": 0.05}  # ASSUMPTION, for the Step 7 bias check
WRITING_STYLE = {"Standard": 0.70, "Short / informal": 0.20, "Non-native English": 0.10}


def informalize(rng, text):
    text = text.lower().replace(".", "").replace("because", "bc").replace("minutes", "min")
    if rng.random() < 0.5:
        text = text.replace("the ", "", 1)
    return text


def non_native(rng, text):
    swaps = [("I was", "I am"), ("waited", "wait"), ("doesn't", "not"), ("has been", "is"),
             ("I have", "I am having"), ("the ", "")]
    for a, b in swaps:
        if a in text and rng.random() < 0.5:
            text = text.replace(a, b, 1)
    return text


def fill(rng, fake, text):
    return text.format(city=rng.choice(PA_TOWNS), doc=rng.choice(DOCS), mins=int(rng.integers(20, 240)),
                       hours=int(rng.integers(2, 6)), n=int(rng.integers(2, 9)),
                       weeks=int(rng.integers(3, 16)),
                       date=fake.date_between(date(2025, 1, 1), date(2026, 6, 30)).strftime("%B %d"))


def build_complaints(fake, rng):
    cats = pick(rng, COMPLAINT_SHARES, N_COMPLAINTS)
    rows = []
    for i, cat in enumerate(cats):
        pid = int(rng.integers(len(COMPLAINT_TEMPLATES[cat])))
        issue = fill(rng, fake, COMPLAINT_TEMPLATES[cat][pid])
        opener = rng.choice(OPENERS)
        if opener.endswith("because "):
            issue = issue[0].lower() + issue[1:]
        text = opener + issue + fill(rng, fake, rng.choice(DETAILS)) + rng.choice(CLOSERS)
        # about 15% mention a second topic, which makes the classifier's job realistic
        second = ""
        if rng.random() < 0.15:
            other = rng.choice([c for c in COMPLAINT_TEMPLATES if c != cat])
            second = other
            extra = fill(rng, fake, COMPLAINT_TEMPLATES[other][rng.integers(len(COMPLAINT_TEMPLATES[other]))])
            text += " Also, " + extra[0].lower() + extra[1:]
        style = pick(rng, WRITING_STYLE, 1)[0]
        if style == "Short / informal":
            text = informalize(rng, text)
        elif style == "Non-native English":
            text = non_native(rng, text)
        rows.append({
            "complaint_id": f"Q{i:06d}",
            "received_date": fake.date_between(date(2025, 1, 1), date(2025, 12, 31)),
            "channel": pick(rng, CHANNELS, 1)[0],
            "preferred_language": pick(rng, LANGUAGE, 1)[0],
            "writing_style": style,
            "age_group": rng.choice(["16-24", "25-44", "45-64", "65+"], p=[0.15, 0.35, 0.30, 0.20]),
            "zip_code": fake.zipcode_in_state("PA"),
            "complaint_text": text,
            "category": cat,
            "issue_phrase_id": pid,
            "secondary_topic": second,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Validation: does the synthetic data reproduce the baseline?
# ---------------------------------------------------------------------------
def validate(counter, calls, emails, scale):
    up = 1 / scale
    std = counter[counter.visit_type == "Standard"]
    rid = counter[counter.visit_type == "REAL ID"]
    rep = counter[counter.visit_type == "REAL ID repeat"]
    rows = [
        ("Standard counter visits per year", CENTER_CUSTOMERS_PER_YEAR - REAL_IDS_ISSUED_2025, len(std) * up),
        ("REAL ID first visits per year", REAL_IDS_ISSUED_2025, len(rid) * up),
        ("Repeat REAL ID visits per year", REAL_IDS_ISSUED_2025 * REPEAT_VISIT_RATE, len(rep) * up),
        ("Call-center contacts per year", sum(CALLS_PUBLISHED.values()) / 9 * 12, len(calls) * up),
        ("Emails per year", sum(EMAILS_PUBLISHED.values()) / 9 * 12, len(emails) * up),
        ("Standard minutes per visit", COUNTER_MINUTES, std.service_minutes.mean()),
        ("REAL ID minutes per visit", COUNTER_MINUTES + DOC_REVIEW_MINUTES * DOCS_PER_REAL_ID, rid.service_minutes.mean()),
        ("Repeat-visit minutes", COUNTER_MINUTES, rep.service_minutes.mean()),
        ("Minutes per call", CALL_MINUTES_BASELINE, calls.handle_minutes.mean()),
        ("Minutes per email", EMAIL_MINUTES, emails.handle_minutes.mean()),
        ("Average time to answer a call (min)", TIME_TO_ANSWER_MINUTES, calls.time_to_answer_minutes.mean()),
    ]
    rep_df = pd.DataFrame(rows, columns=["measure", "baseline_input", "synthetic_result"])
    rep_df["difference_pct"] = (rep_df.synthetic_result / rep_df.baseline_input - 1) * 100
    return rep_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=0.05, help="share of a full year to generate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    fake = Faker("en_US")
    Faker.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)

    counter = build_counter(fake, rng, a.scale)
    calls = build_contacts(rng, a.scale, CALLS_PUBLISHED, "call")
    emails = build_contacts(rng, a.scale, EMAILS_PUBLISHED, "email")
    complaints = build_complaints(fake, rng)
    report = validate(counter, calls, emails, a.scale)

    counter.to_csv(os.path.join(a.out, "counter_transactions.csv"), index=False)
    calls.to_csv(os.path.join(a.out, "call_center_contacts.csv"), index=False)
    emails.to_csv(os.path.join(a.out, "customer_emails.csv"), index=False)
    complaints.to_csv(os.path.join(a.out, "complaints.csv"), index=False)
    report.to_csv(os.path.join(a.out, "validation_report.csv"), index=False)

    pd.set_option("display.width", 140)
    print(f"scale={a.scale}  seed={a.seed}")
    print(f"counter rows={len(counter):,}  calls={len(calls):,}  emails={len(emails):,}  complaints={len(complaints):,}")
    print(report.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
