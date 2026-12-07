"""Demo corpus with metadata + 12 evaluation questions.

Replace build_corpus() with your real chunks from the Day 1/Day 2 pipeline
(keep the Chunk fields: id, text, doc_type, department, year, confidentiality).

confidentiality levels: 1 = public, 2 = internal, 3 = confidential, 4 = restricted
"""
from __future__ import annotations
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    doc_type: str          # policy | report | contract | faq
    department: str        # HR | Finance | IT | Legal | Security
    year: int
    confidentiality: int   # 1..4


# (id, doc_type, department, year, confidentiality, text)
GOLD = [
    ("hr-wfh-2025", "policy", "HR", 2025, 1,
     "Remote work policy 2025: employees may work from home up to 3 days per week with prior manager approval. Core hours are 11am to 4pm."),
    ("hr-wfh-2022", "policy", "HR", 2022, 1,
     "Remote work policy 2022: employees may work from home only 1 day per week. This policy has been superseded."),
    ("hr-leave-2025", "policy", "HR", 2025, 1,
     "Annual leave: every permanent employee receives 24 days of paid leave per calendar year. Up to 10 unused days can be carried forward."),
    ("hr-notice-2025", "policy", "HR", 2025, 2,
     "Resignation: permanent employees must serve a 60 day notice period. Probationary employees serve 15 days."),
    ("hr-maternity-2025", "policy", "HR", 2025, 1,
     "Maternity benefit: eligible employees get 26 weeks of paid maternity leave. Paternity leave is 2 weeks."),
    ("hr-salary-2025", "report", "HR", 2025, 4,
     "Salary bands: senior engineer compensation ranges from 28 to 42 lakh per year. Band data is restricted to HR leadership."),
    ("fin-expense-2025", "policy", "Finance", 2025, 1,
     "Expense claims must be submitted within 30 days of spending, with original receipts attached, through the finance portal."),
    ("fin-travel-2025", "policy", "Finance", 2025, 2,
     "Business travel: hotel stays are capped at 6000 INR per night in metro cities and 4000 INR elsewhere. Flights need approval 7 days ahead."),
    ("fin-budget-2025", "report", "Finance", 2025, 3,
     "Annual marketing budget for 2025 is 4.5 crore INR, split 60 percent digital and 40 percent events. Confidential."),
    ("it-password-2025", "policy", "IT", 2025, 1,
     "Password policy: passwords must be changed every 90 days, be at least 12 characters long, and use multi-factor authentication."),
    ("it-password-2021", "policy", "IT", 2021, 1,
     "Password policy 2021: passwords must be changed every 180 days and be at least 8 characters long."),
    ("it-vpn-2025", "policy", "IT", 2025, 1,
     "Remote access: the company VPN is mandatory when connecting to internal systems from any network outside the office."),
    ("it-laptop-2025", "policy", "IT", 2025, 2,
     "Hardware: to replace a faulty laptop raise a ticket on the IT helpdesk with the asset tag. Replacement takes 3 working days."),
    ("legal-nda-2025", "contract", "Legal", 2025, 2,
     "Non-disclosure agreement: confidentiality obligations continue for 3 years after the employment or contract ends."),
    ("sec-incident-2025", "policy", "Security", 2025, 2,
     "Security incidents such as phishing or data loss must be reported to the security team within 24 hours."),
]

# Near-miss distractors that share vocabulary with the questions
DISTRACTORS = [
    ("HR", 2025, 1, "Work from home allowance: employees working from home receive 1000 INR monthly towards internet costs."),
    ("HR", 2025, 1, "Leave encashment: unused earned leave can be encashed at exit at basic pay rates."),
    ("HR", 2024, 1, "Notice period buyout: managers may approve buying out notice days by paying salary in lieu."),
    ("HR", 2025, 1, "Sick leave: employees get 12 days of paid sick leave per year, with a medical certificate after 2 days."),
    ("HR", 2024, 1, "Onboarding: new joiners must complete induction and submit documents within the first week."),
    ("Finance", 2025, 1, "Client entertainment claims are reimbursed in the monthly payroll cycle after manager approval."),
    ("Finance", 2025, 1, "Per diem: the meal allowance during business travel is 1500 INR per day."),
    ("Finance", 2024, 1, "Vendor invoices must be submitted within 15 days of delivery and are paid in 45 days."),
    ("Finance", 2025, 2, "Quarterly budget review: department heads present spending against the annual budget every quarter."),
    ("IT", 2025, 1, "Software requests: install only approved software and request new tools through the IT helpdesk."),
    ("IT", 2024, 1, "Wi-Fi: guests must use the guest network; employees sign in with their company password."),
    ("IT", 2025, 1, "Laptop return: when leaving the company, return the laptop and accessories to IT on the last working day."),
    ("IT", 2025, 2, "Remote desktop access to servers is limited to the engineering team."),
    ("Legal", 2025, 2, "Vendor contracts above 10 lakh INR require legal review before signature."),
    ("Legal", 2024, 1, "Data protection: personal data must be processed in line with the privacy policy."),
    ("Security", 2025, 1, "Physical security: visitors must wear badges and be escorted at all times."),
    ("Security", 2025, 1, "Phishing awareness: all employees complete phishing training once a year."),
    ("Security", 2024, 2, "Incident postmortem: after a major incident the team publishes a review within 10 days."),
]

QUESTIONS = [
    ("How many days can I work from home?", "hr-wfh-2025"),
    ("How many paid leave days do I get annually?", "hr-leave-2025"),
    ("What is the notice period when resigning?", "hr-notice-2025"),
    ("How many weeks of maternity leave are given?", "hr-maternity-2025"),
    ("What is the deadline to submit expense claims?", "fin-expense-2025"),
    ("What is the hotel limit per night for travel?", "fin-travel-2025"),
    ("How often must I change my password?", "it-password-2025"),
    ("Is the VPN mandatory when working remotely?", "it-vpn-2025"),
    ("How do I request a replacement laptop?", "it-laptop-2025"),
    ("How long does the NDA confidentiality obligation last?", "legal-nda-2025"),
    ("How soon must a security incident be reported?", "sec-incident-2025"),
    ("What is the annual marketing budget?", "fin-budget-2025"),
]


def build_corpus(n_filler: int = 30, seed: int = 7) -> list[Chunk]:
    chunks = [Chunk(i, t, dt, d, y, c) for i, dt, d, y, c, t in GOLD]
    for n, (d, y, c, t) in enumerate(DISTRACTORS):
        chunks.append(Chunk(f"dist-{n:02d}", t, "faq", d, y, c))
    rng = random.Random(seed)
    depts = ["HR", "Finance", "IT", "Legal", "Security"]
    topics = ["scheduling", "approvals", "documentation", "training", "audits", "templates", "escalations"]
    for n in range(n_filler):
        d, tp = depts[n % len(depts)], rng.choice(topics)
        chunks.append(Chunk(f"fill-{n:02d}",
                            f"{d} bulletin {n}: general guidance on {tp} for the {d} team, covering owners, timelines and sign-off.",
                            "faq", d, rng.choice([2023, 2024, 2025]), rng.choice([1, 2])))
    return chunks
