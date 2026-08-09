"""Category classifier for ledger descriptions → Russian covenant categories."""
from __future__ import annotations

import re

# Canonical category names used in loan agreements / auditor notes
REVENUE = "Выручка"
CAPEX = "Капитальные затраты"
OPEX = "Операционные расходы"
RENT = "Арендные платежи"
PAYROLL = "Расходы на оплату труда"
UTILITIES = "Коммунальные услуги"
TAX = "Налоги"
INSURANCE = "Страховые премии"
INTEREST = "Процентные расходы"
CONSULTING = "Консультационные услуги"
MARKETING = "Маркетинговые расходы"
FINANCING = "Поступления по финансированию"
OTHER = "Прочее"

# Ordered rules: first match wins. Prefer semantic word families over brittle phrases.
_RULES: list[tuple[str, list[str]]] = [
    (
        CAPEX,
        [
            r"purchase of .+ equipment",
            r"\bequipment purchase\b",
            r"\bradio access network\b",
            r"\b\d+g\b.{0,40}equipment",
            r"\bcapex\b",
            r"\bppe\b",
            r"property.?plant.?equipment",
            r"capital expenditure",
            r"construction of",
            r"plant expansion",
            r"transfer of .+ (plant |processing |conveyor )?equipment",
            # equipment / machinery / PPE word families (avoid bare "equipment" —
            # that false-positives "equipment yard lease" into CAPEX)
            r"\b(heavy|mobile|lift|grinding|processing|conveyor|plant)\s+equipment\b",
            r"purchase of .{0,40}equipment",
            r"acquisition of (fixed|capital) assets",
            r"machinery (purchase|acquisition|upgrade)",
            r"\bpurchase of .{0,40}machinery\b",
            r"new production line",
            r"terminal expansion",
            r"upgrade of .+ (plant|facility|equipment)",
            r"капитальн\w*\s+затрат",
            r"приобретен\w*\s+(оборудован|основн|актив|техник)",
            r"основн\w*\s+средств",
            r"внеоборотн\w*\s+актив",
            r"строительств\w*",
        ],
    ),
    (
        RENT,
        [
            r"\blease payments?\b",
            r"\bland lease\b",
            r"\brent(al)? (for|payment|charge)\b",
            r"\bwarehouse .+ lease\b",
            r"\bterminal land lease\b",
            r"\boffice rent\b",
            r"\bfacility lease\b",
            r"\b(depot|equipment) yard (lease|rent)\b",
            r"\b(rooftop|ground|antenna|warehouse|cold store|retail unit|parking garage|archive premises|spare parts store) lease\b",
            r"\brent for\b",
            r"\bаренд",
            r"жалдау",  # KZ-ish rent
        ],
    ),
    (
        INTEREST,
        [
            r"\binterest on\b",
            r"\bdefault interest\b",
            r"\brevolver interest\b",
            r"\bterm loan interest\b",
            r"\bquarterly interest coupon\b",
            r"\bfinance (sub)?lease interest\b",
            r"\binterest charge\b",
            r"\bloan interest\b",
            r"\bcredit facility interest\b",
            r"\binterest payment\b",
            r"\bfacility interest\b",
            r"процентн\w*\s+(расход|плат|купон)",
            r"\bпроцентн\w*\b",
            r"\bкупонн\w*\s+плат",
        ],
    ),
    (
        PAYROLL,
        [
            r"\bpayroll\b",
            r"\bsalary\b",
            r"\bwages?\b",
            r"\bstaff bonus\b",
            r"\bseverance\b",
            r"\bpersonnel\b",
            r"\bcrew payroll\b",
            r"\bоплат\w*\s+труд",
            r"\bзаработн",
            r"\bзарплат",
            r"\bперсонал",
            r"\bфот\b",
            r"\bwage fund\b",
            r"\bвыходн\w*\s+пособи",
            r"\bвыходн\w*",
            r"жалақы",  # KZ-ish wages
        ],
    ),
    (
        TAX,
        [
            r"\btax (payment|levy|instalment|filing|penalty|settlement|assessment|remittance)\b",
            r"\bvat\b",
            r"\bexcise tax\b",
            r"\bfranchise tax\b",
            r"\bmunicipal tax\b",
            r"\bcorporate income tax\b",
            r"\bprofit tax\b",
            r"\bvehicle tax\b",
            r"\bquarterly estimated tax\b",
            r"\bsocial tax\b",
            r"\bsocial (security )?contributions?\b",
            r"\bсоц(иальн\w*\s+)?(налог|отчисл|взнос)",
            r"\bpension (fund|contribution)s?\b",
            r"\bwithholding tax\b",
            r"\bemissions? tax\b",
            r"\benvironmental emissions tax\b",
            r"\bналог",
            r"\bндс\b",
            r"\bндфл\b",
            r"салық",  # KZ-ish tax
        ],
    ),
    (
        INSURANCE,
        [
            r"\binsurance premium\b",
            r"\binsurance\b",
            r"\bworkers'? comp\b",
            r"\bcyber insurance\b",
            r"\bmotor third-party\b",
            r"\bстрахов",
        ],
    ),
    (
        UTILITIES,
        [
            r"\belectricity\b",
            r"\butility\b",
            r"\bwater charge\b",
            r"\bwaste water\b",
            r"\bcompressed air\b",
            r"\btelecom leased line\b",
            r"\bpower supply\b",
            r"\benergy supply\b",
            r"\bheating\b",
            r"\bgas supply\b",
            r"\bdistrict heating\b",
            r"\bкоммунал",
            r"\bэлектроэнерг",
            r"\bводоснабж",
            r"\butilities\b",
        ],
    ),
    (
        CONSULTING,
        [
            r"\bmanagement advisory retainer\b",
            r"\badvisory engagement\b",
            r"\bconsulting\b",
            r"\badvisory (fees?|retainers?|services)\b",
            r"\bконсультац",
            r"\bадвайзер",
        ],
    ),
    (
        MARKETING,
        [
            # EN word family
            r"\bmarketing\b",
            r"\bmedia buy\b",
            r"\bsponsorship\b",
            r"\bexhibition\b",
            r"\btrade press\b",
            r"\bcampaign production\b",
            r"\badvertis",
            r"\bads?\b",
            r"\bpromo(tion|tional)?\b",
            r"\bbrand campaign\b",
            r"\bad campaign\b",
            r"\bradio ad\b",
            r"\boutdoor marketing\b",
            r"\bpoint-of-sale\b",
            r"\bnewsletter marketing\b",
            r"\bvehicle livery\b",
            r"\bproduct launch\b",
            # RU word family
            r"реклам",
            r"маркетинг",
            r"продвижен",
            r"спонсор",
            r"промо\b",
            r"бренд[- ]?кампан",
            r"\bbrand(ing)?\b",
            r"\bcampaign\b",
            r"приобретен\w*\s+клиент",
            r"привлечен\w*\s+клиент",
            r"жарнама",  # KZ-ish ads
        ],
    ),
    (
        OPEX,
        [
            r"\boperating (and maintenance )?expenses?\b",
            r"\boperations and maintenance\b",
            r"\bnetwork operations\b",
            r"\boperating costs?\b",
            r"\bmaintenance expenses?\b",
            r"\bservicing (contract|costs?)\b",
            r"\bberth servicing\b",
            r"\bplant operating\b",
            r"\bfire safety systems servicing\b",
            r"\binspection and survey\b",
            r"\bstationery\b",
            r"\bcourier\b",
            r"\bjanitorial\b",
            r"\bopex\b",
            r"операционн\w*\s+(расход|затрат|издерж)",
            r"техническ\w*\s+обслуж",
            r"ремонт\w*\s+(и\s+)?обслуж",
        ],
    ),
    (
        REVENUE,
        [
            r"\bsales settlement\b",
            r"\bstevedoring sales\b",
            r"\brevenue\b",
            r"\bcustomer payment\b",
            r"\bservice fee received\b",
            r"\bcargo handling (sales|revenue|income)\b",
            r"\bterminal service revenue\b",
            r"\bfreight revenue\b",
            r"\bthroughput fee\b",
            r"\bport handling\b",
            r"\bhandling sales\b",
            r"\bservice concession\b",
            r"\btransmission service fee\b",
            r"\bprocessing fee received\b",
            r"\bsettlement of sales\b",
            r"\btransit sales\b",
            r"\bturnaround services sales\b",
            r"\bвыручк",
            r"реализац",
            r"\bпоступлен\w*\s+от\s+клиент",
        ],
    ),
    (
        FINANCING,
        [
            r"\bloan drawdown\b",
            r"\bfacility drawdown\b",
            r"\bfinancing proceeds\b",
            r"\bshareholder loan received\b",
            r"\bcredit facility draw\b",
            r"\bterm loan facility drawdown\b",
            r"поступлен\w*\s+по\s+финансирован",
            r"выдач\w*\s+кредит",
            r"транш\w*\s+займ",
        ],
    ),
]


def classify_description(description: str) -> str:
    d = description.lower()
    for cat, patterns in _RULES:
        for pat in patterns:
            if re.search(pat, d):
                return cat
    return OTHER


def classify_row(description: str, amount: float) -> str:
    """Classify; inflows default toward revenue/financing heuristics."""
    d = description.lower()
    cat = classify_description(description)
    if amount > 0:
        non_revenue_inflow = (
            "interest income",
            "treasury bill",
            "refund",
            "rebate",
            "returned",
            "recovery",
            "sweep back",
            "deposit returned",
            "rent free period",
            "insurance experience refund",
            "insurance refund",
            "vat refund",
            "utility rebate",
            "water charge adjustment credit",
            "media buy rate adjustment credit",
            "payroll advance recovered",
            "loan drawdown",
            "financing proceeds",
            "overpayment",
            "adjustment credit",
        )
        if any(w in d for w in non_revenue_inflow) or re.search(r"\bcredit\b", d):
            return OTHER if cat in {REVENUE, OTHER} else cat
        if cat == OTHER and any(
            w in d for w in ["sales", "settlement", "revenue", "fee received", "handling sales", "services sales"]
        ):
            if "interest income" not in d:
                return REVENUE
    return cat
