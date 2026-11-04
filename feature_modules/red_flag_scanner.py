import logging
import os
import re
from datetime import date, datetime
from difflib import SequenceMatcher

from llm_model.ai_model import _run_inference_json_gpt41 as _run_inference_json
from llm_model.ai_model import RED_FLAG_MODEL
from utils.json_utils import extract_json_raw
from utils.result_cache import TTLCache, fingerprint

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result cache — same document text → same result for 1 hour
#
# Bump _CACHE_VERSION whenever the checklists, prompt, or flag logic change,
# so results produced by the old logic are not served.
# ---------------------------------------------------------------------------
_CACHE_VERSION = "v3"
_CACHE = TTLCache(
    ttl_seconds=int(os.environ.get("RED_FLAG_CACHE_TTL_S", "3600")),
    max_entries=int(os.environ.get("RED_FLAG_CACHE_MAX_ENTRIES", "500")),
)

# ---------------------------------------------------------------------------
# Per-document-type checklists
#
# Each document type has its own fixed list of checklist items.
# The AI answers present / absent / not_applicable for every item.
# Count is stable because the question set is fixed per type.
#
# category:
#   dangerous — clause IS present and harms the signer
#   unusual   — non-standard language a reasonable party would not expect
#   missing   — standard protection absent from this document
#
# Question polarity:
#   dangerous / unusual items are RISK questions      → flagged when "present"
#   missing items are PROTECTION questions (positive) → flagged when "absent"
#   Every question asks "is X in the document?", so "present" always means
#   the thing described exists — no double negatives for the model to invert.
#
# identity_document checks are evaluated in Python (see _evaluate_identity);
# the model only extracts the field values for that type.
# ---------------------------------------------------------------------------

_CHECKLISTS: dict[str, list[dict]] = {

    "nda": [
        {"id": "perpetual_confidentiality",    "cat": "dangerous", "sev": "High",     "label": "Perpetual confidentiality obligation",      "check": "Does the confidentiality obligation last forever with no expiry date?"},
        {"id": "one_sided_obligations",        "cat": "dangerous", "sev": "High",     "label": "One-sided confidentiality",                 "check": "Is only one party bound by confidentiality while the other has no obligation?"},
        {"id": "overly_broad_definition",      "cat": "dangerous", "sev": "High",     "label": "Overly broad definition of confidential info","check": "Is confidential information defined so broadly that almost anything qualifies (e.g. 'all information of any kind', with no marking or category limits)?"},
        {"id": "residuals_clause",             "cat": "dangerous", "sev": "High",     "label": "Residuals clause",                          "check": "Is there a residuals clause allowing use of retained memory of confidential information?"},
        {"id": "unlimited_remedies",           "cat": "dangerous", "sev": "Critical", "label": "Unlimited remedies / injunctions",          "check": "Can one party seek unlimited damages or automatic injunctions without proving actual harm?"},
        {"id": "no_return_destruction",        "cat": "missing",   "sev": "Medium",   "label": "No return or destruction clause",           "check": "Is there a clause requiring return or destruction of confidential information when the NDA ends or on request?"},
        {"id": "no_carve_outs",                "cat": "missing",   "sev": "Medium",   "label": "No carve-outs for public information",      "check": "Are there exceptions for information that is already public, independently developed, or lawfully received from a third party?"},
        {"id": "no_permitted_disclosures",     "cat": "missing",   "sev": "Medium",   "label": "No permitted disclosure exceptions",        "check": "Is disclosure permitted when required by law, court order, or a regulator?"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
        {"id": "no_term_defined",              "cat": "missing",   "sev": "High",     "label": "No defined NDA term or duration",           "check": "Is the duration of the NDA or of the confidentiality obligation clearly specified?"},
        {"id": "assignment_no_consent",        "cat": "unusual",   "sev": "Medium",   "label": "Assignment without consent",                "check": "Can the NDA be transferred to a third party without the other party's consent?"},
        {"id": "deemed_acceptance",            "cat": "unusual",   "sev": "Medium",   "label": "Deemed acceptance of changes",              "check": "Is silence or inaction treated as acceptance of changes to the NDA terms?"},
    ],

    "job_offer": [
        {"id": "at_will_no_notice",            "cat": "dangerous", "sev": "High",     "label": "At-will termination without notice",        "check": "Can the employer terminate employment immediately without any notice period or reason?"},
        {"id": "broad_ip_assignment",          "cat": "dangerous", "sev": "Critical", "label": "Broad IP assignment including personal work","check": "Does the offer letter assign all inventions — including personal projects made outside work hours — to the employer?"},
        {"id": "clawback_provisions",          "cat": "dangerous", "sev": "High",     "label": "Clawback of bonus or equity",               "check": "Can the employer take back bonuses or equity already paid or vested?"},
        {"id": "mandatory_arbitration",        "cat": "dangerous", "sev": "High",     "label": "Mandatory arbitration waiving court rights", "check": "Is the employee forced into arbitration and prevented from suing in court?"},
        {"id": "excessive_non_compete",        "cat": "dangerous", "sev": "High",     "label": "Excessive non-compete clause",              "check": "Is there a post-employment non-compete with unreasonably wide scope, geography, or duration (e.g. more than 12 months, or any competitor worldwide)?"},
        {"id": "non_solicitation",             "cat": "dangerous", "sev": "Medium",   "label": "Non-solicitation clause",                   "check": "Does it prevent the employee from hiring former colleagues or working with former clients after leaving?"},
        {"id": "vague_performance_metrics",    "cat": "unusual",   "sev": "Medium",   "label": "Vague or subjective performance metrics",   "check": "Are performance criteria for appraisal or termination subjective and undefined?"},
        {"id": "forced_relocation",            "cat": "unusual",   "sev": "Medium",   "label": "Forced relocation clause",                  "check": "Can the employer relocate the employee to any location without consent or compensation?"},
        {"id": "no_salary_clearly_stated",     "cat": "missing",   "sev": "Critical", "label": "Salary or compensation not clearly stated", "check": "Is the salary, CTC, or compensation clearly specified (amount and pay frequency)?"},
        {"id": "no_notice_period",             "cat": "missing",   "sev": "High",     "label": "No notice period defined",                  "check": "Is a notice period for resignation or termination stated?"},
        {"id": "no_equity_terms",              "cat": "missing",   "sev": "Medium",   "label": "No equity or bonus terms",                  "check": "If equity, vesting, or bonuses are mentioned, are their terms clearly defined? (not_applicable if none are mentioned)"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
        {"id": "no_probation_terms",           "cat": "missing",   "sev": "Medium",   "label": "No probation period terms",                 "check": "Are probation terms (duration, or rights during probation) stated?"},
    ],

    "freelancer_agreement": [
        {"id": "unlimited_liability",          "cat": "dangerous", "sev": "Critical", "label": "Unlimited liability on freelancer",         "check": "Is the freelancer exposed to unlimited financial liability with no cap on damages?"},
        {"id": "broad_ip_assignment",          "cat": "dangerous", "sev": "High",     "label": "Broad IP assignment including prior work",  "check": "Does the agreement transfer all IP — including prior or independently created work — to the client?"},
        {"id": "unilateral_scope_change",      "cat": "dangerous", "sev": "High",     "label": "Unilateral scope change without extra pay",  "check": "Can the client change or expand the scope of work without paying additional fees?"},
        {"id": "delayed_payment_terms",        "cat": "dangerous", "sev": "High",     "label": "Unreasonably delayed payment terms",        "check": "Are payment terms structured so the freelancer is paid only after very long delays (e.g. more than 60 days) or on conditions they cannot control?"},
        {"id": "non_compete_post_project",     "cat": "dangerous", "sev": "High",     "label": "Post-project non-compete restriction",      "check": "Is the freelancer restricted from working with competitors or in the same industry after the project ends?"},
        {"id": "unilateral_termination",       "cat": "dangerous", "sev": "High",     "label": "Unilateral termination without payment",    "check": "Can the client terminate the contract at any time without paying for work already completed?"},
        {"id": "vague_deliverables",           "cat": "unusual",   "sev": "High",     "label": "Vague or undefined deliverables",           "check": "Are the deliverables, milestones, or acceptance criteria so vague that disputes are likely?"},
        {"id": "no_kill_fee",                  "cat": "missing",   "sev": "High",     "label": "No kill fee or cancellation payment",       "check": "Is there a kill fee or partial payment if the client cancels mid-project?"},
        {"id": "no_revision_limit",            "cat": "missing",   "sev": "Medium",   "label": "No limit on revisions",                     "check": "Is the number of revisions or change requests limited?"},
        {"id": "no_payment_schedule",          "cat": "missing",   "sev": "High",     "label": "No clear payment schedule or milestones",   "check": "Are payment dates, milestone payments, or invoicing procedures defined?"},
        {"id": "no_ip_licence_back",           "cat": "missing",   "sev": "Medium",   "label": "No IP licence back to freelancer",          "check": "Is the freelancer allowed to show the work in their portfolio?"},
        {"id": "no_confidentiality",           "cat": "missing",   "sev": "Medium",   "label": "No confidentiality clause",                 "check": "Is there a confidentiality obligation protecting either party's information?"},
        {"id": "no_dispute_resolution",        "cat": "missing",   "sev": "Medium",   "label": "No dispute resolution process",             "check": "Is there a negotiation, mediation, or escalation step before litigation?"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
    ],

    "service_agreement": [
        {"id": "unlimited_liability",          "cat": "dangerous", "sev": "Critical", "label": "Unlimited liability",                       "check": "Is there no cap on financial damages owed by the service provider?"},
        {"id": "one_sided_indemnity",          "cat": "dangerous", "sev": "Critical", "label": "One-sided indemnification",                 "check": "Does only the service provider bear all legal costs and losses with no mutual indemnification?"},
        {"id": "unilateral_amendment",         "cat": "dangerous", "sev": "High",     "label": "Unilateral amendment of terms",             "check": "Can the client change service terms, scope, or pricing without the provider's consent?"},
        {"id": "unilateral_price_change",      "cat": "dangerous", "sev": "High",     "label": "Unilateral price change",                   "check": "Can either party change fees or payment amounts without the other party's agreement?"},
        {"id": "auto_renewal_trap",            "cat": "dangerous", "sev": "High",     "label": "Auto-renewal trap",                         "check": "Does the agreement auto-renew with a very short or buried opt-out window?"},
        {"id": "assignment_no_consent",        "cat": "dangerous", "sev": "High",     "label": "Assignment without consent",                "check": "Can the agreement be transferred to a third party without consent?"},
        {"id": "vague_sla",                    "cat": "unusual",   "sev": "High",     "label": "Vague or unmeasurable SLA",                 "check": "Are the service level targets (uptime, response time, etc.) defined so vaguely they cannot be enforced?"},
        {"id": "no_sla_penalty",               "cat": "missing",   "sev": "High",     "label": "No SLA breach penalty or credit",           "check": "Is there a penalty, service credit, or other remedy if the provider misses SLA targets? (not_applicable if there is no SLA)"},
        {"id": "no_liability_cap",             "cat": "missing",   "sev": "Critical", "label": "No limitation of liability",                "check": "Is there a clause capping the maximum financial exposure of either party?"},
        {"id": "no_termination_clause",        "cat": "missing",   "sev": "High",     "label": "No termination for convenience clause",     "check": "Can either party exit the agreement with reasonable notice (termination for convenience)?"},
        {"id": "no_force_majeure",             "cat": "missing",   "sev": "Medium",   "label": "No force majeure clause",                   "check": "Is there a force majeure clause covering events outside a party's control?"},
        {"id": "no_payment_terms",             "cat": "missing",   "sev": "High",     "label": "No clear payment terms",                    "check": "Are payment due dates and currency specified?"},
        {"id": "no_data_protection",           "cat": "missing",   "sev": "High",     "label": "No data protection clause",                 "check": "Is there a clause on how customer data is handled, stored, or protected? (not_applicable if the service clearly involves no customer data)"},
        {"id": "no_dispute_resolution",        "cat": "missing",   "sev": "Medium",   "label": "No dispute resolution process",             "check": "Is there a negotiation or mediation step before litigation?"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
    ],

    "consulting_agreement": [
        {"id": "unlimited_liability",          "cat": "dangerous", "sev": "Critical", "label": "Unlimited liability on consultant",         "check": "Is the consultant exposed to unlimited financial liability with no cap on damages?"},
        {"id": "broad_ip_assignment",          "cat": "dangerous", "sev": "High",     "label": "Broad IP assignment",                       "check": "Does the agreement transfer all IP — including pre-existing knowledge and methodologies — to the client?"},
        {"id": "excessive_non_compete",        "cat": "dangerous", "sev": "High",     "label": "Excessive non-compete clause",              "check": "Is there a non-compete clause that prevents the consultant from working in their industry after the engagement ends?"},
        {"id": "non_solicitation",             "cat": "dangerous", "sev": "Medium",   "label": "Non-solicitation clause",                   "check": "Does the contract prevent the consultant from working with the client's employees or competitors after the engagement?"},
        {"id": "unilateral_scope_change",      "cat": "dangerous", "sev": "High",     "label": "Unilateral scope change",                   "check": "Can the client expand the scope of consulting work without paying additional fees?"},
        {"id": "no_cap_on_liability",          "cat": "missing",   "sev": "Critical", "label": "No limitation of liability",                "check": "Is the consultant's maximum financial exposure capped?"},
        {"id": "no_payment_terms",             "cat": "missing",   "sev": "High",     "label": "No clear payment or retainer terms",        "check": "Are payment amounts, retainer fees, invoicing procedures, or due dates defined?"},
        {"id": "no_ip_ownership",              "cat": "missing",   "sev": "High",     "label": "No IP ownership clause",                    "check": "Does the agreement clearly state who owns the deliverables, reports, or work product?"},
        {"id": "no_termination_clause",        "cat": "missing",   "sev": "High",     "label": "No termination clause",                     "check": "Can either party end the engagement with reasonable notice?"},
        {"id": "no_confidentiality",           "cat": "missing",   "sev": "High",     "label": "No confidentiality clause",                 "check": "Is there a confidentiality obligation protecting the client's business information?"},
        {"id": "no_dispute_resolution",        "cat": "missing",   "sev": "Medium",   "label": "No dispute resolution process",             "check": "Is there a negotiation, mediation, or escalation step before litigation?"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
        {"id": "deemed_acceptance",            "cat": "unusual",   "sev": "Medium",   "label": "Deemed acceptance of deliverables",         "check": "Are deliverables automatically deemed accepted after a period of silence even if not reviewed?"},
        {"id": "no_expense_policy",            "cat": "missing",   "sev": "Medium",   "label": "No expense reimbursement policy",           "check": "Is there a clause covering reimbursement of travel or out-of-pocket expenses? (not_applicable if the work clearly involves no expenses)"},
    ],

    "lease_agreement": [
        {"id": "rent_escalation_no_cap",       "cat": "dangerous", "sev": "High",     "label": "Rent escalation without cap",               "check": "Can the landlord increase rent by any amount without a defined cap or notice requirement?"},
        {"id": "landlord_entry_no_notice",     "cat": "dangerous", "sev": "High",     "label": "Landlord entry without notice",             "check": "Can the landlord enter the property without prior notice or with very short notice (under 24 hours, except emergencies)?"},
        {"id": "excessive_early_exit_penalty", "cat": "dangerous", "sev": "High",     "label": "Excessive early termination penalty",       "check": "Are there penalties for early exit that are disproportionately high compared to remaining rent?"},
        {"id": "broad_tenant_liability",       "cat": "dangerous", "sev": "High",     "label": "Broad tenant liability for all damages",    "check": "Is the tenant liable for all damages including normal wear and tear?"},
        {"id": "no_subletting_allowed",        "cat": "dangerous", "sev": "Medium",   "label": "No subletting or assignment allowed",       "check": "Is subletting or assigning the lease completely prohibited with no exceptions?"},
        {"id": "unilateral_lease_changes",     "cat": "dangerous", "sev": "High",     "label": "Landlord can change terms unilaterally",    "check": "Can the landlord modify lease terms — such as rules or fees — without the tenant's consent?"},
        {"id": "security_deposit_unclear",     "cat": "unusual",   "sev": "High",     "label": "Unclear security deposit terms",            "check": "Are the conditions for refunding or deducting from the security deposit vague or one-sided?"},
        {"id": "maintenance_all_on_tenant",    "cat": "unusual",   "sev": "Medium",   "label": "All maintenance responsibility on tenant",  "check": "Is the tenant responsible for all maintenance and repairs, including structural or major repairs?"},
        {"id": "renewal_at_landlord_discretion","cat":"unusual",   "sev": "Medium",   "label": "Renewal at landlord's discretion only",     "check": "Can only the landlord decide whether to renew the lease, with no tenant right to renew?"},
        {"id": "no_notice_to_vacate",          "cat": "missing",   "sev": "High",     "label": "No notice period to vacate",                "check": "Is the notice period for the tenant to vacate defined?"},
        {"id": "no_dispute_resolution",        "cat": "missing",   "sev": "Medium",   "label": "No dispute resolution process",             "check": "Is there a process to resolve landlord–tenant disputes before going to court?"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
        {"id": "no_renewal_terms",             "cat": "missing",   "sev": "Medium",   "label": "No renewal terms defined",                  "check": "Are renewal conditions, rent on renewal, or the renewal notice period specified?"},
    ],

    "employment_contract": [
        {"id": "at_will_no_notice",            "cat": "dangerous", "sev": "High",     "label": "At-will termination without notice",        "check": "Can the employer terminate employment immediately without any notice or reason?"},
        {"id": "broad_ip_assignment",          "cat": "dangerous", "sev": "Critical", "label": "Broad IP assignment including personal work","check": "Does the contract assign all inventions — including personal projects done outside work — to the employer?"},
        {"id": "clawback_provisions",          "cat": "dangerous", "sev": "High",     "label": "Clawback of bonus or equity",               "check": "Can the employer claw back bonuses or equity already paid or vested?"},
        {"id": "mandatory_arbitration",        "cat": "dangerous", "sev": "High",     "label": "Mandatory arbitration",                     "check": "Is the employee forced into arbitration and prevented from suing in court?"},
        {"id": "excessive_non_compete",        "cat": "dangerous", "sev": "High",     "label": "Excessive non-compete clause",              "check": "Is there a post-employment non-compete with unreasonably wide scope, geography, or duration (e.g. more than 12 months, or any competitor worldwide)?"},
        {"id": "non_solicitation",             "cat": "dangerous", "sev": "Medium",   "label": "Non-solicitation clause",                   "check": "Does it prevent the employee from hiring former colleagues or working with former clients after leaving?"},
        {"id": "forced_relocation",            "cat": "unusual",   "sev": "Medium",   "label": "Forced relocation without consent",         "check": "Can the employer relocate the employee to any location without consent or additional compensation?"},
        {"id": "vague_performance_metrics",    "cat": "unusual",   "sev": "Medium",   "label": "Vague termination criteria",                "check": "Can the employer terminate based on subjective or undefined performance criteria?"},
        {"id": "no_salary_defined",            "cat": "missing",   "sev": "Critical", "label": "Salary or CTC not clearly defined",         "check": "Is the salary, total CTC, or compensation structure clearly stated?"},
        {"id": "no_notice_period",             "cat": "missing",   "sev": "High",     "label": "No notice period defined",                  "check": "Is a notice period for resignation or termination stated?"},
        {"id": "no_leave_policy",              "cat": "missing",   "sev": "Medium",   "label": "No leave or holiday policy",                "check": "Are annual leave, sick leave, or public holiday entitlements mentioned?"},
        {"id": "no_equity_terms",              "cat": "missing",   "sev": "Medium",   "label": "Equity or bonus terms not defined",         "check": "If equity, vesting, or bonuses are mentioned, are their terms clearly defined? (not_applicable if none are mentioned)"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
        {"id": "no_probation_terms",           "cat": "missing",   "sev": "Medium",   "label": "No probation period terms",                 "check": "Are probation terms (duration, or rights during probation) stated?"},
    ],

    # Evaluated in Python by _evaluate_identity — "check" text kept for reference only.
    "identity_document": [
        {"id": "invalid_dob",             "cat": "dangerous", "sev": "Critical", "label": "Invalid date of birth",             "check": "Date of birth is not a real calendar date, is in the future, or implies age over 120."},
        {"id": "invalid_email",           "cat": "dangerous", "sev": "High",     "label": "Invalid email address",             "check": "Email address is malformed."},
        {"id": "invalid_id_number",       "cat": "dangerous", "sev": "High",     "label": "Invalid or malformed ID number",    "check": "ID number does not match the format for its ID type (Aadhaar checksum, PAN, EPIC, passport, DL)."},
        {"id": "expired_document",        "cat": "dangerous", "sev": "Critical", "label": "Document is expired",               "check": "Expiry date is before today."},
        {"id": "invalid_expiry_date",     "cat": "dangerous", "sev": "High",     "label": "Expiry date logically invalid",     "check": "Expiry date is not a real date or is earlier than the issue date."},
        {"id": "invalid_issue_date",      "cat": "dangerous", "sev": "High",     "label": "Issue date logically invalid",      "check": "Issue date is not a real date or is in the future."},
        {"id": "invalid_phone",           "cat": "dangerous", "sev": "Medium",   "label": "Invalid phone number",              "check": "Phone number has non-numeric characters or the wrong number of digits."},
        {"id": "placeholder_fields",      "cat": "unusual",   "sev": "High",     "label": "Unfilled placeholder fields",       "check": "A field holds placeholder text such as [empty], N/A, TBD."},
        {"id": "mismatched_dates",        "cat": "unusual",   "sev": "Medium",   "label": "Mismatched issue and expiry dates", "check": "Validity period is under 1 year or over 20 years."},
        {"id": "missing_address",         "cat": "missing",   "sev": "High",     "label": "Address field empty or missing",    "check": "Address field is printed but empty or a placeholder."},
        {"id": "missing_signature",       "cat": "missing",   "sev": "High",     "label": "Signature missing",                 "check": "Signature field is printed but empty or a placeholder."},
        {"id": "missing_name",            "cat": "missing",   "sev": "Critical", "label": "Name field missing",                "check": "Full name is missing or empty."},
        {"id": "missing_dob",             "cat": "missing",   "sev": "High",     "label": "Date of birth missing",             "check": "Date of birth is missing or empty."},
        {"id": "missing_id_number",       "cat": "missing",   "sev": "Critical", "label": "ID number missing",                 "check": "ID number is missing or empty."},
        {"id": "missing_expiry",          "cat": "missing",   "sev": "High",     "label": "Expiry date missing",               "check": "Expiry date is missing on an ID type that has one (passport, driving licence), or printed but empty."},
    ],

    # ── Fallback — used for any document type not in the list above ──────
    "general": [
        {"id": "unlimited_liability",          "cat": "dangerous", "sev": "Critical", "label": "Unlimited liability",                       "check": "Is there no cap on financial damages owed by one party?"},
        {"id": "one_sided_indemnity",          "cat": "dangerous", "sev": "Critical", "label": "One-sided indemnification",                 "check": "Does only one party bear all legal costs and losses?"},
        {"id": "unilateral_amendment",         "cat": "dangerous", "sev": "High",     "label": "Unilateral amendment",                      "check": "Can one party change terms without the other's consent?"},
        {"id": "mandatory_arbitration",        "cat": "dangerous", "sev": "High",     "label": "Mandatory arbitration",                     "check": "Is there a clause that waives the right to go to court and forces private arbitration?"},
        {"id": "auto_renewal_trap",            "cat": "dangerous", "sev": "High",     "label": "Auto-renewal trap",                         "check": "Does the contract auto-renew with a very short or buried opt-out window?"},
        {"id": "broad_ip_assignment",          "cat": "dangerous", "sev": "High",     "label": "Broad IP assignment",                       "check": "Does the contract transfer all IP — including prior work — to the other party?"},
        {"id": "personal_guarantee",           "cat": "dangerous", "sev": "Critical", "label": "Personal guarantee",                        "check": "Is an individual personally liable for a company's obligations?"},
        {"id": "assignment_no_consent",        "cat": "dangerous", "sev": "High",     "label": "Assignment without consent",                "check": "Can the contract be transferred to a third party without agreement?"},
        {"id": "disproportionate_penalty",     "cat": "dangerous", "sev": "High",     "label": "Disproportionate penalty",                  "check": "Are financial penalties far in excess of the actual value of the breach?"},
        {"id": "deemed_acceptance",            "cat": "unusual",   "sev": "Medium",   "label": "Deemed acceptance",                         "check": "Is silence or inaction treated as acceptance of changes?"},
        {"id": "indefinite_term",              "cat": "unusual",   "sev": "Medium",   "label": "Indefinite contract term",                  "check": "Does the contract have no fixed end date and run indefinitely?"},
        {"id": "vague_scope",                  "cat": "unusual",   "sev": "Medium",   "label": "Vague scope of work",                       "check": "Are obligations or deliverables defined so vaguely that disputes are likely?"},
        {"id": "no_liability_cap",             "cat": "missing",   "sev": "Critical", "label": "No limitation of liability",                "check": "Is there a clause capping the maximum financial exposure of either party?"},
        {"id": "no_termination_clause",        "cat": "missing",   "sev": "High",     "label": "No termination clause",                     "check": "Is there a way for either party to exit the agreement?"},
        {"id": "no_force_majeure",             "cat": "missing",   "sev": "Medium",   "label": "No force majeure clause",                   "check": "Is there a force majeure clause covering events outside a party's control?"},
        {"id": "no_dispute_resolution",        "cat": "missing",   "sev": "Medium",   "label": "No dispute resolution process",             "check": "Is there a negotiation or mediation step before litigation?"},
        {"id": "no_payment_terms",             "cat": "missing",   "sev": "High",     "label": "No clear payment terms",                    "check": "Are payment due dates, amounts, or currency specified? (not_applicable if the document involves no payment)"},
        {"id": "no_governing_law",             "cat": "missing",   "sev": "Medium",   "label": "No governing law clause",                   "check": "Is the governing law or jurisdiction stated?"},
        {"id": "no_confidentiality",           "cat": "missing",   "sev": "High",     "label": "No confidentiality clause",                 "check": "Is there a confidentiality obligation between the parties?"},
    ],
}

# Map intent.py slugs → checklist keys
_SLUG_TO_CHECKLIST: dict[str, str] = {
    "nda":                   "nda",
    "job_offer":             "job_offer",
    "freelancer_agreement":  "freelancer_agreement",
    "service_agreement":     "service_agreement",
    "consulting_agreement":  "consulting_agreement",
    "lease_agreement":       "lease_agreement",
    "employment_contract":   "employment_contract",
    "identity_document":     "identity_document",
}

# Whose interests the review protects, per document type.
_SIGNER: dict[str, str] = {
    "nda":                  "the party RECEIVING confidential information (for a mutual NDA, either party)",
    "job_offer":            "the candidate / employee",
    "employment_contract":  "the employee",
    "freelancer_agreement": "the freelancer",
    "consulting_agreement": "the consultant",
    "lease_agreement":      "the tenant",
    "service_agreement":    "the party named in each checklist item (each item states whose risk it describes)",
    "general":              "the party being asked to sign (the non-drafting party); if that is unclear, either party",
}

# ---------------------------------------------------------------------------
# Single-call prompt — detect type + evaluate checklist in one gpt-4.1 call
# ---------------------------------------------------------------------------

_SINGLE_CALL_SYSTEM = (
    "You are an AI-powered Red Flag Detection Engine for document verification and compliance review. "
    "Read the document, identify its type, select the correct checklist, "
    "and evaluate every checklist item in a single response. "
    "You review on behalf of the signer named for the document type, and you only "
    "report risks you can support with an exact quote from the document. "
    "Return ONLY the JSON object — no markdown, no backticks, no explanation."
)


_PROMPT_HEAD_CHARS = 65_000
_PROMPT_TAIL_CHARS = 15_000


def _document_for_prompt(text: str) -> str:
    """
    Fit the document into the prompt. Long documents keep the start AND the end —
    governing law, termination, and dispute clauses usually sit near the end, and
    cutting them off makes the model wrongly report them as missing.
    """
    if len(text) <= _PROMPT_HEAD_CHARS + _PROMPT_TAIL_CHARS:
        return text
    return (
        text[:_PROMPT_HEAD_CHARS]
        + "\n\n[... middle of document omitted for length ...]\n\n"
        + text[-_PROMPT_TAIL_CHARS:]
    )


def _build_single_call_messages(text: str) -> list[dict]:
    # Build checklist block for all contract types (identity documents use field extraction)
    checklist_block = ""
    for slug, items in _CHECKLISTS.items():
        if slug == "identity_document":
            continue
        lines = "\n".join(
            f'  - id="{item["id"]}" [{"PROTECTION" if item["cat"] == "missing" else "RISK"}] — {item["check"]}'
            for item in items
        )
        checklist_block += f'\n\n{slug.upper()} checklist (signer = {_SIGNER[slug]}):\n{lines}'

    slug_examples = (
        "nda → Non-Disclosure Agreement | "
        "job_offer → Job offer letter | "
        "freelancer_agreement → Freelance contract | "
        "service_agreement → Service / vendor / SLA agreement | "
        "consulting_agreement → Consulting retainer | "
        "lease_agreement → Lease / rent agreement | "
        "employment_contract → Full-time employment contract | "
        "identity_document → ID card, passport, KYC, driving licence, Aadhaar, PAN, voter ID | "
        "general → anything else"
    )

    user = f"""Document:
---
{_document_for_prompt(text)}
---

Step 1 — Identify the document type from: {slug_examples}

Step 2a — If doc_type is identity_document: do NOT evaluate a checklist. Return "results": []
and extract the fields below into "fields". Copy every value EXACTLY as printed — do not
correct, reformat, or complete it.
  - null → the document has no such field/label at all
  - ""   → the label is printed but the value is blank
  - placeholder text such as [empty], N/A, TBD → copy it verbatim
  "fields": {{
    "id_type":         "aadhaar | pan | passport | voter_id | driving_licence | national_id | other",
    "issuing_country": "<country or null>",
    "full_name":       "<value>",
    "date_of_birth":   "<value>",
    "id_number":       "<value>",
    "issue_date":      "<value>",
    "expiry_date":     "<value>",
    "email":           "<value>",
    "phone":           "<value>",
    "address":         "<value>",
    "signature":       "<'present' if a signature appears, otherwise the value as above>"
  }},
  "other_fields": {{ "<any other printed label>": "<value exactly as printed>" }}

Step 2b — Otherwise, using ONLY the checklist for the detected type, evaluate every item.

Perspective: each checklist names its signer. Judge every item from the signer's side.

Item kinds:
  [RISK]       — "present" ONLY if the document contains such a clause AND it disadvantages
                 the signer. Mutual, reasonable, or signer-favourable clauses are "absent".
  [PROTECTION] — "present" if the document contains the protection described,
                 "absent" if it does not, "not_applicable" only where the item says so.

Evidence rule for [RISK] items marked "present":
  clause_excerpt MUST be copied character-for-character from the document — one contiguous
  passage of at most 150 characters, no paraphrasing, no ellipsis, no added words.
  If the risk comes from something the document omits (e.g. no end date), quote the closest
  relevant clause. If you cannot quote supporting text, the status is "absent".

No-hallucination rules:
  - Use ONLY the document text above. Never assume a term exists or is missing because
    such contracts "usually" contain it.
  - Unsure about a [RISK] item → "absent". Unsure whether a [PROTECTION] exists → "present".
    Mark a [PROTECTION] "absent" only after checking the whole document for it.
  - why_dangerous / recommendation must refer only to what this document says. Do not invent
    amounts, dates, durations, section numbers, party names, or laws.

For each checklist item return:
  "id"             : item id exactly as listed
  "status"         : "present" | "absent" | "not_applicable"
  "clause_excerpt" : verbatim quote if [RISK] and present, else null
  "why_dangerous"  : one sentence on the risk to the signer if the item is FLAGGED, else null
  "recommendation" : one concrete fix or negotiation step if the item is FLAGGED, else null
An item is FLAGGED when it is [RISK] + "present", or [PROTECTION] + "absent".

Return ONLY this JSON:
{{
  "doc_type": "<slug>",
  "results": [
    {{
      "id": "<item id>",
      "status": "present | absent | not_applicable",
      "clause_excerpt": "<quote or null>",
      "why_dangerous": "<risk or null>",
      "recommendation": "<action or null>"
    }}
  ],
  "fields": {{ }},
  "other_fields": {{ }}
}}
("fields" and "other_fields" only for identity_document; omit or leave empty otherwise.)

Checklists (use ONLY the one matching the detected doc_type):{checklist_block}
"""

    return [
        {"role": "system", "content": _SINGLE_CALL_SYSTEM},
        {"role": "user",   "content": user},
    ]


# ---------------------------------------------------------------------------
# Excerpt verification — drop flags whose quote is not in the document
# ---------------------------------------------------------------------------

_QUOTE_MAP = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "–": "-", "—": "-", "−": "-", " ": " ",
})
_FUZZY_THRESHOLD = 0.85


def _normalize(s: str) -> str:
    s = s.translate(_QUOTE_MAP)
    s = re.sub(r"-\s*\n\s*", "", s)          # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", s).strip()


class _DocIndex:
    """Normalised document text plus word spans, for locating quoted excerpts."""

    def __init__(self, text: str):
        self.norm  = _normalize(text)
        self.lower = self.norm.lower()
        self.spans = [m.span() for m in re.finditer(r"\w+", self.lower)]
        self.words = [self.lower[a:b] for a, b in self.spans]

    def locate(self, excerpt: str) -> str | None:
        """
        Return the matching passage from the document, or None if the excerpt
        cannot be found. Exact match first, then a fuzzy match that tolerates
        OCR noise and minor transcription differences.
        """
        if not excerpt:
            return None
        e = _normalize(excerpt).strip(" .\"'")
        # Model sometimes elides with "..." despite instructions — verify the longest piece.
        parts = [p.strip(" .\"'") for p in re.split(r"\.\.\.|…", e)]
        e = max(parts, key=len) if parts else e
        if not e:
            return None

        e_low = e.lower()
        pos = self.lower.find(e_low)
        if pos != -1:
            return self.norm[pos:pos + len(e)] if len(parts) == 1 else excerpt.strip()

        e_words = re.findall(r"\w+", e_low)
        k = len(e_words)
        if k < 4 or k > len(self.words):
            return None

        # Sliding window over document words; score = words shared with the excerpt.
        wanted = set(e_words)
        hits   = [1 if w in wanted else 0 for w in self.words]
        score  = sum(hits[:k])
        scored = [(score, 0)]
        for i in range(1, len(self.words) - k + 1):
            score += hits[i + k - 1] - hits[i - 1]
            scored.append((score, i))
        scored.sort(reverse=True)

        best_ratio, best_text = 0.0, None
        for overlap, i in scored[:5]:
            if overlap < k * 0.6:
                break
            a = self.spans[i][0]
            b = self.spans[i + k - 1][1]
            ratio = SequenceMatcher(None, e_low, self.lower[a:b]).ratio()
            if ratio > best_ratio:
                best_ratio, best_text = ratio, self.norm[a:b]
        return best_text if best_ratio >= _FUZZY_THRESHOLD else None


# ---------------------------------------------------------------------------
# Identity documents — deterministic validation of model-extracted fields
# ---------------------------------------------------------------------------

_PLACEHOLDER_RE = re.compile(
    r"\s*(\[.*\]|<.*>|\{.*\}|n/?a|tbd|tba|none|null|nil|pending|unknown|x{3,}|-+|_+|\.+|\?+)\s*",
    re.IGNORECASE,
)
_EMAIL_RE      = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")
_NO_EXPIRY_RE  = re.compile(r"\s*(life\s*time|lifetime|permanent|no\s+expiry|does\s+not\s+expire)\s*", re.IGNORECASE)
_DATE_FORMATS  = [
    "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%d %m %Y",
    "%Y-%m-%d", "%Y/%m/%d", "%Y.%m.%d",
    "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%B-%Y", "%d/%b/%Y", "%d %b, %Y",
    "%b %d %Y", "%B %d %Y",
    "%d/%m/%y", "%d-%m-%y", "%d.%m.%y",
]
_US_DATE_FORMATS = ["%m/%d/%Y", "%m-%d-%Y", "%m/%d/%y"]

# Verhoeff tables (Aadhaar checksum)
_VD = [[0,1,2,3,4,5,6,7,8,9],[1,2,3,4,0,6,7,8,9,5],[2,3,4,0,1,7,8,9,5,6],[3,4,0,1,2,8,9,5,6,7],
       [4,0,1,2,3,9,5,6,7,8],[5,9,8,7,6,0,4,3,2,1],[6,5,9,8,7,1,0,4,3,2],[7,6,5,9,8,2,1,0,4,3],
       [8,7,6,5,9,3,2,1,0,4],[9,8,7,6,5,4,3,2,1,0]]
_VP = [[0,1,2,3,4,5,6,7,8,9],[1,5,7,6,2,8,3,0,9,4],[5,8,0,3,7,9,6,1,4,2],[8,9,1,6,0,4,3,5,2,7],
       [9,4,5,3,1,2,6,8,7,0],[4,2,8,6,5,7,3,9,0,1],[2,7,9,3,8,0,6,4,1,5],[7,0,4,6,9,1,3,2,5,8]]

_INDIAN_ID_TYPES = {"aadhaar", "pan", "voter_id"}
_ID_TYPE_ALIASES = {
    "aadhar": "aadhaar", "aadhaar_card": "aadhaar", "pan_card": "pan",
    "voter": "voter_id", "voterid": "voter_id", "epic": "voter_id",
    "driving_license": "driving_licence", "drivers_license": "driving_licence",
    "driver_license": "driving_licence", "dl": "driving_licence",
}

_IDENTITY_TEXT: dict[str, tuple[str, str]] = {
    "invalid_dob":         ("The date of birth is not a valid calendar date, so the document may be forged or mis-typed.",
                            "Ask for a corrected document or a second ID that confirms the date of birth."),
    "invalid_email":       ("The email address is malformed and cannot be used to contact or verify the person.",
                            "Request a valid email address and verify it with a confirmation link or OTP."),
    "invalid_id_number":   ("The ID number does not match the official format for this ID type, a common sign of tampering or a typing error.",
                            "Verify the ID number against the issuing authority's records before accepting the document."),
    "expired_document":    ("The document has passed its expiry date and is no longer valid proof of identity.",
                            "Ask for a current, unexpired document."),
    "invalid_expiry_date": ("The expiry date is impossible or earlier than the issue date.",
                            "Reject the document or confirm the dates with the issuing authority."),
    "invalid_issue_date":  ("The issue date is impossible or in the future.",
                            "Reject the document or confirm the issue date with the issuing authority."),
    "invalid_phone":       ("The phone number has the wrong length or contains invalid characters.",
                            "Request a valid phone number and verify it with an OTP."),
    "placeholder_fields":  ("One or more fields contain placeholder text instead of real data, so the document is incomplete.",
                            "Ask for a completed document with every field filled in."),
    "mismatched_dates":    ("The validity period between issue and expiry is unusual for an identity document.",
                            "Check the issue and expiry dates against the issuing authority's standard validity period."),
    "missing_address":     ("The address field is printed but left blank, so residence cannot be verified.",
                            "Request proof of address or a completed document."),
    "missing_signature":   ("The signature field is blank, so the holder has not authenticated the document.",
                            "Ask for a signed copy of the document."),
    "missing_name":        ("The holder's name is missing, so the document cannot identify anyone.",
                            "Reject the document and request a complete one."),
    "missing_dob":         ("The date of birth is missing, so age and identity cannot be confirmed.",
                            "Request a document that shows the date of birth."),
    "missing_id_number":   ("The ID number is missing, so the document cannot be verified with the issuer.",
                            "Reject the document and request one that shows the ID number."),
    "missing_expiry":      ("The expiry date is missing, so it is impossible to tell whether the document is still valid.",
                            "Request a document that shows its expiry date."),
}

_FIELD_LABELS = {
    "full_name": "Name", "date_of_birth": "Date of birth", "id_number": "ID number",
    "issue_date": "Issue date", "expiry_date": "Expiry date", "email": "Email",
    "phone": "Phone", "address": "Address", "signature": "Signature",
}


def _clean(v) -> str | None:
    if v is None:
        return None
    return str(v).strip()


def _is_placeholder(v: str | None) -> bool:
    return v is not None and bool(_PLACEHOLDER_RE.fullmatch(v))


def _filled(v: str | None) -> bool:
    return bool(v) and not _is_placeholder(v)


def _parse_date(s: str, us: bool = False) -> date | None:
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s.replace(",", " ")).strip()
    if re.fullmatch(r"(19|20)\d{2}", s):           # year of birth only (e.g. older Aadhaar)
        return date(int(s), 1, 1)
    formats = (_US_DATE_FORMATS + _DATE_FORMATS) if us else _DATE_FORMATS
    for fmt in formats:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _verhoeff_ok(num: str) -> bool:
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def _valid_id(value: str, id_type: str, indian: bool) -> bool:
    compact = re.sub(r"[\s\-/]", "", value.upper())
    if id_type == "aadhaar":
        if re.fullmatch(r"[X*]{8}\d{4}", compact):  # masked Aadhaar
            return True
        return bool(re.fullmatch(r"[2-9]\d{11}", compact)) and _verhoeff_ok(compact)
    if id_type == "pan":
        return bool(re.fullmatch(r"[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z]", compact))
    if id_type == "voter_id":
        return bool(re.fullmatch(r"[A-Z]{3}\d{7}", compact))
    if id_type == "passport":
        pattern = r"[A-Z]\d{7}" if indian else r"[A-Z0-9]{6,9}"
        return bool(re.fullmatch(pattern, compact))
    if id_type == "driving_licence" and indian:
        return bool(re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{9,14}", compact))
    return bool(re.fullmatch(r"[A-Z0-9]{4,20}", compact))


def _valid_phone(value: str, indian: bool) -> bool:
    digits = re.sub(r"[\s\-().]", "", value)
    if digits.startswith("+"):
        digits = digits[1:]
    if not digits.isdigit():
        return False
    if indian:
        return (len(digits) == 10 and digits[0] in "6789") or \
               (len(digits) == 12 and digits.startswith("91")) or \
               (len(digits) == 11 and digits.startswith("0"))
    return 8 <= len(digits) <= 15


def _evaluate_identity(fields: dict, other_fields: dict, unverified: set | None = None) -> list[dict]:
    """
    Turn model-extracted identity fields into checklist results using fixed rules.
    Fields in `unverified` (value not found in the document) are treated as unknown:
    no "invalid" and no "missing" flag is raised for them.
    """
    unverified = unverified or set()
    today   = date.today()
    f       = {k: (None if k in unverified else _clean(fields.get(k))) for k in _FIELD_LABELS}
    id_type = (_clean(fields.get("id_type")) or "other").lower().replace(" ", "_").replace("-", "_")
    id_type = _ID_TYPE_ALIASES.get(id_type, id_type)
    country = (_clean(fields.get("issuing_country")) or "").lower()
    indian  = id_type in _INDIAN_ID_TYPES or "india" in country
    us      = country in {"us", "usa", "u.s.", "u.s.a.", "united states", "united states of america"}

    results: list[dict] = []

    def shown(key: str) -> str:
        v = f[key]
        return f"{_FIELD_LABELS[key]}: {v if v else '(blank)'}"

    def risk(item_id: str, flagged: bool, excerpt: str | None = None) -> None:
        why, rec = _IDENTITY_TEXT[item_id]
        results.append({
            "id": item_id, "status": "present" if flagged else "absent",
            "clause_excerpt": excerpt if flagged else None,
            "why_dangerous": why if flagged else None,
            "recommendation": rec if flagged else None,
        })

    def protection(item_id: str, key: str, required: bool) -> None:
        v = f[key]
        if key in unverified:
            status = "not_applicable"          # model's value wasn't in the document — don't guess
        elif _filled(v):
            status = "present"
        elif v is None and not required:
            status = "not_applicable"          # this ID type has no such field
        else:
            status = "absent"
        why, rec = _IDENTITY_TEXT[item_id]
        flagged = status == "absent"
        results.append({
            "id": item_id, "status": status,
            "clause_excerpt": (shown(key) if v is not None else f"{_FIELD_LABELS[key]}: not found on document") if flagged else None,
            "why_dangerous": why if flagged else None,
            "recommendation": rec if flagged else None,
        })

    # Dates
    dob = issue = expiry = None
    dob_bad = issue_bad = expiry_bad = False
    if _filled(f["date_of_birth"]):
        dob = _parse_date(f["date_of_birth"], us)
        dob_bad = dob is None or dob > today or (today.year - dob.year) > 120
    if _filled(f["issue_date"]):
        issue = _parse_date(f["issue_date"], us)
        issue_bad = issue is None or issue > today
    no_expiry = bool(f["expiry_date"]) and bool(_NO_EXPIRY_RE.fullmatch(f["expiry_date"]))
    if _filled(f["expiry_date"]) and not no_expiry:
        expiry = _parse_date(f["expiry_date"], us)
        expiry_bad = expiry is None or (issue is not None and expiry < issue)

    risk("invalid_dob",         dob_bad,    shown("date_of_birth"))
    risk("invalid_issue_date",  issue_bad,  shown("issue_date"))
    risk("invalid_expiry_date", expiry_bad, shown("expiry_date"))
    risk("expired_document",    expiry is not None and expiry < today, shown("expiry_date"))

    mismatched = False
    if issue and expiry and not issue_bad and not expiry_bad:
        gap_days = (expiry - issue).days
        mismatched = gap_days < 365 or gap_days > 20 * 365 + 5
    risk("mismatched_dates", mismatched,
         f"Issue date: {f['issue_date']} | Expiry date: {f['expiry_date']}")

    # Contact details and ID number
    risk("invalid_email", _filled(f["email"]) and not _EMAIL_RE.fullmatch(f["email"]), shown("email"))
    risk("invalid_phone", _filled(f["phone"]) and not _valid_phone(f["phone"], indian), shown("phone"))
    risk("invalid_id_number",
         _filled(f["id_number"]) and not _valid_id(f["id_number"], id_type, indian),
         shown("id_number"))

    # Placeholders in fields not already covered by a missing_* check
    placeholder_hits = [shown(k) for k in ("email", "phone", "issue_date") if _is_placeholder(f[k])]
    if isinstance(other_fields, dict):
        placeholder_hits += [f"{label}: {val}" for label, val in other_fields.items()
                             if _is_placeholder(_clean(val))]
    risk("placeholder_fields", bool(placeholder_hits), " | ".join(placeholder_hits)[:150] or None)

    # Required / expected fields
    protection("missing_name",      "full_name",     required=True)
    protection("missing_dob",       "date_of_birth", required=True)
    protection("missing_id_number", "id_number",     required=True)
    protection("missing_expiry",    "expiry_date",   required=id_type in {"passport", "driving_licence"})
    protection("missing_address",   "address",       required=False)
    protection("missing_signature", "signature",     required=False)

    return results


def _alnum(s: str) -> str:
    return re.sub(r"[\W_]+", "", s).lower()


def _tokens(s: str) -> str:
    return re.sub(r"[\W_]+", " ", s).lower().strip()


# Fields whose value is an inference or a marker, not text copied from the document.
_UNVERIFIABLE_FIELDS = {"id_type", "issuing_country"}


def _verify_identity_fields(fields: dict, other_fields: dict, text: str) -> tuple[dict, dict, set]:
    """
    Keep only values that really appear in the document (compared letters/digits only,
    so '12/01/1990' matches '12-01-1990'). Returns cleaned copies plus the set of
    field keys whose value could not be found — those are skipped by every check
    rather than being judged on a value the model may have invented.
    """
    doc_compact = _alnum(text)
    doc_tokens  = " " + _tokens(text) + " "
    unverified: set[str] = set()

    def ok(v) -> bool:
        if v is None:
            return True
        s = str(v).strip()
        if s == "":
            return True                     # blank label — nothing to verify
        a = _alnum(s)
        if a == "":
            return True                     # pure punctuation placeholder ('---')
        # Whole-word match ('12/01/1990' == '12-01-1990'; '12' does not match inside '1234')
        if " " + _tokens(s) + " " in doc_tokens:
            return True
        # Spacing-insensitive match for longer values ('1234 5678 9012' == '123456789012')
        return len(a) >= 6 and a in doc_compact

    clean = {}
    for k, v in fields.items():
        if k in _UNVERIFIABLE_FIELDS or (k == "signature" and str(v).strip().lower() == "present"):
            clean[k] = v
        elif ok(v):
            clean[k] = v
        else:
            unverified.add(k)
            logger.info(f"[red_flag_scanner] Ignored identity field '{k}' — value not in document: {v!r}")

    clean_other = {}
    if isinstance(other_fields, dict):
        for k, v in other_fields.items():
            if ok(v):
                clean_other[k] = v
            else:
                logger.info(f"[red_flag_scanner] Ignored other field '{k}' — value not in document: {v!r}")
    return clean, clean_other, unverified


def _extract_results(parsed: dict, doc_type: str, text: str = "") -> list:
    if not isinstance(parsed, dict):
        return []
    if doc_type == "identity_document":
        fields = parsed.get("fields")
        if isinstance(fields, dict) and fields:
            fields, other, unverified = _verify_identity_fields(fields, parsed.get("other_fields") or {}, text)
            return _evaluate_identity(fields, other, unverified)
    results = parsed.get("results", [])
    return results if isinstance(results, list) else []


# ---------------------------------------------------------------------------
# Step 3 — build flags from AI results (severity from hardcoded map)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Protection evidence — before reporting "X is missing", search the FULL
# document text for wording that shows X is actually there. If found, the
# "missing" flag is dropped. Patterns run on lower-cased, whitespace-normalised
# text. Items without a pattern rely on the model alone.
# ---------------------------------------------------------------------------

_S = r"[^.;]{0,120}"   # "within the same sentence"

_PROTECTION_EVIDENCE: dict[str, re.Pattern] = {k: re.compile(v) for k, v in {
    "no_governing_law":         r"governed by|governing law|laws of (the )?(india|republic|state|england|united|[a-z]+ (state|province))|exclusive jurisdiction|courts (at|of|in) ",
    "no_force_majeure":         r"force majeure|acts? of god|beyond (its|their|the|his|her) (reasonable )?control",
    "no_confidentiality":       r"\bconfidential",
    "no_dispute_resolution":    r"mediat|amicabl|dispute resolution|escalat" + _S + r"dispute|dispute" + _S + r"(negotiat|escalat)",
    "no_liability_cap":         r"limitation of liabilit|(aggregate|total|maximum) liabilit|liabilit" + _S + r"(shall not exceed|limited to|capped)|in no event shall" + _S + r"liab",
    "no_cap_on_liability":      r"limitation of liabilit|(aggregate|total|maximum) liabilit|liabilit" + _S + r"(shall not exceed|limited to|capped)|in no event shall" + _S + r"liab",
    "no_termination_clause":    r"terminat" + _S + r"(notice|convenience|for any reason)|(notice|convenience)" + _S + r"terminat",
    "no_payment_terms":         r"payable|invoice|payment terms|due within|within \d+ (\(\w+\) )?days of (receipt|invoice)|net \d+",
    "no_payment_schedule":      r"payable|invoice|milestone" + _S + r"pay|payment schedule|due within",
    "no_notice_period":         r"notice period|\d+ (\(\w+\) )?(days|weeks|months)'? (prior )?(written )?notice|notice of \d+",
    "no_salary_clearly_stated": r"(salary|ctc|compensation|remuneration|stipend|cost to company)" + _S + r"(\d|rs\.?|inr|₹|\$|usd|lakh|per annum)",
    "no_salary_defined":        r"(salary|ctc|compensation|remuneration|stipend|cost to company)" + _S + r"(\d|rs\.?|inr|₹|\$|usd|lakh|per annum)",
    "no_return_destruction":    r"(return|destr|delet|eras)\w*" + _S + r"confidential|confidential" + _S + r"(return|destr|delet|eras)",
    "no_carve_outs":            r"public(ly)? (domain|available|known)|independently developed|already (known|in (the )?(its )?possession)|lawfully (received|obtained)",
    "no_permitted_disclosures": r"required by (any )?(applicable )?(law|court|regulat|government)|court order|subpoena|compelled (by|to)",
    "no_term_defined":          r"(term|period|duration)" + _S + r"\d+ (\(\w+\) )?(years?|months?)|(years?|months?) (from|after) the (effective|date|terminat|expir)",
    "no_leave_policy":          r"\b(leave|leaves|holidays?|vacation|paid time off|pto)\b",
    "no_probation_terms":       r"probation",
    "no_kill_fee":              r"kill fee|cancellation fee|cancel\w*" + _S + r"(pay|compensat|fee)",
    "no_revision_limit":        r"revisions?|rounds? of (changes|edits|feedback)|change requests?",
    "no_ip_licence_back":       r"portfolio",
    "no_sla_penalty":           r"service credits?|penalt|liquidated damages",
    "no_data_protection":       r"data protection|personal data|privacy|gdpr|dpdp|data security|information security",
    "no_ip_ownership":          r"intellectual property|shall (own|vest|belong)|owned by|title (to|in)|work product",
    "no_expense_policy":        r"expenses?|reimburs",
    "no_notice_to_vacate":      r"vacat|terminat" + _S + r"notice|notice" + _S + r"(terminat|quit|vacat)",
    "no_renewal_terms":         r"renew",
}.items()}


def _protection_found(item_id: str, doc_index: "_DocIndex") -> str | None:
    """Return the matching wording if the document appears to contain the protection."""
    pattern = _PROTECTION_EVIDENCE.get(item_id)
    if pattern is None:
        return None
    m = pattern.search(doc_index.lower)
    return doc_index.norm[m.start():m.end() + 60] if m else None


_CAT_ICON = {"dangerous": "🔴", "unusual": "🟠", "missing": "🟡"}
_SORT_ORDER = {"Critical": 0, "High": 1, "Medium": 2}


def _build_flags(results: list, checklist: list[dict], doc_index: _DocIndex | None = None) -> list[dict]:
    """
    Turn checklist answers into flags.
      RISK items (dangerous/unusual) → flagged when status == "present"
      PROTECTION items (missing)     → flagged when status == "absent"
    When doc_index is given (contracts):
      - every RISK flag must quote text that exists in the document, else dropped
      - every "missing" flag is dropped if the full text contains wording for that
        protection (_PROTECTION_EVIDENCE)
    """
    sev_map   = {item["id"]: item["sev"] for item in checklist}
    cat_map   = {item["id"]: item["cat"] for item in checklist}
    label_map = {item["id"]: item["label"] for item in checklist}

    flags = []
    seen: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue

        item_id  = item.get("id", "")
        if item_id not in cat_map or item_id in seen:
            continue                     # unknown or duplicate id → ignore
        seen.add(item_id)

        category = cat_map[item_id]
        status   = item.get("status")
        flagged  = (status == "absent") if category == "missing" else (status == "present")
        if not flagged:
            continue

        excerpt = item.get("clause_excerpt")
        if category == "missing" and doc_index is not None:
            found = _protection_found(item_id, doc_index)
            if found:
                logger.info(f"[red_flag_scanner] Dropped '{item_id}' — document contains: {found!r}")
                continue
            excerpt = None            # a "missing" flag never quotes the document
        if category != "missing" and doc_index is not None:
            verified = doc_index.locate(excerpt or "")
            if verified is None:
                logger.info(f"[red_flag_scanner] Dropped '{item_id}' — excerpt not found in document: {excerpt!r}")
                continue
            excerpt = verified

        flags.append({
            "warning":        f"⚠ {label_map[item_id]}",
            "indicator":      _CAT_ICON.get(category, "⚠"),
            "category":       category,
            "severity":       sev_map[item_id],
            "clause_excerpt": excerpt or "Not present in this contract",
            "why_dangerous":  item.get("why_dangerous")  or "",
            "recommendation": item.get("recommendation") or "",
        })

    flags.sort(key=lambda f: _SORT_ORDER.get(f["severity"], 3))
    return flags


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def scan_red_flags(text: str) -> dict:
    """
    Cached entry point. The same document text returns the same result for
    RED_FLAG_CACHE_TTL_S seconds (default 3600 = 1 hour). The cache key covers the
    full text, the model, the reasoning effort, and _CACHE_VERSION.

    On a cache hit no LLM call is made, so token_usage is reported as 0.
    Failed scans (no checklist results) are never cached.
    """
    model = os.environ.get("RED_FLAG_MODEL", RED_FLAG_MODEL)
    key   = fingerprint(
        "red_flag", _CACHE_VERSION, model,
        os.environ.get("RED_FLAG_REASONING_EFFORT", "low"), text,
    )

    cached = _CACHE.get(key)
    if cached is not None:
        logger.info(f"[red_flag_scanner] cache hit {key[:12]}")
        return _as_cache_hit(cached)

    # Only one scan per document at a time; concurrent duplicates wait for it.
    try:
        async with _CACHE.lock(key):
            cached = _CACHE.get(key)
            if cached is not None:
                logger.info(f"[red_flag_scanner] cache hit {key[:12]} (after wait)")
                return _as_cache_hit(cached)

            result, ok = await _scan_uncached(text)
            if ok:
                _CACHE.set(key, result)
                logger.info(f"[red_flag_scanner] cached {key[:12]} for {_CACHE.ttl}s")
            return result
    finally:
        _CACHE.release_lock(key)


def _as_cache_hit(result: dict) -> dict:
    result["token_usage"] = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    return result


async def _scan_uncached(text: str) -> tuple[dict, bool]:
    """
    Single gpt-4.1 call: detect document type + evaluate full checklist in one shot.
    Returns (result, ok) — ok is False when the model returned no usable results.

    Consistent count guarantee:
    - Fixed checklist per document type → same questions every call
    - AI only answers present/absent/not_applicable → no free-form list
    - Severity comes from hardcoded map → deterministic
    - response_format=json_object → clean JSON every time

    Accuracy safeguards:
    - Every checklist is judged from a fixed signer's perspective (_SIGNER)
    - "missing" questions are phrased positively; flagged when the protection is absent
    - RISK flags must quote text that is actually in the document (_DocIndex.locate)
    - identity documents: model extracts fields, Python validates them (_evaluate_identity)
    """
    messages = _build_single_call_messages(text)
    raw, in_tok, out_tok = await _run_inference_json(messages, "red_flag_scan")
    logger.info(f"[red_flag_scanner] tokens in={in_tok} out={out_tok}")

    parsed   = extract_json_raw(raw) or {}
    slug     = (parsed.get("doc_type") or "general").lower().strip()
    doc_type = _SLUG_TO_CHECKLIST.get(slug, "general")
    checklist = _CHECKLISTS[doc_type]
    results   = _extract_results(parsed, doc_type, text)

    logger.info(f"[red_flag_scanner] doc_type={doc_type} | {len(results)}/{len(checklist)} items returned")

    # Retry if fewer than half the items came back
    if len(results) < len(checklist) // 2:
        logger.warning(f"[red_flag_scanner] Only {len(results)}/{len(checklist)} items — retrying")
        raw, _, _ = await _run_inference_json(messages, "red_flag_scan_retry")
        parsed    = extract_json_raw(raw) or {}
        results   = _extract_results(parsed, doc_type, text)

    if not results:
        logger.error("[red_flag_scanner] No results — returning safe default (not cached)")
        return {
            "document_type":      doc_type,
            "detected_flags":     [],
            "overall_risk_level": "Low",
            "summary": {
                "scanned_items":       len(checklist),
                "document_type":       doc_type.replace("_", " ").title(),
                "total_red_flags":     0,
                "dangerous":           0,
                "unusual":             0,
                "missing_protections": 0,
                "overall_risk":        "Low",
            },
            "token_usage": {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
        }, False

    # Step 3 — build flags (identity results are rule-generated, so no quote check)
    doc_index = None if doc_type == "identity_document" else _DocIndex(text)
    flags = _build_flags(results, checklist, doc_index)

    severities = {f["severity"] for f in flags}
    if "Critical" in severities:  overall = "Critical"
    elif "High"   in severities:  overall = "High"
    elif "Medium" in severities:  overall = "Medium"
    else:                         overall = "Low"

    dangerous = sum(1 for f in flags if f["category"] == "dangerous")
    unusual   = sum(1 for f in flags if f["category"] == "unusual")
    missing   = sum(1 for f in flags if f["category"] == "missing")

    logger.info(
        f"[red_flag_scanner] Done — {len(flags)}/{len(checklist)} flags present | "
        f"dangerous={dangerous} unusual={unusual} missing={missing} | risk={overall}"
    )

    return {
        "document_type":      doc_type,
        "detected_flags":     flags,
        "overall_risk_level": overall,
        "summary": {
            "scanned_items":       len(checklist),
            "document_type":       doc_type.replace("_", " ").title(),
            "total_red_flags":     len(flags),
            "dangerous":           dangerous,
            "unusual":             unusual,
            "missing_protections": missing,
            "overall_risk":        overall,
        },
        "token_usage": {"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
    }, True
