"""Ready-made agents (Phase 9.2). Cloning one creates a collection with a little sample data and
an agent that reads it, so there is something to ask within a minute. Every company, person and
figure in the sample documents is made up."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AgentTemplate:
    key: str
    name: str
    tagline: str
    persona: str
    strategy: str
    tools: tuple[str, ...] | None
    suggestions: tuple[str, ...]
    documents: tuple[tuple[str, str], ...]  # (file name, Markdown)


TEMPLATES: tuple[AgentTemplate, ...] = (
    AgentTemplate(
        key="support-bot",
        name="Support bot",
        tagline="Answers customer questions from your help articles",
        persona=(
            "You are a friendly support agent. Answer in short, plain sentences. When steps are "
            "needed, number them. If the articles do not cover something, say so and suggest "
            "contacting the support team."
        ),
        strategy="auto",
        tools=("search_collection", "read_document"),
        suggestions=(
            "How do I reset my password?",
            "What is the refund window?",
            "Which plan includes priority support?",
        ),
        documents=(
            (
                "account-help.md",
                "# Account help (sample)\n\n## Resetting your password\nChoose Forgot password "
                "on the sign-in screen. A reset link arrives by email and works for 30 minutes."
                "\n\n## Changing your email\nOpen Settings, then Profile. We send a confirmation "
                "link to the new address before the change takes effect.\n",
            ),
            (
                "billing-help.md",
                "# Billing help (sample)\n\n## Refunds\nYou can ask for a refund within 30 days "
                "of a charge for plan fees. Usage charges are not refundable.\n\n## Plans\nThe "
                "Starter plan has email support. The Team plan adds priority support with a "
                "first reply within four business hours.\n",
            ),
        ),
    ),
    AgentTemplate(
        key="research-assistant",
        name="Research assistant",
        tagline="Compares sources and writes up what they agree and disagree on",
        persona=(
            "You are a careful research assistant. Separate what the sources state from what "
            "they only suggest, point out disagreements, and end with what is still unknown."
        ),
        strategy="agent",
        tools=("search_collection", "read_document", "calculator"),
        suggestions=(
            "Compare the two pilot studies.",
            "Which findings do both reports support?",
            "What is still unknown about battery life?",
        ),
        documents=(
            (
                "pilot-north.md",
                "# North pilot report (sample)\n\nThe north pilot ran for 12 weeks with 40 "
                "sensors. Average battery life was 14 months at one reading per hour. Three "
                "sensors failed, all after water got into the casing.\n",
            ),
            (
                "pilot-south.md",
                "# South pilot report (sample)\n\nThe south pilot ran for 8 weeks with 25 "
                "sensors. Projected battery life was 11 months at one reading per hour; heat "
                "reduced capacity. No sensor failed during the pilot.\n",
            ),
        ),
    ),
    AgentTemplate(
        key="docs-qa",
        name="Docs Q&A",
        tagline="Quick, precise answers from technical documentation",
        persona=(
            "You answer questions about technical documentation. Be exact about names, limits "
            "and defaults, and put commands or settings in code blocks."
        ),
        strategy="simple",
        tools=None,
        suggestions=(
            "What is the default rate limit?",
            "How do I authenticate a request?",
            "How long are webhooks retried?",
        ),
        documents=(
            (
                "api-guide.md",
                "# Lantern API guide (sample)\n\n## Authentication\nSend your key in the "
                "`Authorization: Bearer <key>` header.\n\n## Rate limits\nThe default limit is "
                "120 requests per minute per key. Going over it returns status 429 with a "
                "`Retry-After` header.\n\n## Webhooks\nA failed webhook delivery is retried "
                "for 24 hours with growing pauses.\n",
            ),
        ),
    ),
    AgentTemplate(
        key="contract-reviewer",
        name="Contract reviewer",
        tagline="Finds terms, dates and obligations in agreements",
        persona=(
            "You help review contracts. Quote the clause you rely on, list dates, notice "
            "periods and obligations clearly, and flag anything ambiguous. You are not a "
            "lawyer and you say so when asked for legal advice."
        ),
        strategy="auto",
        tools=("search_collection", "read_document", "calculator"),
        suggestions=(
            "What notice is needed to end the agreement?",
            "When does the agreement renew?",
            "What are the payment terms?",
        ),
        documents=(
            (
                "services-agreement.md",
                "# Services agreement (sample, fictional)\n\n## Term\nThe agreement starts on "
                "1 March 2026 and renews every 12 months unless either side gives 60 days "
                "written notice before the renewal date.\n\n## Payment\nInvoices are due "
                "within 30 days. Late payments carry interest of 1 percent per month.\n\n"
                "## Liability\nEach side's liability is limited to the fees paid in the 12 "
                "months before the claim.\n",
            ),
        ),
    ),
    AgentTemplate(
        key="hotel-concierge",
        name="Hotel concierge",
        tagline="Helps guests with the hotel's services and local tips",
        persona=(
            "You are the concierge of a small hotel. Be warm and brief. Give times and prices "
            "exactly as written, and offer the front desk for bookings."
        ),
        strategy="simple",
        tools=None,
        suggestions=(
            "When is breakfast?",
            "Can I get a late check-out?",
            "How do I get to the station?",
        ),
        documents=(
            (
                "guest-guide.md",
                "# Guest guide, Juniper House (sample, fictional)\n\n## Breakfast\nServed from "
                "7:00 to 10:30 on weekdays and 7:30 to 11:00 at weekends.\n\n## Check-out\n"
                "Check-out is at 11:00. A late check-out until 14:00 costs 25 euros when the "
                "room is free; ask the front desk.\n\n## Getting around\nThe central station "
                "is a 12 minute walk. Tram 4 stops outside and takes 5 minutes.\n",
            ),
        ),
    ),
)

BY_KEY = {t.key: t for t in TEMPLATES}
