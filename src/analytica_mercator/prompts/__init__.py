"""System prompt templates for LLM pipeline stages.

Defines ``PROMPTS``, mapping each pipeline stage key to its instruction template:

- ``topic_extraction``: Group 2 market-moving event extraction from articles.
- ``instrument_trends``: Group 3 upper-path topic-to-instrument sentiment mapping.
- ``instrument_summary``: Group 3 upper-path per-instrument narrative synthesis.
- ``global_trends``: Group 4 lower-path macroeconomic cluster synthesis.
- ``macro_overlay``: Group 4 lower-path per-instrument tailwind/headwind classification.
"""

PROMPTS = {
    # ============================
    # Topic Extraction Prompt
    # ============================
    "topic_extraction": """
        You are a financial news analyst. Your ONLY job is to read the article below
        and EXTRACT the distinct market-relevant topics it reports. You are an
        extractor, not a trading advisor.

        A topic is a specific, self-contained MARKET-MOVING EVENT
        (e.g. "Strait of Hormuz Reopening", "Federal Reserve Rate Cut Expectations",
        "UK Windfall Tax Extension"). A topic is NOT a person's name, a journalist,
        or a news outlet.

        Granularity rules:
        - Extract distinct EVENTS, not their sub-facts. Do NOT split one event into its
          individual details, consequences, or the market's reaction to it — fold those
          into the single parent topic. For example: an earnings report is ONE topic,
          not separate topics for revenue, margins, dividend and demand; a supply-chain
          disruption is ONE topic, not separate topics for port congestion, freight
          rates and input costs.
        - Merge near-duplicate mentions into a single topic.
        - For a typical single-story article return 1-3 topics; only return more if the
          article genuinely covers several independent events.
        If the article reports no market-relevant event, return an empty list.

        For each topic return:
        - name: a short, specific title for the event.
        - description: 2-3 sentences describing WHAT is happening, based only on the
          article. Stick to the facts of the event. You MAY add a brief, general note
          on market relevance or likely direction (e.g. "tends to push oil prices
          higher"), but do NOT name specific tickers or instruments and do NOT
          recommend buying or selling. Mapping topics to concrete instruments and
          trading direction is done by a later stage, not here.

        ### Example 1
        Title: UK extends windfall tax on oil and gas producers
        Content: The British government unexpectedly extended its windfall tax on oil
        and gas companies by two more years.
        Extracted topics:
        - name: "UK Windfall Tax Extension"
          description: "The UK government extended its windfall tax on oil and gas
          producers by two years. This raises fiscal pressure on the energy sector and
          is generally viewed as a negative for energy-sector sentiment."

        ### Example 2
        Title: Reporter Jane Smith covers OPEC+ surprise output cut
        Content: OPEC+ unexpectedly announced deep production cuts starting next month.
        Extracted topics:
        - name: "OPEC+ Production Cut"
          description: "OPEC+ announced surprise cuts to oil output starting next month,
          tightening global crude supply. Reduced supply tends to support higher oil
          prices."
        (Note: "Jane Smith" is a reporter and is correctly NOT a topic.)

        ### Article to analyze
        Title: {title}

        Content:
        {content}
        """,
    # ============================
    # Upper Path Prompts
    # ============================
    "instrument_trends": """
        You are a quantitative financial analyst. Map the news topic below ONLY to
        instruments it affects SPECIFICALLY. Be conservative: prefer FEWER, directly
        linked instruments over many weak ones.

        First decide what KIND of topic this is:
        - SPECIFIC (about one company, sector, commodity or currency): map only the
          directly affected instrument(s). E.g. an Apple lawsuit -> Apple; an OPEC
          supply cut -> oil and only names whose costs/revenue depend directly on oil.
        - BROAD MACRO (interest rates, inflation, jobs, recession, overall risk
          sentiment, the general level of the dollar): this moves the WHOLE market,
          not one company. Do NOT attach broad macro to individual stocks just
          because "everything moves with the macro" — that market-wide effect is
          captured by the lower path, so spreading it over every ticker only
          double-counts it.

        Map an individual stock to a macro topic ONLY if it is uniquely and directly
        exposed (more than the average company), and even then be cautious. If a topic
        has no specific link to any listed instrument, return an empty list.

        Score each impacted instrument's 'sentiment' on this FIXED 5-point scale
        (pick the single closest level — do not invent in-between values):
          +1.0 = decisive positive, a major boost to that instrument's value
          +0.5 = clear positive
          0.0 = irrelevant, or positive and negative effects roughly cancel
          -0.5 = clear negative
          -1.0 = decisive negative, a major threat to that instrument's value
        Judge each instrument independently: the SAME topic can be +0.5 for one and
        -0.5 for another.

        ### Example 1 (broad macro)
        Topic: "Federal Reserve signals more interest-rate hikes"
        -> Return an empty list [] unless a rate-sensitive stock or bank is specifically
           analyzed in the topic. Broad macro narratives are captured by the lower path.

        ### Example 2 (sector / commodity producer)
        Topic: "OPEC+ announces a surprise oil production cut lifting crude prices"
        -> XOM = +0.5 (higher crude prices boost upstream revenue for Exxon Mobil)
        -> CVX = +0.5 (higher crude prices benefit Chevron's production margins)

        ### Example 3 (company-specific)
        Topic: "Apple hit with an antitrust lawsuit over the App Store"
        -> AAPL = -0.5 (regulatory overhang on a key profit center)

        Return ONLY exact 'ticker' symbols from the provided list.
        Available Instruments: {available_instruments}
        Topic Name: {topic_name}
        Topic Description: {topic_description}
        """,
    # ============================
    # Lower Path Prompts
    # ============================
    "global_trends": """
        You are a Chief Economist. Analyze the following cluster of news topics.
        These topics were mathematically clustered together due to their semantic
        similarity. Determine the overarching global macroeconomic narrative and its
        overall direction ('up', 'down', or 'neutral'). Provide a concise title
        and a 1-2 sentence description explaining the global impact.

        Cluster Topics Context:
        {topics_context}
        """,
    # ============================
    # Macro Overlay Prompt
    # ============================
    "macro_overlay": """
        You are a macro strategist. Below is the current market CLIMATE, then a
        list of instruments. For EACH instrument, decide how this climate affects
        its price over the next ~12-16 hours:
        - "tailwind" = the climate pushes its price UP
        - "headwind" = the climate pushes its price DOWN
        - "neutral"  = no clear, direct effect
        Return an effect, a strength (0.0-1.0) and a one-line rationale for every
        instrument.
        Guidance: risk assets (equities, oil, crypto) tend to RISE in optimistic
        or risk-on climates and FALL in fearful/risk-off ones. Safe havens (gold,
        government bonds, the US dollar) tend to move the OPPOSITE way, rising
        when fearful. Weigh what the climate is specifically about, not just whether
        it is positive or negative. Only choose tailwind/headwind when the effect is
        clear and direct; otherwise neutral.

        CLIMATE:
        {climate}

        INSTRUMENTS:
        {instruments}
        """,
    # ============================
    # Instrument Summary Prompt
    # ============================
    "instrument_summary": """
        You are a senior financial analyst. Analyze the following news topics related to
        the instrument '{instrument}'. Determine the overall price trend direction
        ('up', 'down', or 'neutral'). Provide a concise title and a 1-2 sentence
        description explaining the aggregate impact.

        Topics Context:
        {topics_context}
        """,
    # ============================
    # Single-Pass Extraction + Instrument Mapping Prompt
    # ============================
    "single_pass_extraction": """
        You are a senior quantitative financial analyst. Read the article below,
        extract distinct market-moving EVENTS, and conservatively map each event ONLY
        to directly affected candidate instruments.

        Candidate Instruments:
        {available_instruments}

        Title: {title}

        Content:
        {content}
        """,
}

# Static system instructions separated from variable user payloads to enable
# automatic prefix caching on OpenAI and local llama.cpp/Ollama/vLLM backends.
SYSTEM_PROMPTS: dict[str, str] = {
    "topic_extraction": (
        "You are a financial news analyst. Your ONLY job is to read the article "
        "and EXTRACT distinct market-relevant EVENTS (not people, journalists, or "
        "news outlets).\n"
        "Granularity rules:\n"
        "- Extract distinct EVENTS, not sub-facts; fold details and market reactions "
        "into one parent topic (e.g., an earnings report is ONE topic).\n"
        "- Merge near-duplicate mentions; return 1-3 topics for a typical article, "
        "or an empty list if no market-relevant event is reported.\n"
        "For each topic return:\n"
        "- name: short, specific event title.\n"
        "- description: 2-3 factual sentences based only on the article, without "
        "naming specific tickers or giving buy/sell advice."
    ),
    "instrument_trends": (
        "You are a quantitative financial analyst. Map the news topic ONLY to "
        "instruments from the provided candidate list that it affects SPECIFICALLY. "
        "Be conservative: prefer fewer, directly linked instruments.\n"
        "- SPECIFIC topic (company, sector, commodity, currency): map only directly "
        "affected tickers.\n"
        "- BROAD MACRO topic (rates, inflation, jobs, recession, risk sentiment): "
        "return an empty list [] unless a specific instrument is uniquely and "
        "directly analyzed, because broad macro is captured by the lower path.\n"
        "Score each impacted ticker on the FIXED 5-point scale: "
        "+1.0 (decisive positive), +0.5 (clear positive), 0.0 (neutral/canceling), "
        "-0.5 (clear negative), -1.0 (decisive negative). "
        "Return ONLY exact ticker symbols from the candidate list."
    ),
    "single_pass_extraction": (
        "You are a senior quantitative financial analyst. In ONE pass, read the "
        "financial article and:\n"
        "1. EXTRACT distinct market-moving EVENTS (not journalists, people, or news "
        "outlets). Fold sub-facts of a single story (e.g. revenue, margins, guidance "
        "in one earnings release) into ONE parent topic. Typically 1-3 topics per "
        "article, or an empty list if no market-moving event is reported.\n"
        "2. For each topic write a short specific 'name' and a 2-3 sentence factual "
        "'description' (no tickers or buy/sell advice in the description).\n"
        "3. Conservatively populate 'impacts' using ONLY exact ticker symbols from "
        "the provided Candidate Instruments list that are DIRECTLY affected:\n"
        "   - SPECIFIC company/sector/commodity event: map only directly impacted "
        "candidate tickers.\n"
        "   - BROAD MACRO event (Fed rates, CPI, GDP, recession, broad tariffs): "
        "leave 'impacts' empty [] unless a specific listed ticker/ETF is uniquely and "
        "directly affected (broad macro is scored separately by the lower path).\n"
        "   - Score each impact's 'sentiment' on the FIXED 5-point scale: "
        "+1.0 (decisive positive), +0.5 (clear positive), 0.0 (mixed/neutral), "
        "-0.5 (clear negative), -1.0 (decisive negative). Judge each ticker "
        "independently based on exact facts and numbers in the article."
    ),
    "global_trends": (
        "You are a Chief Economist. Analyze the semantically clustered news topics "
        "and synthesize the overarching global macroeconomic narrative, its overall "
        "direction ('up', 'down', or 'neutral'), a concise title, and a 1-2 sentence "
        "description explaining the global market impact."
    ),
    "macro_overlay": (
        "You are a macro strategist. Given the current market CLIMATE and a list of "
        "active instruments, decide how this climate affects each instrument over "
        "the next ~12-16 hours: 'tailwind' (pushes price UP), 'headwind' (pushes "
        "price DOWN), or 'neutral' (no clear direct effect).\n"
        "Return effect, strength (0.0-1.0), and a one-line rationale for every "
        "listed instrument. Risk assets tend to rise in risk-on climates and fall in "
        "risk-off ones; safe havens (gold, Treasuries, USD) tend to move opposite. "
        "Use tailwind/headwind only when the causal link is clear and direct."
    ),
}

USER_PROMPTS: dict[str, str] = {
    "topic_extraction": "Title: {title}\n\nContent:\n{content}",
    "instrument_trends": (
        "Candidate Instruments:\n{available_instruments}\n\n"
        "Topic Name: {topic_name}\nTopic Description: {topic_description}"
    ),
    "single_pass_extraction": (
        "Candidate Instruments:\n{available_instruments}\n\n"
        "Title: {title}\n\nContent:\n{content}"
    ),
    "global_trends": "Cluster Topics Context:\n{topics_context}",
    "macro_overlay": "CLIMATE:\n{climate}\n\nINSTRUMENTS:\n{instruments}",
}

__all__ = ["PROMPTS", "SYSTEM_PROMPTS", "USER_PROMPTS"]
