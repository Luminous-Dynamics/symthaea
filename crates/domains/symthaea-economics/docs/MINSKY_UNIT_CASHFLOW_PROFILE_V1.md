# Minsky Unit Cash-Flow Profile v1

**Status:** bounded pure-std analytical kernel; synthetic known-answer tests only.  
**Parent research:** [SYM-FIN-SYS-001 #5605](https://github.com/Luminous-Dynamics/symthaea/issues/5605).  
**Synthetic oracle:** [SYM-FIN-SYS-003 #5607](https://github.com/Luminous-Dynamics/symthaea/issues/5607).  
**Source observation owner:** [Mycelix FIN-SYS-001 #3070](https://github.com/Luminous-Dynamics/mycelix/issues/3070).

## 1. Scope

This profile compares one supported borrower's internal cash flow for a declared period with interest and principal due in the same period.

It supports only these exact subject/basis pairs:

- Non-financial firm + operating cash flow available for debt service.
- Household + disposable cash flow after essential non-debt expenditure.

It deliberately returns `UnsupportedProfile` for sovereigns, financial institutions, sectors, country systems, cross-border networks and global aggregates. Those subjects require distinct cash-flow, monetary-sovereignty, maturity/liquidity, consolidation and aggregation semantics.

The module is a pure classifier primitive. It does not acquire source data, authenticate receipts, construct causal graphs, model balance-sheet networks or authorize policy.

## 2. Evidence and units

Each observation binds:

- named profile ID: `MINSKY_UNIT_CASHFLOW_V1`;
- subject reference and subject kind;
- explicit cash-flow basis and versioned cash-flow measurement-profile ID. V1 only accepts:
  - `FIRM_CFADS_AFTER_OPEX_TAX_WC_MAINTENANCE_V1` for non-financial firms using operating cash flow after cash operating costs, taxes, working-capital investment and maintenance capex, before interest/principal;
  - `HOUSEHOLD_DISPOSABLE_AFTER_ESSENTIAL_NONDEBT_V1` for households using recurring after-tax resources less essential non-debt expenditure, before evaluated debt service.
- three-letter currency code token and minor-unit exponent;
- period identity;
- available cash flow before interest/principal;
- interest and principal due;
- principal actually refinanced/rolled over;
- separately identified new borrowing, asset realization and capitalized interest used to meet/defer interest;
- optional debt stock, retained as context but not used for classification.

Monetary amounts use signed/unsigned-as-appropriate `i128` integer minor units. The caller must ensure all amounts share the same currency, period, consolidation perimeter, valuation basis and evidence frontier. The measurement-profile ID must identify exactly how operating/household cash flow was constructed (including the treatment of taxes, working-capital changes, maintenance capital expenditure and essential expenditure). Source provenance and the transformation receipt remain owned by Mycelix.

A missing coordinate is `None`; an observed zero is `Some(0)`. The distinction is mandatory.

## 3. Unit-level dispositions

Let:

- (C) = internal cash flow available for debt service;
- (I) = interest due in the period;
- (P) = principal due in the period;
- (R_P) = qualified principal actually refinanced;
- (S_I) = qualified non-operating support used to meet/defer interest (new borrowing + asset realization + capitalized interest), where source amounts are non-overlapping.

The v1 candidate rules are:

| Disposition | Required evidence |
|---|---|
| `HedgeFinanceCandidate` | (C \ge I + P) |
| `SpeculativeFinanceCandidate` | (C \ge I), (C < I+P), and (R_P > 0) |
| `PonziFinanceCandidate` | (C < I) and at least one qualified non-operating interest-support source is positive |
| `CashFlowDebtServiceGap` | A cash-flow coverage gap is known, while corresponding rollover/support sources are explicitly observed as zero |
| `NoDebtServiceExposure` | (I = 0) and (P = 0) |
| `Indeterminate` | A required cash-flow, obligation, rollover or support coordinate is missing |
| `UnsupportedProfile` | Subject/basis pair or profile identity is outside this v1 definition |

A positive support source is sufficient to preserve a *candidate* Minsky Ponzi-finance disposition even when other support channels are unobserved; those missing channels remain in `missing_coordinates`. A principal gap with zero interest due cannot produce a Ponzi-finance disposition in this profile.

The classifier records cash-after-interest and cash-after-total-debt-service, the principal gap before refinancing, the residual principal gap after the evidenced rollover, the known interest-support amount, support-evidence completeness, and the residual interest gap when all support channels are observed. It does not silently treat refinancing as operating cash flow or hide a partial funding gap.

## 4. Critical non-equivalences

```text
high debt stock != high debt-service stress
principal rollover != interest shortfall
cash-flow gap != proof of default
Minsky Ponzi finance != criminal Ponzi fraud
unit candidate != sector classification
sector pattern != country classification
country pattern != global monetary-system verdict
financial fragility != inevitable crisis
```

A criminal Ponzi scheme is a separate fraud concept. Investor.gov describes a Ponzi scheme as investment fraud where earlier investors are paid with funds collected from newer investors. This kernel has no representation of investor deception, representations, custody, solicitation, misappropriation or legal elements; it cannot establish such fraud:
https://www.investor.gov/protect-your-investments/fraud/types-fraud/ponzi-scheme

## 5. Relationship to established macro-financial measures

The BIS Debt Service Ratio measures interest plus amortisation as a proportion of income. BIS also cautions that its harmonized DSR estimates rely on simplifying assumptions, including fixed remaining-maturity assumptions; within-country changes are generally more meaningful than comparing absolute levels across countries:
https://data.bis.org/topics/DSR

The IMF sovereign risk/debt-sustainability framework treats solvency and liquidity/rollover risk as distinct but interacting concerns and includes gross financing needs, creditor composition and investor-base vulnerability. Those sovereign considerations are not implemented by this non-financial borrower kernel:
https://www.imf.org/en/About/FAQ/mac-dsa

These measures are inputs to downstream profiles, not Minsky labels.

## 6. Positive and adversarial controls

The unit test corpus includes:

- profitable low-debt firm: hedge candidate;
- very high debt stock but strong same-period coverage: hedge candidate;
- household with declared disposable-cash-flow basis: hedge candidate;
- interest covered with principal rollover: speculative candidate;
- interest shortfall supported by new borrowing: Ponzi-finance candidate;
- asset-realization dependence: Ponzi-finance candidate;
- capitalized-interest dependence: Ponzi-finance candidate;
- interest shortfall with all support sources observed as zero: cash-flow debt-service gap, not Ponzi-finance;
- unknown support or cash flow: indeterminate;
- zero interest with principal rollover: not Ponzi-finance;
- sovereign and financial institution: unsupported under v1;
- currency/unit scaling and exact period/currency identity;
- partial principal refinancing and partial interest support preserve their residual uncovered gaps;
- invalid negative obligations, principal rollover above principal due, interest support above interest due, malformed currency token, missing or subject-mismatched measurement-profile identity and arithmetic overflow.

The hidden-oracle separation and source-independence corpus in #5607 remain a separate qualification layer. This module's unit tests are not that complete oracle tournament.

## 7. Qualification targets and claim ceiling

A future qualified use should add:

1. hidden positive and negative controls for all dispositions;
2. source-dependency deduplication and conflict fixtures;
3. subject-level-to-aggregate composition tests that never average classifications;
4. held-out structural and behavioral variants;
5. explicit sensitivity to interest rates, maturity, growth, FX and asset-price assumptions;
6. a separate literal Ponzi-fraud *synthetic* fixture that remains outside this classifier;
7. a distinct sovereign profile with fiscal capacity, currency denomination, central-bank relationship, investor base, gross financing needs and external constraints.

A test PASS establishes only bounded software behavior under this named profile and frozen fixtures. It does not establish Minsky's universal validity, real-country classification accuracy, fraud, macroeconomic forecast skill, legal status, a causal finding, investment advice, policy wisdom or superiority of any financial system.
