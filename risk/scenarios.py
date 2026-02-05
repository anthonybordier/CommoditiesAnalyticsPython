"""
Scenario analysis for commodities portfolios.

Provides tools for stress testing and scenario generation.
"""

import numpy as np
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass


@dataclass
class Scenario:
    """
    A market scenario.

    Attributes:
        name: Scenario name
        forward_shift: Shift to forward curve (absolute or relative)
        vol_shift: Shift to vol curve (absolute)
        rate_shift: Shift to rates
        is_relative_fwd: If True, forward_shift is relative
    """
    name: str
    forward_shift: float = 0.0
    vol_shift: float = 0.0
    rate_shift: float = 0.0
    is_relative_fwd: bool = True


@dataclass
class ScenarioResult:
    """
    Result of a scenario analysis.

    Attributes:
        scenario: The scenario that was run
        base_value: Portfolio value in base case
        scenario_value: Portfolio value in scenario
        pnl: Profit/loss (scenario - base)
        pnl_percent: P&L as percentage of base value
    """
    scenario: Scenario
    base_value: float
    scenario_value: float
    pnl: float = 0.0
    pnl_percent: float = 0.0

    def __post_init__(self):
        self.pnl = self.scenario_value - self.base_value
        if self.base_value != 0:
            self.pnl_percent = 100 * self.pnl / abs(self.base_value)


class ScenarioAnalyzer:
    """
    Analyze portfolio under different scenarios.
    """

    # Standard scenarios
    STANDARD_SCENARIOS = [
        Scenario("Base", 0.0, 0.0, 0.0),
        Scenario("Fwd +10%", 0.10, 0.0, 0.0),
        Scenario("Fwd -10%", -0.10, 0.0, 0.0),
        Scenario("Fwd +20%", 0.20, 0.0, 0.0),
        Scenario("Fwd -20%", -0.20, 0.0, 0.0),
        Scenario("Vol +5%", 0.0, 0.05, 0.0),
        Scenario("Vol -5%", 0.0, -0.05, 0.0),
        Scenario("Vol +10%", 0.0, 0.10, 0.0),
        Scenario("Fwd +10%, Vol +5%", 0.10, 0.05, 0.0),
        Scenario("Fwd -10%, Vol +5%", -0.10, 0.05, 0.0),
    ]

    def __init__(self, scenarios: Optional[List[Scenario]] = None):
        """
        Initialize scenario analyzer.

        Args:
            scenarios: List of scenarios to analyze (uses standard if None)
        """
        self.scenarios = scenarios if scenarios else self.STANDARD_SCENARIOS

    def analyze(
        self,
        pricer: Callable,
        market,
        discount_curve,
        pricing_date: float
    ) -> List[ScenarioResult]:
        """
        Run scenario analysis.

        Args:
            pricer: Pricing function (market, discount_curve, date) -> value
            market: Base market data
            discount_curve: Base discount curve
            pricing_date: Valuation date

        Returns:
            List of ScenarioResults
        """
        # Base value
        base_value = pricer(market, discount_curve, pricing_date)

        results = []
        for scenario in self.scenarios:
            # Apply scenario to market
            scenario_market = self._apply_scenario(market, scenario)
            scenario_dc = discount_curve

            if scenario.rate_shift != 0:
                scenario_dc = discount_curve.shift(scenario.rate_shift)

            # Price in scenario
            scenario_value = pricer(scenario_market, scenario_dc, pricing_date)

            results.append(ScenarioResult(
                scenario=scenario,
                base_value=base_value,
                scenario_value=scenario_value
            ))

        return results

    def _apply_scenario(self, market, scenario: Scenario):
        """Apply scenario shifts to market."""
        shifted = market

        if scenario.forward_shift != 0:
            if scenario.is_relative_fwd:
                spot = market.get_forward(market.today)
                abs_shift = spot * scenario.forward_shift
                shifted = shifted.shift_forward(abs_shift, additive=True)
            else:
                shifted = shifted.shift_forward(scenario.forward_shift, additive=True)

        if scenario.vol_shift != 0:
            shifted = shifted.shift_vol(scenario.vol_shift, additive=True)

        return shifted

    def to_table(self, results: List[ScenarioResult]) -> str:
        """
        Format results as a text table.

        Args:
            results: List of scenario results

        Returns:
            Formatted table string
        """
        lines = []
        lines.append(f"{'Scenario':<25} {'Value':>12} {'P&L':>12} {'P&L %':>8}")
        lines.append("-" * 60)

        for r in results:
            lines.append(
                f"{r.scenario.name:<25} "
                f"{r.scenario_value:>12.2f} "
                f"{r.pnl:>12.2f} "
                f"{r.pnl_percent:>7.2f}%"
            )

        return "\n".join(lines)


def create_stress_scenarios(
    forward_shocks: List[float],
    vol_shocks: List[float]
) -> List[Scenario]:
    """
    Create grid of stress scenarios.

    Args:
        forward_shocks: List of forward shocks (relative)
        vol_shocks: List of vol shocks (absolute)

    Returns:
        List of Scenario objects for all combinations
    """
    scenarios = [Scenario("Base", 0.0, 0.0, 0.0)]

    for fwd in forward_shocks:
        for vol in vol_shocks:
            if fwd == 0 and vol == 0:
                continue
            name = f"Fwd {fwd:+.0%}, Vol {vol:+.0%}"
            scenarios.append(Scenario(name, fwd, vol, 0.0))

    return scenarios


def historical_scenario_analysis(
    pricer: Callable,
    market,
    discount_curve,
    pricing_date: float,
    historical_returns: np.ndarray,
    confidence_levels: List[float] = [0.95, 0.99]
) -> Dict[str, float]:
    """
    Run historical scenario analysis.

    Args:
        pricer: Pricing function
        market: Base market
        discount_curve: Discount curve
        pricing_date: Valuation date
        historical_returns: Array of historical daily returns
        confidence_levels: VaR confidence levels

    Returns:
        Dictionary with VaR estimates
    """
    base_value = pricer(market, discount_curve, pricing_date)

    # Apply each historical return as a scenario
    pnls = []
    spot = market.get_forward(pricing_date)

    for ret in historical_returns:
        shock = spot * ret
        scenario_mkt = market.shift_forward(shock, additive=True)
        scenario_value = pricer(scenario_mkt, discount_curve, pricing_date)
        pnls.append(scenario_value - base_value)

    pnls = np.array(pnls)

    results = {
        "base_value": base_value,
        "mean_pnl": np.mean(pnls),
        "std_pnl": np.std(pnls),
        "min_pnl": np.min(pnls),
        "max_pnl": np.max(pnls)
    }

    for cl in confidence_levels:
        var = np.percentile(pnls, (1 - cl) * 100)
        results[f"var_{int(cl*100)}"] = -var  # Positive number for loss

    return results
