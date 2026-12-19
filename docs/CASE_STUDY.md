# Case study: cutting inventory cost without hurting service

**Setting.** A multi-category retailer/distributor (150 SKUs, 13 suppliers, synthetic data) manages every SKU with one rule: reorder at 14 days of cover, order 30 days of demand.

**Problem.** Fast movers tie up too much cash, long-lead-time suppliers cause stockouts, and nobody can say which SKUs or suppliers matter most.

**Approach.**
1. Segmented SKUs with ABC-XYZ (value x demand predictability).
2. Back-tested five forecasting methods on 13 held-out weeks.
3. Set safety stock, reorder point and EOQ per SKU from demand and lead-time variability, with service levels by class (98 / 95 / 90%).
4. Designed everything on year 1 and tested it on year 2 in a daily simulation, against the current rule and against the best single uniform rule found by grid search.
5. Scored suppliers and linked their reliability to the safety stock they force.

**Key insights.**
- 27% of SKUs earn 80% of revenue; 29 stable class-A SKUs alone earn 60%.
- The current 14 / 30 rule is already the best single rule among 35 tried. The gain comes from treating SKUs differently, not from tuning one rule.
- Three at-risk suppliers get 24% of spend but force 43% of safety-stock value; one import supplier alone forces 22%.

**Recommendation.** Move to class-based service levels with SKU-specific parameters refreshed every four weeks; release stock from class A first; open lead-time and reliability reviews with the three at-risk suppliers.

**Impact (year 2, out-of-sample, synthetic data).**

| | Current | Optimised |
|---|---|---|
| Average inventory value | ₹171.2 lakh | ₹126.9 lakh (-26%) |
| Fill rate | 99.4% | 99.7% |
| Lost-sale margin | ₹19.8 lakh | ₹2.9 lakh (-85%) |
| Total cost | ₹81.5 lakh | ₹50.6 lakh (-38%) |

Cheaper in 20 of 20 random lead-time scenarios (savings 31% to 38%).

**Limits.** Synthetic data, one demand realisation, lost-sales assumption, no capacity or shelf-life constraints. See the README.
