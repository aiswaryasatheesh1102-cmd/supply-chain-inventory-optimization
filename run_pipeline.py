"""Run the whole project end to end:  python run_pipeline.py

Steps: generate data (if missing) -> ABC-XYZ -> forecast back-test -> policy design and
out-of-sample simulation -> supplier scorecard -> charts -> Excel report -> summary.json
"""
from __future__ import annotations

import json

import pandas as pd

from src import abc_xyz, charts, config as C, excel_report, forecasting, policies, supplier_scorecard
from src.data_io import load_data
from src.generate_data import generate
from src.simulation import build_sim_inputs, simulate


def main() -> dict:
    if not (C.DATA_DIR / "daily_demand.csv").exists():
        print("Generating synthetic data ...")
        generate()
    C.OUT_DIR.mkdir(exist_ok=True)
    data = load_data()

    # 1. ABC-XYZ (year 1)
    cls = abc_xyz.classify(data)
    cnt, share = abc_xyz.matrix(cls)

    # 2. forecasting back-test
    per_sku_fc, fc_agg, _, _ = forecasting.backtest(data)

    # 3. policies, evaluated out of sample (year 2)
    sim = build_sim_inputs(data)
    ev = policies.evaluate_all(data, cls, sim)
    res = ev["results"]
    snapshot = policies.parameter_snapshot(data, cls)

    # 3b. breakdown by ABC class
    abc = cls.set_index("sku_id")["abc"]
    def agg(df, name):
        g = df.groupby(abc.loc[df.index])
        return pd.DataFrame({f"inv_{name}": g["avg_inventory_value"].sum() / 1e5,
                             f"fill_{name}": g["sold"].sum() / g["demanded"].sum(),
                             f"cost_{name}": g["total_cost"].sum() / 1e5})
    by_class = pd.concat([agg(res["current"], "current"), agg(res["optimized"], "optimized")], axis=1)
    by_class = by_class[["inv_current", "inv_optimized", "fill_current", "fill_optimized",
                         "cost_current", "cost_optimized"]]

    sens = policies.cost_sensitivity(res["current"], res["optimized"])
    robust = policies.seed_robustness(data, cls, 20)

    # 4. suppliers
    sc = supplier_scorecard.scorecard(data, snapshot)

    # 5. example SKU trace: top-revenue class-A SKU from the longest-lead-time supplier
    sup_lt = data.pos.groupby("supplier_id")["actual_lead_days"].mean()
    long_sup = sup_lt.idxmax()
    cand = cls[(cls["abc"] == "A") & (cls["sku_id"].map(data.skus["supplier_id"]) == long_sup)]
    if cand.empty:
        cand = cls[cls["abc"] == "A"]
    ex = cand.iloc[0]["sku_id"]
    from src import policies as P
    t_cur = simulate(data, sim, P.make_uniform_fn(data, *C.UNIFORM_BASELINE), C.FY1_END, C.N_DAYS, trace={ex})
    t_opt = simulate(data, sim, P.make_optimized_fn(data, cls), C.FY1_END, C.N_DAYS, trace={ex})

    # 6. charts
    charts.pareto(cls)
    charts.abc_xyz_matrix(cnt, share)
    charts.forecast_accuracy(fc_agg)
    charts.policy_comparison(ev["summary"])
    charts.by_class(by_class)
    charts.supplier_scorecard(sc)
    lt_ex = sup_lt[data.skus.loc[ex, "supplier_id"]]
    charts.sku_trace(ex, f"Class A, supplier {data.skus.loc[ex, 'supplier_id']} (avg lead time {lt_ex:.0f} days)",
                     t_cur.attrs["traces"][ex], t_opt.attrs["traces"][ex],
                     pd.Timestamp(C.START_DATE) + pd.Timedelta(days=C.FY1_END))

    # 7. Excel + tables
    excel_report.build(C.OUT_DIR / "inventory_optimization_report.xlsx", ev["summary"], ev["best_uniform"],
                       snapshot, cls, fc_agg, sc, by_class, robust, sens)
    snapshot.to_csv(C.OUT_DIR / "sku_policy_parameters.csv", index=False)
    sc.to_csv(C.OUT_DIR / "supplier_scorecard.csv", index=False)
    ev["grid"].to_csv(C.OUT_DIR / "uniform_rule_grid_search.csv", index=False)

    out = dict(
        best_uniform_rule=dict(reorder_days=ev["best_uniform"][0], order_days=ev["best_uniform"][1]),
        policy_summary=ev["summary"],
        by_class=by_class.round(4).reset_index().to_dict("records"),
        forecast=fc_agg.drop(columns="label").round(4).reset_index().to_dict("records"),
        abc_counts=cnt.to_dict(), abc_revenue_share=share.round(4).to_dict(),
        robustness=dict(saving_mean=float(robust.cost_saving_pct.mean()), saving_min=float(robust.cost_saving_pct.min()),
                        saving_max=float(robust.cost_saving_pct.max()),
                        inventory_change_mean=float(robust.inventory_change_pct.mean()),
                        scenarios_optimized_cheaper=int((robust.cost_saving_pct > 0).sum()), n=len(robust)),
        sensitivity_saving_range=[float(sens.saving_pct.min()), float(sens.saving_pct.max())],
        example_sku=ex,
        suppliers=sc[["supplier_id", "supplier_name", "score", "tier", "on_time_pct", "spend_share", "ss_share"]]
            .round(4).to_dict("records"),
    )
    (C.OUT_DIR / "summary.json").write_text(json.dumps(out, indent=2, default=float))
    return out


if __name__ == "__main__":
    r = main()
    s = r["policy_summary"]
    c, o = s["current"], s["optimized"]
    print(f"Best single uniform rule: reorder at {r['best_uniform_rule']['reorder_days']}d, order {r['best_uniform_rule']['order_days']}d")
    print(f"Inventory value : Rs {c['avg_inventory_value']/1e5:,.1f} lakh -> Rs {o['avg_inventory_value']/1e5:,.1f} lakh "
          f"({o['avg_inventory_value']/c['avg_inventory_value']-1:+.1%})")
    print(f"Fill rate       : {c['fill_rate']:.2%} -> {o['fill_rate']:.2%}")
    print(f"Total cost      : Rs {c['total_cost']/1e5:,.1f} lakh -> Rs {o['total_cost']/1e5:,.1f} lakh "
          f"({o['total_cost']/c['total_cost']-1:+.1%})")
    rb = r["robustness"]
    print(f"Robustness      : saving {rb['saving_min']:.1%} to {rb['saving_max']:.1%} across {rb['n']} scenarios")
    print("Outputs written to", C.OUT_DIR)
