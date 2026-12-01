"""Additional forecast, regularized VAR and residual-bootstrap comparisons."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

import data
import extra
import forecast
import network
from simulation import sim_gfevd

RATIOS = np.geomspace(1.0, 0.001, 12)
MIX = 0.5
OLD_DATES = ["2014-01-17", "2014-04-04", "2015-06-26"]


def inputs(args, work):
    if args.csmar_dir:
        data.convert(args.csmar_dir, work)
        import duckdb

        files = json.loads(
            (Path(__file__).parent / "config/inputs.json").read_text()
        )["files"]
        paths = []
        for f in files:
            if f["name"].startswith("TRD_"):
                paths.append(
                    str(work / "stock_daily" / Path(f["name"]).with_suffix(".parquet"))
                )
        with duckdb.connect() as con:
            con.from_parquet(paths).create_view("stocks")
            con.execute(
                "SELECT DISTINCT Trddt AS date FROM stocks WHERE Trddt BETWEEN DATE '2013-01-01' AND DATE '2025-12-31' ORDER BY date"
            ).df().to_csv(work / "trading_calendar.csv", index=False)
        records = data.index_candidates(args.csmar_dir, work)
        data.index_extract(records, work)
        data.index_merge(work)
        data.portfolios(args.csmar_dir, work)
    else:
        shutil.copyfile(args.returns_csv, work / "returns.csv")
        shutil.copyfile(args.market_csv, work / "index.csv")
    returns = pd.read_csv(work / "returns.csv")
    market = pd.read_csv(work / "index.csv")
    dates = pd.to_datetime(returns.Trddt.astype(str).str[:10], format="%Y-%m-%d")
    md = pd.to_datetime(market.date, format="%Y-%m-%d")
    if dates.isna().any() or not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("industry dates must be unique and strictly increasing")
    if md.isna().any() or not md.is_unique or not dates.isin(md).all():
        raise ValueError("market dates must be unique and cover every industry date")
    if dates.min() < pd.Timestamp("2013-01-01") or dates.max() > pd.Timestamp("2025-12-31"):
        raise ValueError("industry dates must be within 2013-2025")
    if not np.isfinite(returns[network.NODES].to_numpy(float)).all():
        raise ValueError("nonfinite industry returns")
    if not np.isfinite(market[["ret_all_a", "ret_hs300"]].to_numpy(float)).all():
        raise ValueError("nonfinite market returns")
    return network.read_data(work / "returns.csv", work / "index.csv")


def ols_systems(dates, R, F, work):
    systems, baseline, models, rows = {}, [], {}, []
    for end in range(249, len(dates), 5):
        d = dates[end]
        block = R[end - 249 : end + 1]
        fit = extra.fit_boot(block)
        if fit["rank"] != 25 or fit["rho"] >= 1 or fit["sigma_min_eig"] <= 0:
            raise ArithmeticError("invalid baseline VAR: " + d)
        # The same raw fit supplies both the forecast NET panel and bootstrap baseline.
        gs = {"raw": sim_gfevd(fit["A"][0], fit["S"])}
        for rep, j in [("allA", 0), ("hs300", 1)]:
            adjusted = network.residualize(block, F[end - 249 : end + 1, j])
            gs[rep] = network.raw_gfevd(adjusted, both=True)
        systems[d] = gs
        values = {}
        for rep in ["raw", "allA", "hs300"]:
            for norm in ["row", "scalar"]:
                values[rep + "_" + norm] = network.normalized_metrics(
                    gs[rep][1], norm
                )[1]
        for j, node in enumerate(network.NODES):
            row = dict(date=d, sector=node)
            for name, value in values.items():
                row["NET_" + name] = float(value[j])
            rows.append(row)
        ref = extra.base_record(d, "", dates[end - 249], end, fit, "baseline")
        ref.update(extra.boot_metrics(extra.boot_gfevd(fit)))
        extra.attach_reference(ref, ref)
        baseline.append(ref)
        models[d] = block, fit
    if len(baseline) != 582:
        raise ValueError("the 582-window sample was not reproduced")
    pd.DataFrame(rows).to_csv(work / "net.csv", index=False, float_format="%.17g")
    return systems, baseline, models


def historical_mean(train, test, actual, predictions, output):
    if (len(train), len(test)) != (238, 336):
        raise ValueError("the 238/336 train/test split was not reproduced")
    indices = extra.cbb_indices(336, 8, 1600, 44)
    reference = predictions["historical_mean"]
    mean_mse = float(np.mean((actual - reference) ** 2))
    names = {
        "historical_mean": "Historical training mean",
        "controls": "Common controls",
        "raw_row": "Original Row",
        "raw_scalar": "Original Scalar",
        "allA_row": "All Share Row",
        "allA_scalar": "All Share Scalar",
        "hs300_row": "CSI 300 Row",
        "hs300_scalar": "CSI 300 Scalar",
        "consensus": "Consensus",
        "volatility_top5": "Volatility Top-5",
    }
    rows = []
    for model, prediction in predictions.items():
        mse = float(np.mean((actual - prediction) ** 2))
        stats = extra.loss_stats(actual, reference, prediction, indices)
        low, high = stats["low"], stats["high"]
        if model == "historical_mean":
            low, high = np.nan, np.nan
        rows.append(
            dict(
                model=names[model],
                model_code=model,
                test_mse=mse,
                gain_relative_to_historical_mean=stats["gain"],
                relative_gain_pct=stats["gain"] / mean_mse * 100,
                ci95_low=low,
                ci95_high=high,
            )
        )
    pd.DataFrame(rows).to_csv(
        output / "historical_mean.csv", index=False, float_format="%.17g"
    )


def group_panel(dates, R, market, endpoints, index, tops, net):
    # Match forecast.original's consensus tie rule, separate from common-target code.
    ranks = {}
    for spec in extra.SIX:
        mat = net.pivot(index="date", columns="sector", values="NET_" + spec)
        mat = mat.reindex(index=endpoints, columns=extra.NODES).to_numpy(float)
        temp = []
        for row in mat:
            rank = pd.Series(row).rank(method="average").to_numpy()
            temp.append(rank)
        ranks[spec] = np.array(temp)
    rows = []
    for ti, d in enumerate(endpoints):
        end = index[d]
        if end + 21 >= len(dates):
            continue
        choices = tops[d].copy()
        top_lists, ranklist = [], []
        for spec in extra.SIX:
            top_lists.append(choices[spec])
            ranklist.append(ranks[spec][ti])
        vote = np.bincount(np.concatenate(top_lists), minlength=24)
        meanrank = np.mean(ranklist, axis=0)
        order = []
        for j in range(24):
            order.append((-vote[j], -meanrank[j], j))
        order.sort()
        selected = []
        for row in order[:5]:
            selected.append(row[2])
        choices["consensus"] = np.array(selected)
        window = R[end - 249 : end + 1]
        X = np.column_stack([np.ones(250), market[end - 249 : end + 1]])
        coef = np.linalg.lstsq(X, window, rcond=None)[0]
        sig = (window - X @ coef).std(axis=0, ddof=2).clip(0.0001)
        negative = np.clip(-(R[end + 1] - np.r_[1, market[end + 1]] @ coef) / sig, 0, 6)
        future = {}
        for h in [5, 20]:
            rf = R[end + 2 : end + 2 + h]
            exret = (
                rf - np.column_stack([np.ones(h), market[end + 2 : end + 2 + h]]) @ coef
            )
            future[h] = np.maximum(0, -np.sum(exret, axis=0))
        for rule in extra.RULES:
            top = choices[rule]
            other = []
            selected = set(top)
            for j in range(24):
                if j not in selected:
                    other.append(j)
            other = np.array(other)
            a, b = float(negative[top].mean()), float(negative[other].mean())
            if dates[end + 21] <= "2018-12-31":
                split = "train"
            elif d >= "2019-01-01":
                split = "test"
            else:
                split = "purge"
            rows.append(
                dict(
                    date=d,
                    rule=rule,
                    split=split,
                    past_market20=float(np.prod(1 + market[end - 19 : end + 1]) - 1),
                    past_marketvol20=float(market[end - 19 : end + 1].std(ddof=1)),
                    market_shock_nextday=float(market[end + 1]),
                    mean_negative_source_shock=float(negative.mean()),
                    top_negative_shock=a,
                    nontop_negative_shock=b,
                    top_minus_nontop_shock=a - b,
                    loss5=float(future[5][other].mean()),
                    loss20=float(future[20][other].mean()),
                )
            )
    return pd.DataFrame(rows)


def ridge_sensitivity(train, test, y, panel, output):
    indices = {
        20: extra.cbb_indices(336, 8, 1600, 44),
        "g5": extra.cbb_indices(336, 2, 700, 2031),
        "g20": extra.cbb_indices(336, 5, 700, 2046),
    }
    rows = []

    def fit(tr, te, cols, penalty, common=False):
        X = tr[cols].to_numpy(float)
        Z = te[cols].to_numpy(float)
        target = tr["future_tail_breadth" if common else "y"].to_numpy(float)
        mu = X.mean(0)
        sd = np.maximum(X.std(0), 1e-9 if common else 1e-8)
        xs, zs = (X - mu) / sd, (Z - mu) / sd
        design = np.column_stack([np.ones(len(xs)), xs])
        rank = int(np.linalg.matrix_rank(design))
        info = dict(
            design_rank=rank,
            design_columns=design.shape[1],
            design_condition=float(np.linalg.cond(design)),
        )
        if penalty == 0:
            beta = np.linalg.lstsq(design, target, rcond=None)[0]
            pred = np.column_stack([np.ones(len(zs)), zs]) @ beta
            return (np.clip(pred, 0, 1) if common else np.maximum(0, pred)), info
        if common:
            pred = forecast.linear_ridge(
                tr.to_dict("records"),
                te.to_dict("records"),
                cols,
                alpha=penalty,
            )
        else:
            pred = forecast.ridge_predictions(tr, te, cols, alpha=penalty)
        return pred, info

    def lossrow(
        experiment,
        penalty,
        rule,
        horizon,
        model,
        reference,
        actual,
        pred,
        base,
        ix,
        info,
    ):
        row = dict(
            experiment=experiment,
            penalty=penalty,
            rule=rule,
            horizon=horizon,
            model=model,
            reference=reference,
            n_train=238,
            n_test=336,
            test_mse=float(np.mean((actual - pred) ** 2)),
            **info,
        )
        if base is not None:
            row.update(extra.loss_stats(actual, base, pred, ix))
            row["relative_gain_pct"] = row["gain"] / np.mean((actual - base) ** 2) * 100
        else:
            row.update(gain=0.0, low=np.nan, high=np.nan, relative_gain_pct=0.0)
        rows.append(row)

    def run(penalty):
        combined = pd.DataFrame(train + test)
        tr = pd.DataFrame(train)
        scores = {}
        scores["historical_mean"] = np.full(len(combined), np.mean(tr.future_tail_breadth))
        info = {"historical_mean": {}}
        for model in extra.ACTIVE:
            cols = extra.COMMON_CTL + ([] if model == "controls" else ["shock_" + model])
            scores[model], info[model] = fit(tr, combined, cols, penalty, True)
        predictions = {}
        for key, value in scores.items():
            predictions[key] = value[238:]
        for model, pred in predictions.items():
            for reference in ["controls", "historical_mean"]:
                lossrow(
                    "common", penalty, model, 20, model, reference, y, pred,
                    None if model == reference else predictions[reference],
                    indices[20], info[model],
                )
        for rule in extra.RULES:
            for h in [5, 20]:
                group = panel[panel.rule == rule]
                tr = group[group.split == "train"].copy()
                te = group[group.split == "test"].copy()
                if (
                    (len(tr), len(te)) != (238, 336)
                    or te.date.tolist() != [r["date"] for r in test]
                ):
                    raise ValueError("Group split changed")
                tr["y"], te["y"] = tr["loss" + str(h)], te["loss" + str(h)]
                actual = te.y.to_numpy(float)
                oldcols = extra.FIXED + ["mean_negative_source_shock"]
                specs = {
                    "original_aggregate": oldcols,
                    "original_aggregate_location": oldcols + ["top_minus_nontop_shock"],
                    **extra.GROUP_MODELS,
                }
                preds, infos = {}, {}
                for model, cols in specs.items():
                    preds[model], infos[model] = fit(tr, te, cols, penalty)
                refs = {
                    "original_aggregate": None,
                    "original_aggregate_location": "original_aggregate",
                    "M0_fixed": None,
                    "M1_outcome": "M0_fixed",
                    "M2_outcome_nominee": "M1_outcome",
                }
                for model, reference in refs.items():
                    lossrow(
                        "group", penalty, rule, h, model, reference or "",
                        actual, preds[model], preds.get(reference),
                        indices["g" + str(h)], infos[model],
                    )
        alerts = extra.alerts(train, test, scores)
        stats, comparisons = extra.alert_summary(alerts)
        for model, st in stats.items():
            frame = alerts[alerts.model == model]
            row = dict(
                experiment="event",
                penalty=penalty,
                rule=model,
                horizon=20,
                model=model,
                reference="controls",
                n_train=238,
                n_test=336,
                **st,
                alert_threshold=float(frame.alert_score_threshold.iloc[0]),
                severe_event_threshold=float(frame.severe_event_threshold.iloc[0]),
                train_alerts=int(frame[frame.split == "train"].alert.sum()),
            )
            if model != "controls":
                for metric, values in comparisons[model].items():
                    for key, value in values.items():
                        row["delta_" + metric + "_" + key] = value
            rows.append(row)
    for penalty in [0, 1, 10, 100]:
        run(penalty)
    result = pd.DataFrame(rows).sort_values(
        ["penalty", "experiment", "rule", "horizon", "model", "reference"]
    )
    result.to_csv(output / "ridge_sensitivity.csv", index=False, float_format="%.17g")


def prepare(block, factor, ntrain):
    if factor is not None:
        D = np.column_stack([np.ones(len(block)), factor])
        co = np.linalg.lstsq(D[:ntrain + 1], block[:ntrain + 1], rcond=None)[0]
        block = block - D @ co
    X, Y = block[:-1], block[1:]
    mx, my = X[:ntrain].mean(0), Y[:ntrain].mean(0)
    sx, sy = X[:ntrain].std(0), Y[:ntrain].std(0)
    if np.min(sx) <= 0 or np.min(sy) <= 0:
        raise ValueError("Zero variance in estimation fold")
    return (X - mx) / sx, (Y - my) / sy, (mx, my, sx, sy), block


def solve(Q, C, alpha, initial=None):
    # FISTA for 1/(2n)||Y-XB||_F^2 + alpha*(.5|B|_1+.25||B||_F^2).
    B = np.zeros_like(C) if initial is None else initial.copy()
    Z, t = B.copy(), 1.0
    L = np.linalg.eigvalsh(Q)[-1] + alpha * (1 - MIX)
    for iteration in range(1, 100001):
        V = Z - (Q @ Z - C + alpha * (1 - MIX) * Z) / L
        new = np.sign(V) * np.maximum(np.abs(V) - alpha * MIX / L, 0)
        if iteration % 10 == 0:
            grad = Q @ new - C + alpha * (1 - MIX) * new
            kkt = np.where(
                new != 0,
                np.abs(grad + alpha * MIX * np.sign(new)),
                np.maximum(np.abs(grad) - alpha * MIX, 0),
            ).max()
            if kkt <= 1e-7:
                return new, iteration, float(kkt)
        tn = (1 + np.sqrt(1 + 4 * t * t)) / 2
        Z = new + (t - 1) / tn * (new - B)
        B, t = new, tn
    raise ArithmeticError(f"Elastic Net did not converge: KKT={kkt}")


def regularized(block, factor):
    losses = np.zeros(len(RATIOS))
    maxiter, maxkkt = 0, 0.0
    for n in [100, 150, 200]:
        x, y, _, _ = prepare(
            block[:n + 50],
            None if factor is None else factor[:n + 50],
            n,
        )
        Q, C = x[:n].T @ x[:n] / n, x[:n].T @ y[:n] / n
        amax = np.max(np.abs(C)) / MIX
        B = None
        for j, ratio in enumerate(RATIOS):
            B, iterations, kkt = solve(Q, C, amax * ratio, B)
            losses[j] += np.mean((y[n : n + 49] - x[n : n + 49] @ B) ** 2) / 3
            maxiter, maxkkt = max(maxiter, iterations), max(maxkkt, kkt)
    selected = int(np.argmin(losses))  # ties favor stronger penalty, fixed in advance
    x, y, (mx, my, sx, sy), adjusted = prepare(block, factor, 249)
    Q, C = x.T @ x / 249, x.T @ y / 249
    alpha = np.max(np.abs(C)) / MIX * RATIOS[selected]
    B, iterations, kkt = solve(Q, C, alpha)
    A = (B * sy[None, :] / sx[:, None]).T
    intercept = my - A @ mx
    errors = adjusted[1:] - intercept - adjusted[:-1] @ A.T
    # Same scale as OLS; not an Elastic Net effective-df correction.
    S = errors.T @ errors / 224
    return A, S, dict(
        alpha=alpha,
        ratio=float(RATIOS[selected]),
        grid_index=selected,
        cv_loss=float(losses[selected]),
        nonzero_fraction=float(np.mean(B != 0)),
        iterations=max(iterations, maxiter),
        kkt=max(kkt, maxkkt),
        spectral_radius=float(np.max(np.abs(np.linalg.eigvals(A)))),
        covariance_min_eigenvalue=float(np.linalg.eigvalsh(S)[0]),
    )


def compare(a, b):
    ranks = [pd.Series(v).rank(method="average").to_numpy() for v in [a, b]]
    if np.std(a) > 1e-10 and np.std(b) > 1e-10:
        rho = float(np.corrcoef(*ranks)[0, 1])
    else:
        rho = np.nan
    return dict(
        rankrho=rho,
        top5_overlap=len(set(np.argsort(-a)[:5]) & set(np.argsort(-b)[:5])),
        sign_changes=int(np.sum(np.sign(a) != np.sign(b))),
    )


def regularized_var(dates, R, F, systems, output):
    rows = []
    endpoints = list(range(249, len(dates), 5))
    for k, end in enumerate(endpoints):
        d = dates[end]
        for rep, fc in [("raw", None), ("allA", 0), ("hs300", 1)]:
            common = dict(date=d, representation=rep)
            block = R[end - 249 : end + 1]
            factor = None if fc is None else F[end - 249 : end + 1, fc]
            A, S, diag = regularized(block, factor)
            if not np.isfinite(A).all() or not np.isfinite(S).all():
                raise ArithmeticError("nonfinite Elastic Net system: " + d + ", " + rep)
            status = (
                "ok" if diag["spectral_radius"] < 1 and diag["covariance_min_eigenvalue"] > 0
                else "unstable_or_nonpositive_covariance"
            )
            rows.append(
                dict(
                    kind="diagnostic",
                    estimator="EN",
                    status=status,
                    **diag,
                    **common,
                )
            )
            if status != "ok":
                raise ArithmeticError("invalid Elastic Net system: " + d + ", " + rep)
            gs = dict(OLS=systems[d][rep], EN=sim_gfevd(A, S))
            nets = {}
            for estimator, matrices in gs.items():
                for h, g in zip([1, 10], matrices):
                    for norm in ["row", "scalar"]:
                        nets[estimator, h, norm] = network.net(
                            network.normalize(g, norm)
                        )
            one, ten = gs["EN"]
            scalar = network.normalize(ten, "scalar")
            rawnet = network.net(ten)
            scalar_error = np.max(
                np.abs(network.net(scalar) - rawnet / ten.sum(1).max())
            )
            row_expected = 100 * (one.T @ (1 / one.sum(1)) - np.ones(24))
            rows.append(
                dict(
                    kind="identity",
                    symmetry_error=np.max(np.abs(one - one.T)),
                    row_mechanism_error=np.max(
                        np.abs(nets["EN", 1, "row"] - row_expected)
                    ),
                    scalar_preservation_error=scalar_error,
                    scalar_one_NET_max=np.max(np.abs(nets["EN", 1, "scalar"])),
                    **common,
                )
            )
            for estimator in ["OLS", "EN"]:
                for comparison, a, b in [
                    (
                        "horizon",
                        nets[estimator, 1, "row"],
                        nets[estimator, 10, "row"],
                    ),
                    (
                        "normalization",
                        nets[estimator, 10, "row"],
                        nets[estimator, 10, "scalar"],
                    ),
                ]:
                    for metric, value in compare(a, b).items():
                        rows.append(
                            dict(
                                kind="window",
                                estimator=estimator,
                                comparison=comparison,
                                metric=metric,
                                value=value,
                                **common,
                            )
                        )
            for h in [1, 10]:
                for norm in ["row", "scalar"]:
                    # H=1 Scalar is mathematically zero: no meaningful rank or shortlist.
                    if h == 1 and norm == "scalar":
                        continue
                    comparison = f"estimator_H{h}_{norm}"
                    for metric, value in compare(
                        nets["OLS", h, norm],
                        nets["EN", h, norm],
                    ).items():
                        rows.append(
                            dict(
                                kind="window",
                                estimator="OLS_vs_EN",
                                comparison=comparison,
                                metric=metric,
                                value=value,
                                **common,
                            )
                        )
        if (k + 1) % 25 == 0:
            print("Elastic Net windows:", k + 1, "/582", flush=True)
    series = {}
    for row in rows:
        if row["kind"] == "window":
            key = (row["representation"], row["estimator"], row["comparison"], row["metric"])
            series.setdefault(key, []).append((row["date"], row["value"]))
    for key, items in series.items():
        values = []
        for date, value in sorted(items):
            values.append(value)
        series[key] = values
    for (rep, estimator, comparison, metric), values in series.items():
        x = np.asarray(values, float)
        valid = np.isfinite(x)
        row = dict(
            kind="summary",
            representation=rep,
            estimator=estimator,
            comparison=comparison,
            metric=metric,
            n=int(valid.sum()),
            value=float(np.nanmean(x)) if valid.any() else np.nan,
        )
        if metric == "top5_overlap" and valid.all():
            row["low"], row["high"] = network.ci_block(x, seed=4505, block=50, reps=800)
        rows.append(row)
        if estimator == "EN":
            old = np.asarray(series[rep, "OLS", comparison, metric])
            delta = x - old
            row = dict(
                kind="summary",
                representation=rep,
                estimator="EN_minus_OLS",
                comparison=comparison,
                metric=metric,
                n=int(np.isfinite(delta).sum()),
                value=float(np.nanmean(delta)),
            )
            if metric == "top5_overlap" and np.isfinite(delta).all():
                row["low"], row["high"] = network.ci_block(
                    delta,
                    seed=4505,
                    block=50,
                    reps=800,
                )
            rows.append(row)
    for rep in ["raw", "allA", "hs300"]:
        mask = np.isfinite(series[rep, "EN", "normalization", "rankrho"])
        for estimator, comparison in [
            ("OLS", "normalization"),
            ("EN", "normalization"),
            ("OLS_vs_EN", "estimator_H10_scalar"),
        ]:
            for metric in ["rankrho", "top5_overlap", "sign_changes"]:
                x = np.asarray(series[rep, estimator, comparison, metric], float)[mask]
                rows.append(
                    dict(
                        kind="summary_nondegenerate",
                        representation=rep,
                        estimator=estimator,
                        comparison=comparison,
                        metric=metric,
                        n=int(np.isfinite(x).sum()),
                        value=float(np.nanmean(x)) if np.isfinite(x).any() else np.nan,
                    )
                )
    pd.DataFrame(rows).to_csv(
        output / "regularized_var.csv", index=False, float_format="%.17g"
    )


def extended_robustness(dates, R, baseline_rows, models, output):
    baseline = pd.DataFrame(baseline_rows).set_index("date").sort_index()
    roles = extra.selected_roles(baseline_rows)
    if set(roles) != set(OLD_DATES):
        raise ValueError("original fixed-date selection changed")
    annual = []
    for year in range(2014, 2026):
        candidates = [d for d in baseline.index if d.startswith(str(year))]
        target = pd.Timestamp(year, 6, 30)
        annual.append(
            min(candidates, key=lambda d: (abs((pd.Timestamp(d) - target).days), d))
        )
    selected = sorted(set(annual + OLD_DATES))
    index = {d: i for i, d in enumerate(dates)}
    var2, draws = {}, []

    def summary6(panel, date):
        st = panel[panel.date == date].set_index("metric")
        return dict(
            original_overlap=baseline.loc[date, "overlap_rs"],
            cross_rule_mean=st.loc["D_RS", "mean"],
            row_own_mean=st.loc["D_R", "mean"],
            scalar_own_mean=st.loc["D_S", "mean"],
            cross_minus_row_mean=st.loc["delta_vs_row", "mean"],
            cross_minus_row_empirical_lower=st.loc["delta_vs_row", "lo"],
            cross_minus_row_empirical_upper=st.loc["delta_vs_row", "hi"],
            cross_minus_scalar_mean=st.loc["delta_vs_scalar", "mean"],
            cross_minus_scalar_empirical_lower=st.loc["delta_vs_scalar", "lo"],
            cross_minus_scalar_empirical_upper=st.loc["delta_vs_scalar", "hi"],
        )

    def lag_record(date):
        end = index[date]
        y = R[end - 249 : end + 1]
        fit = extra.fit_boot(y, p=2)
        row = extra.base_record(
            date,
            "",
            dates[end - 249],
            end,
            fit,
            "lag_check",
            rep=-2,
            p=2,
        )
        if fit["rho"] >= 1 or fit["rank"] != 49 or fit["sigma_min_eig"] <= 0:
            row["status"] = "unstable_or_invalid"
        else:
            row.update(extra.boot_metrics(extra.boot_gfevd(fit)))
        extra.attach_reference(row, baseline.loc[date].to_dict())
        return row

    for date in selected:
        ref = baseline.loc[date].to_dict()
        ref["date"] = date
        ref["role"] = "typical"
        result = extra.run_bootstrap([ref], {date: models[date]})
        draws.append(result[result.kind == "bootstrap"])
        var2[date] = result[result.kind == "lag_check"].iloc[0].to_dict()
        print("Residual Bootstrap date:", date, flush=True)
    draws = pd.concat(draws, ignore_index=True)
    panel, freq = extra.bootstrap_tables(draws)
    rows = []

    keep = [
        "date", "rep", "status", "rho", "sigma_min_eig", "design_rank", "nobs", "df",
        "top5_row", "top5_scalar", "overlap_rs", "overlap_row0", "overlap_scalar0",
        "D_RS", "D_R", "D_S", "delta_vs_row", "delta_vs_scalar",
    ]
    for row in draws.reindex(columns=keep).to_dict("records"):
        row.update(experiment="fixed_draw")
        rows.append(row)
    for date in selected:
        ref = baseline.loc[date]
        rows.append(
            dict(
                experiment="fixed_baseline",
                date=date,
                annual=date in annual,
                original=date in OLD_DATES,
                original_overlap=ref.overlap_rs,
                top5_row=ref.top5_row,
                top5_scalar=ref.top5_scalar,
                n_target=400,
                n_valid=int(((draws.date == date) & (draws.status == "ok")).sum()),
            )
        )
        rows.append(
            dict(experiment="fixed_summary", date=date, **summary6(panel, date))
        )
    for row in panel.to_dict("records"):
        rows.append(dict(experiment="fixed_distribution", **row))
    for row in freq.to_dict("records"):
        rows.append(dict(experiment="fixed_frequency", **row))
    for date in baseline.index:
        if date not in var2:
            var2[date] = lag_record(date)
        row = var2[date]
        ref = baseline.loc[date]
        record2 = dict(
            experiment="var2_window",
            date=date,
            status=row["status"],
            overlap_var1=ref.overlap_rs,
            top5_row_var1=ref.top5_row,
            top5_scalar_var1=ref.top5_scalar,
            rankrho_rs_var1=extra.rankrho(
                np.fromstring(ref.row_net, sep=";"),
                np.fromstring(ref.scalar_net, sep=";"),
            ),
        )
        for key in [
            "rho", "sigma_min_eig", "design_rank", "design_condition", "nobs",
            "regressors", "df", "top5_row", "top5_scalar", "overlap_rs", "overlap_row0",
            "overlap_scalar0", "D_RS", "D_R", "D_S", "delta_vs_row", "delta_vs_scalar",
            "row_tci", "scalar_tci", "row_cutoff_gap", "scalar_cutoff_gap",
        ]:
            record2[key] = row.get(key, np.nan)
        if row["status"] == "ok":
            nr = np.fromstring(row["row_net"], sep=";")
            ns = np.fromstring(row["scalar_net"], sep=";")
            record2["rankrho_rs_var2"] = extra.rankrho(nr, ns)
            record2["rankrho_row_var1_var2"] = extra.rankrho(
                np.fromstring(ref.row_net, sep=";"),
                nr,
            )
            record2["rankrho_scalar_var1_var2"] = extra.rankrho(
                np.fromstring(ref.scalar_net, sep=";"),
                ns,
            )
            record2["overlap_var2_minus_var1"] = row["overlap_rs"] - ref.overlap_rs
        rows.append(record2)
    lag = pd.DataFrame(
        [r for r in rows if r["experiment"] == "var2_window"]
    ).sort_values("date")
    good = lag.status == "ok"
    metrics = [
        "overlap_var1", "overlap_rs", "overlap_row0", "overlap_scalar0",
        "overlap_var2_minus_var1", "rankrho_rs_var1", "rankrho_rs_var2",
        "rankrho_row_var1_var2", "rankrho_scalar_var1_var2",
        "D_R", "D_S", "D_RS", "delta_vs_row", "delta_vs_scalar",
    ]
    ix = extra.cbb_indices(len(lag), 50, 800, 4505)
    for metric in metrics:
        x = lag[metric].where(good).to_numpy(float)
        row = dict(
            experiment="var2_summary",
            metric=metric,
            n_valid=int(good.sum()),
            n_total=len(lag),
            mean=float(np.nanmean(x)),
        )
        if "overlap" in metric:
            # Sample on the original 582-date grid; gaps remain NaN, never compressed.
            means = np.nanmean(x[ix], axis=1)
            row["lo"], row["hi"] = np.quantile(means[np.isfinite(means)], [.025, .975])
        rows.append(row)
    pd.DataFrame(rows).to_csv(
        output / "extended_robustness.csv", index=False, float_format="%.17g"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csmar-dir", type=Path)
    parser.add_argument("--returns-csv", type=Path)
    parser.add_argument("--market-csv", type=Path)
    parser.add_argument("--output", type=Path, default=Path("RESULTS_ROBUSTNESS"))
    args = parser.parse_args()
    if args.csmar_dir:
        if args.returns_csv or args.market_csv:
            parser.error("choose CSMAR or paired CSV inputs")
    elif not (args.returns_csv and args.market_csv):
        parser.error("provide --csmar-dir or both CSV inputs")
    for path in [args.csmar_dir, args.returns_csv, args.market_csv]:
        if path is not None and not path.exists():
            raise FileNotFoundError(path)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        dates, R, F = inputs(args, work)
        print("Industry observations:", len(dates), flush=True)
        systems, baseline, models = ols_systems(dates, R, F, work)
        dates, R, market, endpoints, index, tops = extra.load_data(work)
        train, test, actual, predictions, _ = extra.common_forecasts(
            dates, R, market, endpoints, index, tops
        )
        historical_mean(train, test, actual, predictions, output)
        panel = group_panel(
            dates,
            R,
            market,
            endpoints,
            index,
            tops,
            pd.read_csv(work / "net.csv"),
        )
        ridge_sensitivity(train, test, actual, panel, output)
        print("Forecast comparisons complete", flush=True)
        regularized_var(dates, R, F, systems, output)
        extended_robustness(dates, R, baseline, models, output)
    print("Saved four result files to", output, flush=True)


if __name__ == "__main__":
    main()
