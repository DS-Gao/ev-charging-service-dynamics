"""Annual and quarterly regional fixed effects, weather controls and wild-score inference."""

import argparse
import numpy as np
import pandas as pd
from scipy import stats, linalg
from scipy.optimize import linprog

from common import DATA, OUTPUT, render_tables

WEATHER = [
    "weather_hdd18_degree_days",
    "weather_cdd24_degree_days",
    "weather_precipitation_sum_mm",
    "weather_wind_speed_mean_ms",
    "weather_relative_humidity_mean_pct",
]


EAST = ["北京", "天津", "河北", "上海", "江苏", "浙江", "福建", "山东", "广东", "海南"]


CENTRAL = ["山西", "安徽", "江西", "河南", "湖北", "湖南"]


NORTHEAST = ["辽宁", "吉林", "黑龙江"]


def region(p: str) -> str:
    for lst, nm in [(EAST, "East"), (CENTRAL, "Central"), (NORTHEAST, "Northeast")]:
        if any(str(p).startswith(k) for k in lst):
            return nm
    return "West"


def independent_columns(D: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Indices of a maximal linearly independent subset of the columns of D."""
    if D.shape[1] == 0:
        return np.array([], dtype=int)
    _, R, piv = linalg.qr(D, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    r = int(np.sum(diag > tol * diag[0]))
    return np.sort(piv[:r])


def separation_lp(X: np.ndarray, y: np.ndarray) -> str:
    pos = y > 0
    zero = ~pos
    p = X.shape[1]
    if not zero.any() or not pos.any():
        return "not_applicable"
    c = np.r_[X[zero].sum(axis=0), -X[zero].sum(axis=0)]
    A_eq = np.c_[X[pos], -X[pos]]
    A_ub = np.vstack([np.c_[X[zero], -X[zero]], np.ones((1, 2 * p))])
    b_ub = np.r_[np.zeros(int(zero.sum())), 1.0]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.zeros(int(pos.sum())), bounds=(0, None), method="highs")
    if not res.success:
        return "lp_failed"
    d = res.x[:p] - res.x[p:]
    strict = res.fun < -1e-8 and bool(np.any(X[zero] @ d < -1e-8))
    return "strict_separation_detected" if strict else "no_strict_separation_detected"


def irls(y, X, offset, tol=1e-10, maxit=500):
    """Poisson IRLS.  Each step is a QR least-squares solve of sqrt(w) X; the
    outcome is divided by its mean and the columns by their norms, which preserves
    the slope estimates but keeps the steps well conditioned."""
    c = float(y.mean())
    yc = y / c
    scale = np.sqrt((X ** 2).sum(axis=0))
    Xs = X / scale
    mu = (yc + 1.0) / 2.0
    eta = np.log(mu)
    off = offset - np.log(c)
    dev_old = np.inf
    b = np.zeros(X.shape[1])
    for it in range(1, maxit + 1):
        z = eta - off + (yc - mu) / mu
        sw = np.sqrt(mu)
        A = Xs * sw[:, None]
        try:
            b = linalg.cho_solve(linalg.cho_factor(A.T @ A), A.T @ (z * sw))
        except linalg.LinAlgError:
            b = linalg.lstsq(A, z * sw, lapack_driver="gelsy")[0]
        eta = off + Xs @ b
        mu = np.exp(np.clip(eta, -745, 709))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(yc > 0, yc * np.log(yc / mu), 0.0)
        dev = 2.0 * np.sum(t - (yc - mu))
        if abs(dev - dev_old) / (abs(dev) + 0.1) < tol:
            return b / scale, mu * c, True, it
        dev_old = dev
    return b / scale, mu * c, False, maxit


def fit(y, Xmain, D, offset, clusters, main_names, sep_check=True):
    """PPML with main regressors Xmain and FE/trend block D (no intercept in D)."""
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    n = len(y)
    base = np.c_[np.ones(n), D] if D is not None and D.shape[1] else np.ones((n, 1))
    keep = independent_columns(base)
    X = np.c_[Xmain, base[:, keep]]
    p = X.shape[1]
    rank = int(np.linalg.matrix_rank(X))
    out = {"n": n, "dim": p, "rank": rank, "status": "estimated", "reason": ""}
    if rank != p:
        out.update(status="not_identified", reason=f"rank {rank} < dim {p}")
        return out
    sep = separation_lp(X, y) if sep_check else "not_checked"
    out["separation"] = sep
    if sep == "strict_separation_detected":
        out.update(status="not_identified", reason="strict separation")
        return out
    beta, mu, conv, it = irls(y, X, offset)
    sc = np.sqrt((X ** 2).sum(axis=0))
    Xs = X / sc
    H = Xs.T @ (mu[:, None] * Xs)
    bread = linalg.inv(H) / np.outer(sc, sc)
    s = X * (y - mu)[:, None]
    labels = pd.Series(clusters).astype(str).to_numpy()
    uniq = pd.unique(labels)
    G = len(uniq)
    Sg = np.vstack([s[labels == g].sum(axis=0) for g in uniq])
    meat = Sg.T @ Sg
    factor = (G / (G - 1.0)) * ((n - 1.0) / (n - rank))
    V = factor * bread @ meat @ bread
    V = (V + V.T) / 2
    k = Xmain.shape[1]
    out.update(beta=beta[:k], V=V[:k, :k], G=G, df=G - 1, converged=conv, iterations=it,
               crit=float(stats.t.ppf(0.975, G - 1)), names=main_names,
               score_max=float(np.max(np.abs(s.sum(axis=0)))))
    return out


def summarize(f, idx, null1=True):
    if f["status"] != "estimated":
        return dict(est=np.nan, se=np.nan, lo=np.nan, hi=np.nan, p0=np.nan, p1=np.nan)
    est = float(f["beta"][idx]) if np.isscalar(idx) else float(idx @ f["beta"])
    var = float(f["V"][idx, idx]) if np.isscalar(idx) else float(idx @ f["V"] @ idx)
    se = np.sqrt(var)
    df, c = f["df"], f["crit"]
    return dict(est=est, se=se, lo=est - c * se, hi=est + c * se,
                p0=float(2 * stats.t.sf(abs(est / se), df)),
                p1=float(2 * stats.t.sf(abs((est - 1) / se), df)) if null1 else np.nan)


def dummies(series: pd.Series) -> np.ndarray:
    return pd.get_dummies(series.astype(str), dtype=float).to_numpy()


def trend_block(unit: pd.Series, t: np.ndarray) -> np.ndarray:
    tc = t - t.mean()
    U = dummies(unit)
    return U * tc[:, None]


def support(df: pd.DataFrame, groups: list[str], trend_units: list[str] | None = None, ycol="Q"):
    """Iteratively drop rows in FE groups that are singletons or all-zero, and
    units with fewer than 3 rows when a unit-specific trend is used."""
    work = df.copy()
    dropped = []
    for it in range(1, 101):
        bad = np.zeros(len(work), dtype=bool)
        why = [[] for _ in range(len(work))]
        for g in groups:
            agg = work.groupby(g)[ycol].agg(["size", "sum"])
            badg = set(agg.index[(agg["size"] < 2) | (agg["sum"] <= 0)])
            m = work[g].isin(badg).to_numpy()
            for i in np.where(m)[0]:
                why[i].append(f"{g}_singleton_or_zero")
            bad |= m
        for u in (trend_units or []):
            cnt = work.groupby(u)[ycol].transform("size")
            m = (cnt < 3).to_numpy()
            for i in np.where(m)[0]:
                why[i].append(f"{u}_trend_lt3")
            bad |= m
        if not bad.any():
            break
        d = work.loc[bad, ["city_key", "province", "period"]].copy()
        d["reason"] = [";".join(why[i]) for i in np.where(bad)[0]]
        d["iteration"] = it
        dropped.append(d)
        work = work.loc[~bad].copy()
    dropped = pd.concat(dropped) if dropped else pd.DataFrame(columns=["city_key", "province", "period", "reason", "iteration"])
    return work, dropped


ANNUAL_SPECS = {
    "Y0": dict(fe=["city_key", "year"], trends=[], label="city + year"),
    "Y1": dict(fe=["city_key", "prov_year"], trends=[], label="city + province-by-year"),
    "Y2": dict(fe=["city_key", "year"], trends=["province"], label="city + year + province linear trends"),
    "Y3": dict(fe=["city_key", "region_year"], trends=[], label="city + region-by-year"),
    "Y4": dict(fe=["city_key", "year"], trends=["city_key"], label="city + year + city linear trends"),
    "Y5": dict(fe=["city_key", "prov_year"], trends=["city_key"], label="city + province-by-year + city linear trends"),
}


QUARTER_SPECS = {
    "Q0": dict(fe=["city_key", "qord"], trends=[], label="city + calendar quarter"),
    "Q1": dict(fe=["city_key", "prov_q"], trends=[], label="city + province-by-quarter"),
    "Q2": dict(fe=["city_key", "qord"], trends=["province"], label="city + quarter + province linear trends"),
    "Q3": dict(fe=["city_key", "region_q"], trends=[], label="city + region-by-quarter"),
    "Q4": dict(fe=["city_key", "qord"], trends=["city_key"], label="city + quarter + city linear trends"),
    "Q5": dict(fe=["city_key", "prov_q"], trends=["city_key"], label="city + province-by-quarter + city linear trends"),
}


def build_D(df: pd.DataFrame, spec: dict, tcol: str) -> np.ndarray:
    blocks = [dummies(df[g]) for g in spec["fe"]]
    t = df[tcol].to_numpy(float)
    for u in spec["trends"]:
        blocks.append(trend_block(df[u], t))
    return np.hstack(blocks)


def annual_fit(d: pd.DataFrame, spec: dict, cluster: str | None = "city_key", sep=True, labels=None):
    y = d.Q.to_numpy(float)
    Xm = np.c_[d.lnN.to_numpy(float), d[WEATHER].to_numpy(float)]
    D = build_D(d, spec, "year")
    cl = labels if labels is not None else d[cluster]
    return fit(y, Xm, D, d.lnW.to_numpy(float), cl, ["lnN"] + WEATHER, sep_check=sep)


def quarter_candidate(q: pd.DataFrame, L: int) -> pd.DataFrame:
    key = ["city_key", "quarter_period_ordinal"]
    out = q.copy()
    for lag in range(1, L + 1):
        lf = q[key + ["N"]].copy()
        lf["quarter_period_ordinal"] += lag
        out = out.merge(lf.rename(columns={"N": f"N_lag{lag}"}), on=key, how="left", validate="one_to_one")
    ok = (out.Q.notna() & (out.Q >= 0) & (out.W > 0) & (out.E > 0) & (out.N > 0))
    for lag in range(1, L + 1):
        ok &= out[f"N_lag{lag}"] > 0
    c = out.loc[ok].copy()
    c["x0"] = np.log(c.N)
    for lag in range(1, L + 1):
        c[f"x{lag}"] = np.log(c[f"N_lag{lag}"])
    for h in range(L):
        c[f"delta{h}"] = c[f"x{h}"] - c[f"x{h + 1}"]
    c["region"] = c.province.map(region)
    c["qord"] = c.quarter_period_ordinal
    c["prov_q"] = c.province + "_" + c.qord.astype(str)
    c["region_q"] = c.region + "_" + c.qord.astype(str)
    c["period"] = c.qord
    return c.sort_values(["city_key", "quarter_period_ordinal", "panel_source_row"], kind="stable").reset_index(drop=True)


def quarter_fit(d: pd.DataFrame, spec: dict, L: int, cluster="city_key", labels=None):
    y = d.Q.to_numpy(float)
    names = [f"delta{h}" for h in range(L)] + ["theta_L"]
    Xm = np.c_[d[[f"delta{h}" for h in range(L)]].to_numpy(float), d[f"x{L}"].to_numpy(float)]
    D = build_D(d, spec, "qord")
    return fit(y, Xm, D, np.log(d.W.to_numpy(float)), labels if labels is not None else d[cluster], names)


WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def restricted_score(y, xr, Xt, offset, beta0):
    """Efficient score contributions for H0: coefficient on xr = beta0 (Kline-Santos 2012)."""
    _, mu, conv, _ = irls(y, Xt, offset + beta0 * xr)
    X = np.c_[xr, Xt]
    X = X / np.sqrt((X ** 2).sum(axis=0))
    H = X.T @ (mu[:, None] * X)
    sc = X * (y - mu)[:, None]
    proj = linalg.lstsq(H[1:, 1:], H[1:, 0])[0]
    return sc[:, 0] - sc[:, 1:] @ proj


def score_pvalue(u, clusters, B, rng):
    """Wild score bootstrap p-value with Webb six-point weights on cluster sums."""
    labels = pd.Series(clusters).astype(str).to_numpy()
    uniq = pd.unique(labels)
    ug = np.array([u[labels == g].sum() for g in uniq])
    T = ug.sum() / np.sqrt((ug ** 2).sum())
    wu = rng.choice(WEBB, size=(B, len(uniq))) * ug
    Tb = wu.sum(axis=1) / np.sqrt((wu ** 2).sum(axis=1))
    return float((np.sum(np.abs(Tb) >= abs(T)) + 1) / (B + 1)), len(uniq)


def nuisance_design(D: np.ndarray, extra: np.ndarray) -> np.ndarray:
    n = len(extra)
    base = np.c_[np.ones(n), D]
    return np.c_[extra, base[:, independent_columns(base)]]


def wild_rows(label: dict, y, xr, Xt, off, est_fit, clusters_by, B, seed):
    """t-based and wild-score-bootstrap inference for one coefficient under each clustering.
    The 95% wild interval is found by test inversion on a 0.01 grid around the estimate."""
    fits = {cl: est_fit(lab) for cl, lab in clusters_by.items()}
    base = next(iter(fits.values()))
    est = float(base["beta"][base["target"]])
    se_max = max(np.sqrt(f["V"][f["target"], f["target"]]) for f in fits.values())
    grid = np.round(np.arange(np.floor((est - 5 * se_max) * 100) / 100, est + 5 * se_max, 0.01), 2)
    acc = {cl: [] for cl in clusters_by}
    for b0 in grid:
        u = restricted_score(y, xr, Xt, off, b0)
        for cl, lab in clusters_by.items():
            if score_pvalue(u, lab, 1999, np.random.default_rng(seed))[0] > 0.05:
                acc[cl].append(b0)
    u1, u0 = restricted_score(y, xr, Xt, off, 1.0), restricted_score(y, xr, Xt, off, 0.0)
    rows = []
    for cl, lab in clusters_by.items():
        f = fits[cl]
        r = summarize(f, f["target"])
        p1, G = score_pvalue(u1, lab, B, np.random.default_rng(seed))
        p0, _ = score_pvalue(u0, lab, B, np.random.default_rng(seed + 1))
        a = acc[cl]
        inside = bool(a) and min(a) > grid[0] and max(a) < grid[-1]
        rows.append({**label, "cluster": cl, "clusters": G, "n": len(y), "estimate": r["est"], "se": r["se"],
                     "ci_low_t": r["lo"], "ci_high_t": r["hi"], "p_t_eq_1": r["p1"],
                     "p_wild_eq_1": p1, "p_wild_eq_0": p0,
                     "ci_wild_low": min(a) if a else np.nan, "ci_wild_high": max(a) if a else np.nan,
                     "ci_wild_note": "inside grid" if inside else "check: interval reaches grid edge",
                     "boot_reps": B, "inversion_reps": 1999, "weights": "Webb six-point"})
    return rows


def province_inference(afits, qfits, B, seed=20261121):
    rows = []
    for mid in ("Y0", "Y1", "Y2", "Y4"):
        for sample in ("positive", "with_zeros"):
            f0, d = afits[(mid, sample, "original")]
            if f0["status"] != "estimated":
                continue
            spec = ANNUAL_SPECS[mid]
            y = d.Q.to_numpy(float)
            Xt = nuisance_design(build_D(d, spec, "year"), d[WEATHER].to_numpy(float))
            def est(labels, d=d, spec=spec):
                f = annual_fit(d, spec, cluster=None, sep=False, labels=labels)
                f["target"] = 0
                return f
            rows += wild_rows(dict(frequency="annual", model_id=mid, sample=sample, L=np.nan, target="beta"), y,
                              d.lnN.to_numpy(float), Xt, d.lnW.to_numpy(float), est,
                              {"city": d.city_key.to_numpy(), "province": d.province.to_numpy()}, B, seed)
    for (mid, L) in (("Q0", 3), ("Q1", 3), ("Q0", 8), ("Q1", 8)):
        f0, d = qfits[(mid, L, "original")]
        if f0["status"] != "estimated":
            continue
        spec = QUARTER_SPECS[mid]
        y = d.Q.to_numpy(float)
        Xt = nuisance_design(build_D(d, spec, "qord"), d[[f"delta{h}" for h in range(L)]].to_numpy(float))
        def estq(labels, d=d, spec=spec, L=L):
            f = quarter_fit(d, spec, L, labels=labels)
            f["target"] = L
            return f
        rows += wild_rows(dict(frequency="quarterly", model_id=mid, sample="all", L=L, target=f"c{L}"), y,
                          d[f"x{L}"].to_numpy(float), Xt, np.log(d.W.to_numpy(float)), estq,
                          {"city": d.city_key.to_numpy(), "province": d.province.to_numpy()}, B, seed)
    return pd.DataFrame(rows)

def facility_series(panel, name):
    frame = panel.copy()
    if name != "original":
        for col in ("Q","E","W","A","N","I"):
            frame[col] = frame[col+"_"+name]
    return frame


def annual_candidates(panel, sample):
    valid = panel["Q"].ge(0) & panel["N"].gt(0) & panel["E"].gt(0) & panel["W"].gt(0)
    valid &= np.isfinite(panel[WEATHER].to_numpy(dtype=float)).all(axis=1)
    if sample == "positive":
        valid &= panel["Q"].gt(0)
    frame = panel.loc[valid].copy()
    frame["lnN"] = np.log(frame.N)
    frame["lnW"] = np.log(frame.W)
    frame["region"] = frame.province.map(region)
    frame["prov_year"] = frame.province + "_" + frame.year.astype(str)
    frame["region_year"] = frame.region + "_" + frame.year.astype(str)
    frame["period"] = frame.year
    return support(frame, ["city_key","year"])[0]


def annual_estimates():
    panel = pd.read_csv(DATA / "annual_panel.csv")
    fitted, rows = {}, []
    for series in ("original","A"):
        for sample in ("positive","with_zeros"):
            base = annual_candidates(facility_series(panel,series), sample)
            for mid,spec in ANNUAL_SPECS.items():
                if series=="A" and mid not in {"Y0","Y1"}:
                    continue
                frame,_ = support(base,spec["fe"],spec["trends"])
                estimate = annual_fit(frame,spec)
                fitted[mid,sample,series] = (estimate,frame)
                rows.append(dict(series=series,sample=sample,effects=spec["label"],n=len(frame),
                                 cities=frame.city_key.nunique(),status=estimate["status"],**summarize(estimate,0)))
                if mid in {"Y1","Y5"} and series=="original":
                    same = annual_fit(frame,ANNUAL_SPECS["Y0"])
                    rows.append(dict(series=series,sample=sample,effects="City and year on "+spec["label"]+" sample",
                                     n=len(frame),cities=frame.city_key.nunique(),status=same["status"],**summarize(same,0)))
            if series=="original":
                frame,_ = support(base.dropna(subset=["covid_mean"]),["city_key","year"])
                design = np.c_[frame.lnN,frame[WEATHER],frame.covid_mean/10.]
                fit_cov = fit(frame.Q.to_numpy(),design,build_D(frame,ANNUAL_SPECS["Y0"],"year"),frame.lnW.to_numpy(),
                              frame.city_key,["lnN",*WEATHER,"pandemic_index"])
                rows.append(dict(series=series,sample=sample,effects="City and year with pandemic index",
                                 n=len(frame),cities=frame.city_key.nunique(),status=fit_cov["status"],**summarize(fit_cov,0)))
    return fitted, pd.DataFrame(rows)


def quarter_estimates():
    panel = pd.read_csv(DATA/"quarterly_panel.csv")
    panel["panel_source_row"] = np.arange(len(panel))
    weather = ["HDD18","CDD24","precipitation","wind_speed","relative_humidity"]
    rows, fitted = [],{}
    def collect(spec,frame,result,length,series):
        size = len(result.get("beta",np.empty(length+1)))
        first, last = np.zeros(size),np.zeros(size)
        first[0]=1.
        last[length]=1.
        row=dict(series=series,lags=length,effects=spec,n=len(frame),cities=frame.city_key.nunique(),status=result["status"])
        for prefix,vector in [("impact", first),("endpoint",last),("endpoint_minus_impact",last-first)]:
            for key,value in summarize(result,vector).items():
                row[prefix+"_"+key]=value
        rows.append(row)
    for series,lag in (("original",3),("original",8),("A",3)):
        base = quarter_candidate(facility_series(panel,series),lag)
        for mid,spec in QUARTER_SPECS.items():
            if mid not in ({"Q0","Q1","Q2","Q3"} if (series,lag)==("original",3) else {"Q0","Q1"}):
                continue
            frame,_ = support(base,spec["fe"],spec["trends"])
            result=quarter_fit(frame,spec,lag)
            fitted[mid,lag,series]=result,frame
            collect(spec["label"],frame,result,lag,series)
            if mid=="Q1" and series=="original":
                collect("City and quarter on province-by-quarter sample",frame,quarter_fit(frame,QUARTER_SPECS["Q0"],lag),lag,series)
        if series=="original":
            spec=QUARTER_SPECS["Q0"]
            frame,_=support(base.dropna(subset=weather),spec["fe"])
            regressors=frame[[f"delta{h}" for h in range(lag)]+[f"x{lag}"]].copy()
            regressors[weather]=(frame[weather]-frame[weather].mean())/frame[weather].std(ddof=0)
            result=fit(frame.Q.to_numpy(),regressors.to_numpy(),build_D(frame,spec,"qord"),np.log(frame.W),frame.city_key,list(regressors))
            collect("City and quarter with contemporaneous weather",frame,result,lag,series)
    return fitted,pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only",action="store_true",help="Render the published estimates without refitting.")
    args=parser.parse_args()
    if not args.tables_only:
        OUTPUT.mkdir(exist_ok=True)
        annual,annual_table=annual_estimates()
        quarter,quarter_table=quarter_estimates()
        annual_table.to_csv(OUTPUT/"regional_annual_estimates.csv",index=False)
        quarter_table.to_csv(OUTPUT/"regional_quarterly_estimates.csv",index=False)
        inference=province_inference(annual,quarter,9999)
        inference.to_csv(OUTPUT/"regional_clustered_inference.csv",index=False)
    render_tables("tableS14","tableS15","tableS17")


if __name__=="__main__":
    main()
