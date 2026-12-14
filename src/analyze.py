import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             mean_absolute_error, root_mean_squared_error)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

SEED = 421
PRICE_BANDS = ["Under $25", "$25–under $50", "$50–under $100", "$100+"]
THEME_NAMES = {
    "irritation": "Irritation",
    "breakouts": "Breakouts / clogged pores",
    "texture": "Texture / residue",
    "lack_of_effect": "Lack of perceived effect",
    "scent": "Strong or unpleasant scent",
    "price": "Price objections",
}


def ingredient_tokens(value):
    if not isinstance(value, str) or not value.strip():
        return set()
    try:
        decoded = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        decoded = value
    lines = decoded if isinstance(decoded, list) else [decoded]
    tokens = set()
    for line in lines:
        if not isinstance(line, str):
            continue
        # Keep commas inside balanced parentheses together, including nested declarations.
        depth = 0
        start = 0
        for index, character in enumerate(line + ","):
            if character == "(":
                depth += 1
            elif character == ")":
                depth = max(0, depth - 1)
            elif character in ",;" and depth == 0:
                token = re.sub(r"\s+", " ", line[start:index].lower()).strip(" .:*'\n")
                start = index + 1
                token = re.sub(r"\s+\d+(?:\.\d+)?%$", "", token)
                if re.fullmatch(r"(water|aqua|eau)(?:\s*\([a-z ,/]+\)|[ /](?:water|aqua|eau))*", token):
                    token = "water"
                if 2 <= len(token) <= 65 and re.search("[a-z]", token) and not re.search(r"[:!?]", token):
                    tokens.add(token)
    return tokens


def output_json(path, values):
    path.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n")


def interval(values):
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def price_analysis(products, output):
    priced = products.query("price > 0 and n_reviews >= 20").copy()
    priced["log2_price"] = np.log2(priced.price)
    priced["price_band"] = pd.cut(priced.price, [0, 25, 50, 100, np.inf], labels=PRICE_BANDS, right=False)
    band = (priced.groupby(["category", "price_band"], observed=True)
            .agg(products=("product_id", "size"), reviews=("n_reviews", "sum"),
                 rating=("mean_rating", "mean"), rating_sd=("mean_rating", "std"),
                 positive_share=("positive_share", "mean"),
                 recommendation_share=("recommend_share", "mean")).reset_index())
    band["rating_se"] = band.rating_sd / np.sqrt(band.products)
    band.to_csv(output / "price_bands.csv", index=False)
    # Fixed effects identify the association from price variation within modeled brand/category controls.
    # Keep singleton brands but pool their intercepts for this inference fit.
    brands = priced.brand.value_counts()
    priced["brand_control"] = priced.brand.where(priced.brand.map(brands) >= 3, "__pooled_rare__")
    outcomes = {}
    for target in ["mean_rating", "positive_share"]:
        for term in ["log2_price", "C(price_band, Treatment(reference=0))"]:
            fit = smf.ols(f"{target} ~ {term} + C(brand_control) + C(subcategory) + sephora_exclusive",
                          data=priced).fit(cov_type="HC3")
            for name in fit.params.index:
                if name.startswith(term):
                    outcomes[f"{target}: {name}"] = {
                        "estimate": float(fit.params[name]),
                        "ci95": fit.conf_int().loc[name].tolist(),
                        "products": int(fit.nobs),
                    }
    output_json(output / "price_associations.json", outcomes)
    return priced, band


def product_models(priced, output):
    priced = priced.copy()
    priced["tokens"] = priced.ingredients.map(ingredient_tokens)
    priced["ingredient_available"] = priced.tokens.map(bool).astype(int)
    columns = ["brand", "subcategory", "category"]
    predictions, coefficients = [], []
    group_cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_index, test_index) in enumerate(group_cv.split(priced, groups=priced.product_id), 1):
        train, test = priced.iloc[train_index], priced.iloc[test_index]
        assert not set(train.product_id) & set(test.product_id)
        encoder = OneHotEncoder(handle_unknown="ignore")
        encoder.fit(train[columns])
        features = ["log2_price", "sephora_exclusive", "ingredient_available"]
        train_base = hstack([encoder.transform(train[columns]), train[features].to_numpy()]).tocsr()
        test_base = hstack([encoder.transform(test[columns]), test[features].to_numpy()]).tocsr()
        counts = train.tokens.explode().value_counts()
        retained = set(counts[counts >= 20].index)
        vectorizer = DictVectorizer()
        train_ingredients = vectorizer.fit_transform([{t: 1 for t in row & retained} for row in train.tokens])
        test_ingredients = vectorizer.transform([{t: 1 for t in row & retained} for row in test.tokens])
        base = Ridge(alpha=10, solver="lsqr").fit(train_base, train.mean_rating)
        full = Ridge(alpha=10, solver="lsqr").fit(hstack([train_base, train_ingredients]), train.mean_rating)
        predictions.append(test[["product_id", "category", "mean_rating"]].assign(
            fold=fold, training_mean=train.mean_rating.mean(), controls_price=base.predict(test_base),
            controls_price_ingredients=full.predict(hstack([test_base, test_ingredients]))))
        coefficients.extend({"fold": fold, "ingredient": name, "coefficient": coefficient,
                             "train_products": int(counts[name])}
                            for name, coefficient in zip(vectorizer.feature_names_, full.coef_[train_base.shape[1]:]))
    oof = pd.concat(predictions).sort_values("product_id")
    oof.to_csv(output / "product_predictions.csv", index=False)
    variants = ["training_mean", "controls_price", "controls_price_ingredients"]
    scores = []
    for fold, rows in [("pooled", oof), *list(oof.groupby("fold"))]:
        for name in variants:
            scores.append({"fold": fold, "model": name, "products": len(rows),
                           "mae": mean_absolute_error(rows.mean_rating, rows[name]),
                           "rmse": root_mean_squared_error(rows.mean_rating, rows[name])})
    pd.DataFrame(scores).to_csv(output / "product_metrics.csv", index=False)
    errors = [(oof[column] - oof.mean_rating).abs().to_numpy() for column in variants[1:]]
    delta = errors[1] - errors[0]
    rng = np.random.default_rng(SEED)
    bootstrap = [rng.choice(delta, size=len(delta), replace=True).mean() for _ in range(2000)]
    output_json(output / "ingredient_increment.json", {
        "mae_delta_full_minus_base": float(delta.mean()), "paired_product_bootstrap_ci95": interval(bootstrap),
        "products_with_tokens": int(priced.ingredient_available.sum()), "model_products": len(priced),
    })
    coefs = pd.DataFrame(coefficients)
    coefs.to_csv(output / "ingredient_fold_coefficients.csv", index=False)
    summary = (coefs.groupby("ingredient").coefficient.agg(folds="size", mean="mean", min="min", max="max")
               .join(priced.tokens.explode().value_counts().rename("products")))
    summary["same_sign_all_folds"] = (summary.folds == 5) & ((summary["min"] > 0) | (summary["max"] < 0))
    summary.sort_values("mean", ascending=False).to_csv(output / "ingredient_associations.csv")


def sentiment(work, output, product_catalog):
    sample = pd.read_csv(work / "sentiment_sample.csv", keep_default_na=False)
    sample["normalized"] = sample.review_text.str.lower().str.replace(r"[^\w]+", " ", regex=True).str.strip()
    group_count = sample.groupby("normalized").product_id.transform("nunique")
    sample = (sample[group_count.eq(1) & sample.normalized.ne("")]
              .drop_duplicates(["product_id", "normalized", "positive"]).copy())
    sample["review_key"] = [
        hashlib.sha256(f"{product_id}\0{text}\0{positive}".encode()).hexdigest()
        for product_id, text, positive in sample[["product_id", "review_text", "positive"]].itertuples(index=False)
    ]
    audit = sample.sort_values("review_key").sample(n=48, random_state=SEED)
    audit[["review_key", "review_text"]].to_csv(work / "sentiment_audit_blind.csv", index=False)
    cv = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    summaries = []
    held_out = []
    for fold, (train_indices, test_indices) in enumerate(cv.split(sample, groups=sample.product_id), 1):
        train, test = sample.iloc[train_indices], sample.iloc[test_indices]
        assert not set(train.product_id) & set(test.product_id)
        assert not set(train.normalized) & set(test.normalized)
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=50_000, sublinear_tf=True,
                            token_pattern=r"(?u)\b[\w]+(?:['’][\w]+)?\b"),
            LogisticRegression(C=1.0, class_weight="balanced", random_state=SEED, solver="liblinear"),
        )
        model.fit(train.review_text, train.positive)
        held_out.append(test[["product_id", "positive", "review_key"]].assign(
            fold=fold, probability=model.predict_proba(test.review_text)[:, 1],
            majority=int(train.positive.mean() >= 0.5)))
    predictions = pd.concat(held_out)
    predictions.to_csv(output / "sentiment_predictions.csv", index=False)
    audit_labels = Path(__file__).resolve().parents[1] / "annotations" / "sentiment_audit.csv"
    if audit_labels.exists():
        labels = pd.read_csv(audit_labels)
        if set(labels.review_key) != set(audit.review_key) or labels.review_key.duplicated().any():
            raise ValueError("Audit labels do not match the deterministic blind sample")
        labeled = labels.merge(predictions, on="review_key", validate="one_to_one")
        directional = labeled[labeled.text_sentiment.isin(["positive", "negative"])]
        truth = directional.text_sentiment.eq("positive")
        predicted = directional.probability.ge(0.5)
        output_json(output / "sentiment_text_audit.json", {
            "label_counts": labeled.text_sentiment.value_counts().to_dict(),
            "model_directional_accuracy": float(truth.eq(predicted).mean()),
            "star_proxy_directional_accuracy": float(truth.eq(directional.positive).mean()),
            "confusion_matrix_negative_positive": confusion_matrix(truth, predicted, labels=[0, 1]).tolist(),
            "directional_report": classification_report(truth, predicted, labels=[0, 1], output_dict=True,
                                                        zero_division=0),
        })
    for fold, rows in [("pooled", predictions), *list(predictions.groupby("fold"))]:
        for name, predicted in [("TF-IDF logistic", rows.probability.ge(0.5).astype(int)),
                                ("training majority", rows.majority)]:
            report = classification_report(rows.positive, predicted, labels=[0, 1], output_dict=True,
                                           zero_division=0)
            for label in ("0", "1", "macro avg"):
                summaries.append({"fold": fold, "model": name, "class": label, **report[label]})
    pd.DataFrame(summaries).to_csv(output / "sentiment_metrics.csv", index=False)
    joined = predictions.merge(product_catalog[["product_id", "category", "price"]], on="product_id",
                               validate="many_to_one")
    joined["price_band"] = pd.cut(joined.price, [0, 25, 50, 100, np.inf], labels=PRICE_BANDS, right=False)
    joined["predicted_positive"] = joined.probability.ge(0.5)
    product_level = (joined.groupby(["category", "price_band", "product_id"], observed=True)
                     .agg(predicted_positive=("predicted_positive", "mean"),
                          stars_positive=("positive", "mean"), sampled_reviews=("positive", "size"))
                     .reset_index())
    (product_level.groupby(["category", "price_band"], observed=True)
     .agg(products=("product_id", "size"), sampled_reviews=("sampled_reviews", "sum"),
          predicted_positive=("predicted_positive", "mean"), stars_positive=("stars_positive", "mean"))
     .reset_index().to_csv(output / "sentiment_price_diagnostic.csv", index=False))
    output_json(output / "sentiment_diagnostics.json", {
        "products": int(predictions.product_id.nunique()), "reviews": len(predictions),
        "positive_prevalence": float(predictions.positive.mean()),
        "negative_average_precision": float(average_precision_score(1 - predictions.positive,
                                                                    1 - predictions.probability)),
        "confusion_matrix_negative_positive": confusion_matrix(
            predictions.positive, predictions.probability.ge(0.5), labels=[0, 1]).tolist(),
    })


def figures(bands, output):
    plt.rcParams.update({"figure.dpi": 140, "text.parse_math": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#26364a", "text.color": "#26364a"})
    fig, ax = plt.subplots(figsize=(8.4, 4.6), layout="constrained")
    for (category, rows), marker, color, offset in zip(bands.groupby("category"), ["o", "s", "D"],
                                                       ["#087d74", "#7e5294", "#a44916"], [-.08, 0, .08]):
        x = np.array([PRICE_BANDS.index(value) for value in rows.price_band]) + offset
        ax.errorbar(x, rows.rating, yerr=1.96 * rows.rating_se, marker=marker, color=color,
                    capsize=3, label=category)
    ax.set(xticks=range(4), xticklabels=PRICE_BANDS, ylabel="Mean product rating (stars)",
           title="Skincare ratings by catalog price and category")
    ax.set_xlabel("Catalog price · products with 20 or more reviews")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "price_ratings.png")
    plt.close(fig)

    themes = pd.read_csv(output / "themes.csv")
    overall = themes.groupby("rating_band").sum(numeric_only=True)
    rates = overall[list(THEME_NAMES)].div(overall.text_reviews, axis=0).mul(100)
    plot = rates.loc[["1–2", "4–5"]].rename(columns=THEME_NAMES).T
    fig, ax = plt.subplots(figsize=(8.4, 4.4), layout="constrained")
    plot.sort_values("1–2").plot.barh(ax=ax, color=["#a44916", "#087d74"], width=.72)
    ax.set(xlabel="Reviews matching theme keywords (%)", title="What low-rated skincare reviews mention")
    ax.legend(title="Stars", frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output / "complaint_themes.png")
    plt.close(fig)

    models = pd.read_csv(output / "product_metrics.csv").query("fold == 'pooled'")
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    bars = ax.barh(["Training mean", "Controls + price", "Controls + price + ingredients"],
                   models.mae, color=["#8b9ba6", "#087d74", "#7e5294"])
    ax.bar_label(bars, fmt="%.3f", padding=5)
    ax.set(xlim=(0, models.mae.max() * 1.2), xlabel="Out-of-fold MAE (stars)",
           title="Rating prediction on held-out products")
    ax.invert_yaxis()
    fig.savefig(output / "model_accuracy.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    products = pd.read_csv(args.work / "products.csv", dtype={"product_id": str})
    products["sephora_exclusive"] = products.sephora_exclusive.fillna(0).astype(int)
    products["subcategory"] = products.subcategory.fillna("Unspecified")
    priced, bands = price_analysis(products, args.output)
    product_models(priced, args.output)
    sentiment(args.work, args.output, products)
    figures(bands, args.output)


if __name__ == "__main__":
    main()
