import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd
from pyspark.sql import SparkSession, Window, functions as F, types as T

THEMES = {
    "irritation": r"\b(irritat\w*|stinging|stings|burning sensation|burned my|rash|redness)\b",
    "breakouts": r"\b(broke me out|break\s?outs?|clogged (my )?pores|caused (me )?acne)\b",
    "texture": r"\b(sticky|greasy|tacky|gritty|pilling|pilled|oily residue)\b",
    "lack_of_effect": r"\b(no (visible )?(results|difference|improvement)|didn['’]?t (work|help|do anything)|doesn['’]?t (work|help)|not effective)\b",
    "scent": r"\b(strong (smell|scent|fragrance)|smells? (bad|terrible|awful)|overpowering (smell|scent|fragrance)|too (perfumed|fragrant))\b",
    "price": r"\b(overpriced|too expensive|not worth (it|the (price|money|cost))|waste of money)\b",
}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def benchmark(spark, paths, raw_reviews, parquet_path, parquet, products):
    """Compare identical valid scoped review counts and rating sums before dedup."""
    ids = set(r.product_id for r in products.select("product_id").collect())

    def spark_query(frame, broadcast=True):
        key = products.select("product_id")
        return clean_ratings(frame).join(F.broadcast(key) if broadcast else key, "product_id").groupBy(
            "product_id"
        ).agg(F.count("*").alias("n"), F.sum("rating").alias("stars"))

    def checked(frame):
        return sorted((r.product_id, r.n, r.stars) for r in frame.collect())

    def pandas_query():
        partial = []
        for path in paths:
            for chunk in pd.read_csv(path, usecols=["product_id", "rating"], chunksize=100_000,
                                     dtype=str, keep_default_na=False):
                chunk["product_id"] = chunk.product_id.str.strip(" ")
                chunk["rating"] = pd.to_numeric(chunk.rating, errors="coerce")
                selected = chunk[chunk.product_id.isin(ids) & chunk.rating.isin(range(1, 6))]
                partial.append(selected.groupby("product_id").rating.agg(n="size", stars="sum"))
        return list(pd.concat(partial).groupby(level=0).sum().itertuples())

    reference = checked(spark_query(parquet))
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
    spark.conf.set("spark.sql.adaptive.autoBroadcastJoinThreshold", "-1")
    shuffled = spark_query(parquet, broadcast=False)
    runs = {name: [] for name in ("Spark CSV + broadcast", "Spark Parquet + broadcast",
                                  "Spark Parquet + shuffle", "pandas chunked CSV")}
    jobs = [
        lambda: checked(spark_query(raw_reviews)),
        lambda: checked(spark_query(spark.read.parquet(str(parquet_path)))),
        lambda: checked(shuffled),
        pandas_query,
    ]
    for iteration in range(3):
        order = list(zip(runs, jobs))
        for name, job in order[iteration:] + order[:iteration]:
            start = perf_counter()
            actual = job()
            runs[name].append(perf_counter() - start)
            if actual != reference:
                raise ValueError(f"Benchmark result disagrees for {name}")
    # Register the cache after the uncached comparisons so Catalyst cannot substitute it.
    cached = spark_query(parquet).cache()
    start = perf_counter()
    if checked(cached) != reference:
        raise ValueError("Cached aggregate disagrees with the reference")
    materialization_seconds = perf_counter() - start
    runs["Spark cached aggregate"] = []
    for _ in range(3):
        start = perf_counter()
        if checked(cached) != reference:
            raise ValueError("Cached aggregate disagrees with the reference")
        runs["Spark cached aggregate"].append(perf_counter() - start)
    cached.unpersist()
    return {
        "cache_materialization_seconds": materialization_seconds,
        "seconds": runs,
        "median_seconds": {name: median(times) for name, times in runs.items()},
        "group_count": len(reference),
        "review_count": sum(row[1] for row in reference),
        "parquet_bytes": sum(p.stat().st_size for p in parquet_path.glob("*.parquet")),
        "csv_bytes": sum(p.stat().st_size for p in paths),
        "spark_master": spark.sparkContext.master,
        "spark_version": spark.version,
    }


def clean_ratings(frame):
    return (frame.withColumn("product_id", F.trim("product_id"))
            .withColumn("rating", F.col("rating").cast("double"))
            .filter(F.col("rating").isin(1, 2, 3, 4, 5)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--master", default="local[4]")
    args = parser.parse_args()
    paths = sorted(args.raw.glob("reviews_*.csv"))
    catalog = args.raw / "product_info.csv"
    if len(paths) != 5 or not catalog.is_file():
        parser.error("Extract product_info.csv and all five reviews_*.csv files first.")
    args.work.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    spark = (SparkSession.builder.master(args.master).appName("Sephora skincare")
             .config("spark.sql.shuffle.partitions", "12")
             .config("spark.driver.memory", "3g")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    def read(paths):
        with Path(paths[0]).open(newline="", encoding="utf-8-sig") as stream:
            columns = next(csv.reader(stream))
        schema = T.StructType([T.StructField(name or "source_index", T.StringType())
                               for name in columns])
        return (spark.read.schema(schema).option("header", True).option("multiLine", True)
                .option("escape", '"').option("mode", "FAILFAST").csv([str(p) for p in paths]))

    try:
        product_raw = read([catalog])
        products = (product_raw.filter(F.col("primary_category") == "Skincare")
                    .filter(F.col("secondary_category").isin("Cleansers", "Moisturizers", "Treatments"))
                    .select(F.trim("product_id").alias("product_id"),
                            F.coalesce(F.trim("brand_name"), F.lit("Unknown")).alias("brand"),
                            F.trim("secondary_category").alias("category"),
                            F.coalesce(F.trim("tertiary_category"), F.lit("Unspecified")).alias("subcategory"),
                            F.col("price_usd").cast("double").alias("price"),
                            "ingredients", "sephora_exclusive")
                    .filter(F.length("product_id") > 0))
        scope_products = products.count()
        if scope_products != products.select("product_id").distinct().count():
            raise ValueError("Catalog product IDs are not unique in scope")
        raw = read(paths)
        parquet_path = args.work / "source_projected.parquet"
        start = perf_counter()
        raw.select("product_id", "rating", "author_id", "submission_time", "review_title", "review_text",
                   "is_recommended").write.mode("overwrite").parquet(str(parquet_path))
        conversion_seconds = perf_counter() - start
        parquet = spark.read.parquet(str(parquet_path))
        valid = clean_ratings(parquet)
        matched = valid.join(F.broadcast(products.select("product_id")), "product_id")
        n_matched = matched.count()
        clean = (matched.withColumn("review_text", F.trim(F.regexp_replace("review_text", r"\s+", " ")))
                 .withColumn("review_title", F.trim(F.regexp_replace("review_title", r"\s+", " ")))
                 .withColumn("submission_time", F.to_date("submission_time"))
                 .withColumn("is_recommended", F.when(F.col("is_recommended").cast("double").isin(0, 1),
                                                      F.col("is_recommended").cast("double").cast("int")))
                 .distinct())
        clean_path = args.work / "reviews.parquet"
        clean.write.mode("overwrite").parquet(str(clean_path))
        reviews = spark.read.parquet(str(clean_path))
        has_text = F.length("review_text") >= 10
        aggregate = reviews.groupBy("product_id").agg(
            F.count("*").alias("n_reviews"), F.avg("rating").alias("mean_rating"),
            F.avg((F.col("rating") >= 4).cast("double")).alias("positive_share"),
            F.avg("is_recommended").alias("recommend_share"),
            F.count("is_recommended").alias("n_recommended"))
        (products.join(aggregate, "product_id", "left").orderBy("product_id").toPandas()
         .to_csv(args.work / "products.csv", index=False))

        text_reviews = reviews.filter(has_text).select("product_id", "rating", "review_text")
        marks = text_reviews.withColumn("rating_band", F.when(F.col("rating") <= 2, "1–2")
                                        .when(F.col("rating") == 3, "3").otherwise("4–5"))
        for name, pattern in THEMES.items():
            marks = marks.withColumn(name, F.lower("review_text").rlike(pattern).cast("int"))
        (marks.join(F.broadcast(products.select("product_id", "category")), "product_id")
         .groupBy("category", "rating_band").agg(F.count("*").alias("text_reviews"),
                                                 *[F.sum(c).alias(c) for c in THEMES])
         .orderBy("category", "rating_band").toPandas().to_csv(args.output / "themes.csv", index=False))

        # Cap each product and polarity cell deterministically to limit text transferred to Python.
        polar = text_reviews.filter(F.col("rating") != 3).withColumn("positive", (F.col("rating") >= 4).cast("int"))
        polar = polar.dropDuplicates(["product_id", "positive", "review_text"])
        window = Window.partitionBy("product_id", "positive").orderBy(
            F.xxhash64("review_text", F.lit(421)), "review_text")
        sample = (polar.withColumn("rank", F.row_number().over(window)).filter(F.col("rank") <= 100)
                  .select("product_id", "positive", "review_text").orderBy("product_id", "positive", "review_text"))
        sample.toPandas().to_csv(args.work / "sentiment_sample.csv", index=False)
        write_json(args.output / "data_audit.json", {
            "files": {p.name: {"bytes": p.stat().st_size, "sha256": digest(p)} for p in [catalog, *paths]},
            "catalog_products": product_raw.count(), "scope_catalog_products": scope_products,
            "raw_reviews": parquet.count(), "valid_rating_reviews": valid.count(),
            "matched_valid_reviews": n_matched, "clean_reviews": reviews.count(),
            "duplicates_removed": n_matched - reviews.count(),
            "text_reviews": text_reviews.count(),
            "recommendation_responses": reviews.filter(F.col("is_recommended").isNotNull()).count(),
            "review_dates": [str(value) for value in reviews.agg(F.min("submission_time"),
                                                                F.max("submission_time")).first()],
        })
        timing = benchmark(spark, paths, raw, parquet_path, parquet, products)
        timing["conversion_seconds"] = conversion_seconds
        write_json(args.output / "benchmark.json", timing)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
