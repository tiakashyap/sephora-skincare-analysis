# Blind sentiment audit

The pipeline draws 48 reviews with a fixed seed from the capped polarity evaluation sample. A single reader (Codex) read the bodies before inspecting the corresponding star labels or model predictions. The audit labels the overall product evaluation as positive or negative when the direction is clear, and mixed when both directions are material or the stance is equivocal. A minor caveat within a clear endorsement stays positive, and an initial benefit followed by a return or clear rejection stays negative.

The audit compares the held-out-product classifier and the star proxy with the directional labels. Mixed reviews are counted and excluded from binary accuracy. The audit is small, uses one reader, and comes from a sample that excludes 3-star reviews and caps product-by-polarity cells. It cannot establish precision for all reviews, products, languages, or ambiguous texts. The scores are descriptive and were not used to tune the classifier.

This directory preserves review hashes and labels. Running the analysis reconstructs the blind text file locally in `work/sentiment_audit_blind.csv`.
